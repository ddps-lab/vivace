"""Store exchange segments together and use verified byte ranges to retrieve individual segments."""
from hashlib import sha256
import json

from .algebra import NotAdmitted

FRAGMENT = '#segment='
MESSAGE_FORMAT = 'observation_message_segment_v1'
PACK_FORMAT = 'observation_time_pack_v1'
MESSAGE_TRAILER = b'VIVACE-MSG-1'
LENGTH_DIGITS = 10


def closes(position, after, max_object_bytes, min_object_bytes, tail_bytes=0):
    """Whether a pack object ends with the segment that brought it to `position` bytes, `after` more being expected.

    An object ends at `max_object_bytes`, unless what is left would make an object of less than `tail_bytes`; or, once
    it holds `min_object_bytes`, when what is left is at most its own size."""
    if position >= max_object_bytes:
        return after <= 0 or after >= tail_bytes
    return position >= min_object_bytes and after <= position


def is_segment(reference):
    return isinstance(reference, dict) and reference.get('segment') is not None


def pack_segments(name, segments):
    """(body, {label: segment reference}) of the concatenated segments, in order."""
    labels, blobs, offsets, position = [], [], [], 0
    for label, blob in segments:
        if label in labels:
            raise NotAdmitted('OBJECT_PACK', 'Pack segment labels must be distinct')
        if not blob:
            raise NotAdmitted('OBJECT_PACK', 'Pack segments must be nonempty')
        labels.append(label)
        blobs.append(blob)
        offsets.append((position, position + len(blob)))
        position += len(blob)
    body = b''.join(blobs)
    references = {label: {'key': name, 'bytes': stop - start, 'sha256': sha256(blob).hexdigest(),
                          'segment': [start, stop, len(body)]}
                  for label, blob, (start, stop) in zip(labels, blobs, offsets)}
    return body, references


def fragment(reference):
    """The URI fragment that carries a segment reference's range in a commit."""
    if not is_segment(reference):
        return ''
    start, stop, total = reference['segment']
    return f'{FRAGMENT}{int(start)}-{int(stop)}-{int(total)}'


def parse_key(key, size, digest):
    """Split `name#segment=a-b-n` into a segment reference; other keys are whole objects."""
    if FRAGMENT not in key:
        return {'key': key, 'bytes': size, 'sha256': digest}
    name, encoded = key.split(FRAGMENT, 1)
    try:
        start, stop, total = (int(v) for v in encoded.split('-'))
    except ValueError as error:
        raise NotAdmitted('OBJECT_PACK', 'Invalid committed segment range') from error
    if not 0 <= start < stop <= total or stop - start != size:
        raise NotAdmitted('OBJECT_PACK', 'Committed segment range differs from its size')
    return {'key': name, 'bytes': size, 'sha256': digest, 'segment': [start, stop, total]}


def inline_bytes(body, reference):
    """Return the verified bytes carried by an inline reference, or None."""
    if reference.get('segment') is not None:
        start, stop, total = reference['segment']
        if total is not None and total != len(body) or not 0 <= start < stop <= len(body):
            raise NotAdmitted('OBJECT_PACK', 'Segment range lies outside the inline object')
        body = body[start:stop]
    if len(body) != reference['bytes'] or sha256(body).hexdigest() != reference['sha256']:
        raise NotAdmitted('OBJECT_DIGEST', reference['key'])
    return body


def read_segment(store, reference):
    """The verified bytes of one segment (one ranged GET); counted as one read."""
    from .exchange_io import read_exact_range
    start, stop, total = reference['segment']
    if stop - start != reference['bytes']:
        raise NotAdmitted('OBJECT_PACK', 'Segment range differs from its size')
    inline = store.inline_object(reference['key']) if hasattr(store, 'inline_object') else None
    if inline is not None:
        # The object travelled in its producer's commit: no request.
        return inline_bytes(inline, reference)
    data = read_exact_range(store, {'key': reference['key'], 'bytes': total}, start, stop, reference['sha256'])
    store.read_bytes += len(data)
    store.gets += 1
    return data


def message_suffix(header):
    """The bytes after a message segment's payload: header JSON, its `LENGTH_DIGITS`-digit length, MESSAGE_TRAILER."""
    body = json.dumps(header, sort_keys=True, separators=(',', ':')).encode()
    if len(body) >= 10 ** LENGTH_DIGITS:
        raise NotAdmitted('OBJECT_PACK', 'Message header exceeds its length field')
    return b''.join((body, str(len(body)).zfill(LENGTH_DIGITS).encode(), MESSAGE_TRAILER))


def message_segment(payload, header):
    """Payload, header JSON and the trailer `LENGTH_DIGITS`-digit header length + MESSAGE_TRAILER."""
    return bytes(payload) + message_suffix(header)


def is_message(body):
    return len(body) > LENGTH_DIGITS + len(MESSAGE_TRAILER) and bytes(body[-len(MESSAGE_TRAILER):]) == MESSAGE_TRAILER


def split_message(body):
    """(header, payload bytes) of a verified message segment."""
    end = len(body) - len(MESSAGE_TRAILER)
    try:
        size = int(bytes(body[end - LENGTH_DIGITS:end]))
        header = json.loads(bytes(body[end - LENGTH_DIGITS - size:end - LENGTH_DIGITS]))
    except ValueError as error:
        raise NotAdmitted('OBJECT_PACK', 'Invalid message segment header') from error
    payload = bytes(body[:end - LENGTH_DIGITS - size])
    expected = header.get('payload') if isinstance(header, dict) else None
    if not isinstance(expected, dict) or expected.get('bytes') != len(payload):
        raise NotAdmitted('OBJECT_PACK', 'Message payload differs from its header')
    return header, payload
