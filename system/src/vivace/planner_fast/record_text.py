"""The JSON text of source records, with the footer index of a file written once.

The snapshot digest of a layout is taken over the JSON text of its source records, and the compiled graph carries the
same records.  Every key range of a file repeats the file's footer index, and a range over monthly files repeats the
index of every month, so nearly all of that text is the same few footers.  `Texts` writes each of them once and gives
the text `json.dumps(value, sort_keys=True, separators=(',', ':'))` gives.
"""
import json

_MARK = '@@vivace-footer-%d@@'


class Texts:
    def __init__(self):
        self.known = {}             # id of a footer -> (the footer, its text)

    def footer(self, value):
        found = self.known.get(id(value))
        if found is None:
            found = self.known[id(value)] = (value, _dumps(value))
        return found[1]

    def text(self, value):
        """The text of a record, or of any value that holds records."""
        footers = []
        plain = _dumps(self._open(value, footers))
        if not footers:
            return plain
        if plain.count('@@vivace-footer-') != len(footers):     # the value itself holds a text like a mark
            return _dumps(value)
        out, at = [], 0
        # the marks are met in the order the encoder writes them, which is the sorted one, so each is looked up by number
        while True:
            start = plain.find('"@@vivace-footer-', at)
            if start < 0:
                out.append(plain[at:])
                return ''.join(out)
            stop = plain.index('@@"', start + 3)
            out.append(plain[at:start])
            out.append(self.footer(footers[int(plain[start + len('"@@vivace-footer-'):stop])]))
            at = stop + 3

    def _open(self, value, footers):
        """`value` with every footer of a key range replaced by its mark (the given objects are left as they are)."""
        if isinstance(value, dict):
            made = None
            for key, item in value.items():
                if key == 'footer' and isinstance(item, dict) and 'row_groups' in item:
                    footers.append(item)
                    new = _MARK % (len(footers) - 1)
                elif isinstance(item, (dict, list, tuple)):
                    new = self._open(item, footers)
                    if new is item:
                        continue
                else:
                    continue
                if made is None:
                    made = dict(value)
                made[key] = new
            return value if made is None else made
        if isinstance(value, (list, tuple)):
            items = [self._open(item, footers) if isinstance(item, (dict, list, tuple)) else item for item in value]
            return value if all(a is b for a, b in zip(items, value)) else items
        return value


def _dumps(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'))
