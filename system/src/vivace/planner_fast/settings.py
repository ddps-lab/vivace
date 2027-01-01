"""Planner inputs shared by all queries over a catalog. The profile supplies timing coefficients,
worker capacity, request charges and memory parameters. The query determines its latency
tolerance."""
from dataclasses import dataclass, field
from hashlib import sha256
import gzip
import json
import os
import pickle
from pathlib import Path

FORMAT = 'vivace_planner_fast_settings_v1'
CONSTANTS_FILE = 'memory_constants.json'
_PLACEHOLDER = '<settings directory>/' + CONSTANTS_FILE
PROFILE_SCHEMA = 'vivace_planner_profile_v1'
PROFILE_ENVIRONMENT = 'VIVACE_PLANNER_PROFILE'
OBJECTIVE_OPTIONS = ('objective', 'latency_bound_factor')      # the options that say what a selection optimizes


def load_profile(path):
    """The planner profile at `path` with its digests: {..., 'sha256', 'time_form': {'file', 'path', 'sha256'} | None,
    'memory_constants': {'file', 'path', 'sha256'} | None}.

    `tiers_mb` is the tier set, `slots` and `polars_threads` map every tier.  The time-form
    file is named relative to the profile.  The digest of the profile is the SHA-256 of its
    bytes; the time form's digest is checked against the one the profile records.  The
    memory constants of a profile are the file `memory_constants.json` of its directory,
    when there is one: its digest has to be the profile's `memory_constants_sha256`.
    """
    path = Path(path).resolve()
    raw = path.read_bytes()
    doc = json.loads(raw)
    if doc.get('schema') != PROFILE_SCHEMA:
        raise ValueError('Planner profile required (schema %s)' % PROFILE_SCHEMA)
    tiers = [int(t) for t in doc['tiers_mb']]
    if tiers != sorted(set(tiers)) or not tiers or tiers[0] <= 0:
        raise ValueError('The tiers of a planner profile are distinct positive values in ascending order')
    out = dict(doc, tiers_mb=tiers, sha256=sha256(raw).hexdigest(), path=str(path))
    for name in ('slots', 'polars_threads'):
        values = {int(t): int(v) for t, v in doc[name].items()}
        if sorted(values) != tiers or min(values.values()) < 1:
            raise ValueError('A planner profile gives %s for every tier' % name)
        out[name] = values
    form = doc.get('time_form')
    if form:
        file = (path.parent / form['file']).resolve()
        digest = sha256(file.read_bytes()).hexdigest()
        if form.get('sha256') not in (None, digest):
            raise ValueError('The time-form document differs from the one the planner profile records')
        out['time_form'] = dict(file=form['file'], path=str(file), sha256=digest)
    else:
        out['time_form'] = None
    constants = path.parent / CONSTANTS_FILE
    if constants.is_file():
        digest = sha256(constants.read_bytes()).hexdigest()
        if doc.get('memory_constants_sha256') != digest:
            raise ValueError('The memory constants of the profile directory differ from the ones the planner profile records')
        out['memory_constants'] = dict(file=CONSTANTS_FILE, path=str(constants), sha256=digest)
    else:
        out['memory_constants'] = None
    if 'client' in doc:
        out['client'] = client_values(doc['client'])    # client-side values: graph preparation time per link
    return out


CLIENT_VALUES = ('graph_seconds_per_time_link', 'graph_seconds_per_key_link')


def client_values(client):
    """The `client` item of a planner profile: the known values, each a number of seconds that is not negative."""
    if client is None:
        return None
    if not isinstance(client, dict) or set(client) - set(CLIENT_VALUES):
        raise ValueError('The client item of a planner profile holds %s' % ', '.join(CLIENT_VALUES))
    for name, value in client.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value < 1:
            raise ValueError('%s is a time in seconds per link (0 or more, below 1)' % name)
    return dict(client)


def time_form_path(profile):
    """The time-form document a profile plans with, or None: then the v5 constants price the plans."""
    return None if not profile or not profile.get('time_form') else profile['time_form']['path']


def memory_constants_path(profile):
    """The memory constants document of a profile's directory, or None: then the driver's file is used."""
    return None if not profile or not profile.get('memory_constants') else profile['memory_constants']['path']


def with_profile(document, path):
    """`document` with what the planner profile at `path` fixes: its time form, request accounting, slots, client values
    and policies.  A settings document extracted under one deployment plans for the next one without a new extraction:
    the statistics, the locations, the memory constants and the options of the objectives stay those of the document,
    and the profile has to agree with the last two (`profile_differences`)."""
    from dataclasses import replace
    from vivace.planner_v5 import time_form
    profile = load_profile(path)
    constants, accounting, _ = time_form.load(profile['time_form']['path'])
    accounting = {**(accounting or {}), **(profile.get('accounting') or {})}
    arms = {name: dict(arm, constants=constants, slots=dict(profile['slots']), accounting=replace(arm['accounting'], **accounting))
            for name, arm in document.arms.items()}
    out = replace(document, arms=arms, profile=profile, policies={**document.policies, **(profile.get('policies') or {})})
    found = profile_differences(profile, out)
    if found:
        raise ValueError('The settings document does not fit the planner profile: ' + '; '.join(found))
    return out


def profile_differences(profile, document):
    """Where a settings document differs from the profile it was built with (an empty list: it follows the profile).

    Compared: the options of each objective and the options common to them, the policies, the
    memory constants document and the request accounting.  The tiers, slots and the time
    model come from the profile itself (`Settings.build`, `time_form_path`).
    """
    found = []
    for arm, wanted in (profile.get('objectives') or {}).items():
        options = (document.arms.get(arm) or {}).get('select_options')
        if options is None:
            found.append('objective %s is missing' % arm)
            continue
        for key, value in {**(profile.get('select_options') or {}), **wanted}.items():
            if options.get(key) != value:
                found.append('%s %s: %r, profile %r' % (arm, key, options.get(key), value))
        accounting = profile.get('accounting')
        if accounting is not None:
            have = document.arms[arm]['accounting']
            for key, value in accounting.items():
                if getattr(have, key, None) != value:
                    found.append('%s accounting %s: %r, profile %r' % (arm, key, getattr(have, key, None), value))
    for key, value in (profile.get('policies') or {}).items():
        if document.policies.get(key) != value:
            found.append('policy %s: %r, profile %r' % (key, document.policies.get(key), value))
    digest = profile.get('memory_constants_sha256')
    if digest is not None and document.memory_constants_origin.get('sha256') != digest:
        found.append('memory constants %s, profile %s' % (document.memory_constants_origin.get('sha256'), digest))
    return found


PLANNING_PREFIX = 'planner_fast-sha256:'


def planning_identity(package, profile, compiler):
    """Identity of the planner that selects the plans of a deployment.

    `package` is a vivace/planner_fast directory, `profile` a planner profile file and
    `compiler` the compiler identity of the deployment (the planner identity of the
    executor modules followed by the planner_v5 modules: the price model and the recipe
    compiler).  The digest runs over the compiler identity, the planner_fast modules in name
    order (name and bytes), the profile's bytes and the bytes of the time-form document
    the profile names: the modules hold the rules and formulas, the two documents the tier
    set, the slots, the objectives and the constants.
    """
    loaded = load_profile(profile)
    digest = sha256(compiler.encode())
    for path in sorted(Path(package).glob('*.py')):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    digest.update(b'planner_profile\0' + bytes.fromhex(loaded['sha256']))
    if loaded['time_form']:
        digest.update(b'time_form\0' + bytes.fromhex(loaded['time_form']['sha256']))
    return PLANNING_PREFIX + digest.hexdigest()


RUN_ROOT, CHECKOUT_ROOT = '{run}', '{checkout}'


def _roots(directory, run=None, checkout=None):
    """(marker, root) of the places a settings document stores relative: the run directory first."""
    run = Path(run).resolve() if run else Path(directory).resolve().parent
    checkout = Path(checkout).resolve() if checkout else Path(__file__).resolve().parents[3]
    return (RUN_ROOT, str(run)), (CHECKOUT_ROOT, str(checkout))


def _relative(place, roots):
    if isinstance(place, str) and os.path.isabs(place):
        for marker, root in roots:
            if place.startswith(root + os.sep):
                return marker + '/' + Path(place[len(root) + 1:]).as_posix()
    return place


def _absolute(place, roots):
    if isinstance(place, str):
        for marker, root in roots:
            if place.startswith(marker + '/'):
                return str(Path(root) / place[len(marker) + 1:])
    return place


def _places(payload, roots, convert):
    """The fields of a settings payload that hold places on disk, converted: locations and the statistics directory."""
    def options(found):
        chosen = found['select_options']
        if 'stats_directory' not in chosen:
            return found
        return dict(found, select_options=dict(chosen, stats_directory=convert(chosen['stats_directory'], roots)))
    return dict(locations={kind: {key: convert(place, roots) for key, place in table.items()}
                           for kind, table in payload['locations'].items()},
                stats_directory=convert(payload['stats_directory'], roots),
                arms={arm: options(found) for arm, found in payload['arms'].items()})


@dataclass
class Settings:
    arms: dict                     # objective name -> selection inputs (constants, accounting, slots, options)
    memory_constants: bytes        # the memory constants document the objectives use
    memory_constants_origin: dict  # where it was taken from (path, sha256)
    stats_directory: str           # source statistics documents (endpoint histograms, join-key sketches)
    engine: dict                   # the engine this document was extracted with (commit, source path)
    locations: dict = field(default_factory=lambda: dict(by_sha={}, by_path={}))
    policies: dict = field(default_factory=lambda: dict(row_bounds='declared_v2', cpu_terms='event_join_v1'))
    notes: dict = field(default_factory=dict)
    profile: dict = field(default_factory=dict)        # the planner profile the document was built with (`load_profile`)
    directory: Path | None = None

    @classmethod
    def build(cls, selections, *, engine, locations=None, notes=None, profile=None):
        """From the selection inputs of each objective (the dictionaries the harness hands to the planner).

        With `profile` the objectives take the profile's slots (every tier of the profile).
        """
        paths = {str(Path(s['memory_constants_path']).resolve()) for s in selections.values()}
        directories = {str(s['stats_directory']) for s in selections.values()}
        if len(paths) != 1 or len(directories) != 1:
            raise ValueError('The objectives of one settings document share the memory constants and the statistics')
        origin = Path(paths.pop())
        if memory_constants_path(profile):
            origin = Path(memory_constants_path(profile))       # the profile's own document replaces the driver's
        content = origin.read_bytes()
        arms = {}
        if profile and profile.get('objectives'):
            # the objectives are the profile's: each takes the harness inputs of the objective of its name (else of
            # any objective; they differ in the objective options only) with the profile's options
            named = {}
            for arm, wanted in profile['objectives'].items():
                base = selections.get(arm) or next(iter(selections.values()))
                options = {k: v for k, v in base['select_options'].items() if k not in OBJECTIVE_OPTIONS}
                options.update({**(profile.get('select_options') or {}), **wanted})
                named[arm] = dict(base, select_options=options)
            selections = named
        for arm, selection in selections.items():
            options = dict(selection['select_options'])
            for key in ('memory_constants_path',):
                if key in options:
                    options[key] = _PLACEHOLDER
            if 'stats_directory' in options:
                options['stats_directory'] = str(options['stats_directory'])
            slots = dict(selection['slots'])
            if profile:
                slots = dict(profile['slots'])
                if 'slots' in options:
                    options['slots'] = dict(slots)
            arms[arm] = dict(constants=selection['constants'], accounting=selection['accounting'],
                             slots=slots, select_options=options,
                             runtime_profile=selection.get('runtime_profile'))
        built = cls(arms=arms, memory_constants=content,
                    memory_constants_origin=dict(path=str(origin), sha256=sha256(content).hexdigest()),
                    stats_directory=directories.pop(), engine=dict(engine),
                    locations=locations or dict(by_sha={}, by_path={}), notes=dict(notes or {}),
                    profile=dict(profile or {}))
        if profile and profile.get('policies'):
            built.policies = {**built.policies, **profile['policies']}        # the policies of the profile
        return built

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / CONSTANTS_FILE).write_bytes(self.memory_constants)
        # readable without the engine: a process needs the engine's location before it can load the document
        (directory / 'engine.json').write_text(json.dumps(self.engine, indent=1, sort_keys=True) + '\n')
        payload = dict(format=FORMAT, **{k: getattr(self, k) for k in (
            'arms', 'memory_constants', 'memory_constants_origin', 'stats_directory', 'engine', 'locations',
            'policies', 'notes', 'profile')})
        payload.update(_places(payload, _roots(directory), _relative))
        with gzip.open(directory / 'settings.pickle.gz', 'wb', compresslevel=1) as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        self.directory = directory
        return directory

    @classmethod
    def load(cls, directory, *, run=None, checkout=None):
        """Read a settings directory.  The engine must be importable: the constants are engine objects.

        `run` and `checkout` name the roots of the places stored relative to them (default: the parent of
        `directory` and the checkout of this package).
        """
        directory = Path(directory)
        with gzip.open(directory / 'settings.pickle.gz', 'rb') as stream:
            payload = pickle.load(stream)
        if payload.pop('format', None) != FORMAT:
            raise ValueError('Unknown planner settings format')
        payload.update(_places(payload, _roots(directory, run, checkout), _absolute))
        return cls(directory=directory, **payload)

    def selection(self, arm):
        """The selection inputs of one objective, as `layouts.condition` and `inputs.load_condition` take them."""
        if arm not in self.arms:
            raise KeyError('The settings hold no objective named %r (known: %s)' % (arm, ', '.join(sorted(self.arms))))
        if self.directory is None:
            raise ValueError('Save the settings first: engine functions read the memory constants by path')
        found = self.arms[arm]
        constants_path = str(self.directory / CONSTANTS_FILE)
        options = dict(found['select_options'])
        if options.get('memory_constants_path') == _PLACEHOLDER:
            options['memory_constants_path'] = constants_path
        return dict(arm=arm, constants=found['constants'], accounting=found['accounting'], slots=found['slots'],
                    select_options=options, memory_constants_path=constants_path,
                    stats_directory=self.stats_directory, runtime_profile=found['runtime_profile'], declared=None,
                    tiers=tuple(self.profile['tiers_mb']) if self.profile else None)
