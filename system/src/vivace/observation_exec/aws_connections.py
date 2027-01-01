"""Reuse TLS connections in each Lambda process. Initialize clients before dispatching work to the
task pool."""

_PATCHED = '_vivace_ca_once'


def _session(client):
    return getattr(getattr(client, '_endpoint', None), 'http_session', None)


def _context(session):
    manager = getattr(session, '_manager', None)
    return (getattr(manager, 'connection_pool_kw', None) or {}).get('ssl_context')


def load_ca_once(client):
    """Load `client`'s CA bundle into its pool context once; True when applied.

    Returns False and leaves the client unchanged when its HTTP session is not
    botocore's urllib3 session with a shared context, or verification is off.
    """
    session = _session(client)
    if session is None or getattr(session, _PATCHED, False):
        return session is not None
    context = _context(session)
    verify = getattr(session, '_verify', None)
    original = getattr(session, '_setup_ssl_cert', None)
    if context is None or not verify or original is None:
        return False
    from botocore.httpsession import get_cert_path
    path = get_cert_path(verify)
    context.load_verify_locations(path)

    def setup(conn, url, verify):
        original(conn, url, verify)
        # Only a pool built on the preloaded context drops the path (a proxy
        # manager has its own context and keeps urllib3's behavior).
        if (getattr(conn, 'ca_certs', None) == path
                and (getattr(conn, 'conn_kw', None) or {}).get('ssl_context') is context):
            conn.ca_certs = None

    session._setup_ssl_cert = setup
    setattr(session, _PATCHED, True)
    return True


def endpoint_pool(client):
    """The urllib3 pool of `client`'s endpoint (None when not available)."""
    session = _session(client)
    manager = getattr(session, '_manager', None)
    url = getattr(getattr(client, 'meta', None), 'endpoint_url', None)
    if manager is None or not url:
        return None
    try:
        return manager.connection_from_url(url)
    except Exception:  # noqa: BLE001 - instrumentation only
        return None


def pool_state(pool):
    """(connections the pool has opened, idle open connections) or (None, None)."""
    if pool is None:
        return None, None
    opened = getattr(pool, 'num_connections', None)
    queue = getattr(getattr(pool, 'pool', None), 'queue', None)
    idle = None
    if queue is not None:
        try:
            idle = sum(1 for conn in list(queue) if conn is not None and getattr(conn, 'sock', None) is not None)
        except Exception:  # noqa: BLE001
            idle = None
    return opened, idle


def open_connections(client, count, *, replace_idle=False):
    """Have `count` open connections in the pool of the client's endpoint; how many were opened.

    The first request of a process, or the first one after the service has cut an idle connection, waits for a
    handshake. A task that knows it will write its commit opens the connection while it reads. `replace_idle`: the idle
    connections are older than the service keeps them."""
    pool, session = endpoint_pool(client), _session(client)
    if pool is None or not hasattr(pool, '_validate_conn'):
        return 0
    session._setup_ssl_cert(pool, client.meta.endpoint_url, session._verify)    # as before every request of the session
    held, opened = [], 0
    try:
        for _ in range(count):
            conn = pool._get_conn()
            held.append(conn)
            if replace_idle:
                conn.close()
            if getattr(conn, 'sock', None) is None:
                pool._validate_conn(conn)
                opened += 1
    finally:
        for conn in held:
            pool._put_conn(conn)
    return opened


KEPT_SECONDS = 45.              # the job table's endpoint cuts a connection that has been idle for one to two minutes
_barrier = {'used': None}


def barrier_ahead(jobs):
    """Open, in the background, the connections that a task's commit and arrival will use, unless they were used just now."""
    from threading import Thread
    from time import time
    clients = [getattr(jobs, 'client', None), getattr(getattr(getattr(jobs, 'table', None), 'meta', None), 'client', None)]
    now, used = time(), _barrier['used']
    _barrier['used'] = now
    if None in clients or used is not None and now - used < KEPT_SECONDS:
        return None

    def ask():
        for client in clients:
            try:
                open_connections(client, 1, replace_idle=used is not None)
            except Exception:  # noqa: BLE001 - the request itself connects and reports
                pass
    thread = Thread(target=ask, daemon=True)
    thread.start()
    return thread
