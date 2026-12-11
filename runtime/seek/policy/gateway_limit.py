from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

LIMIT = 50


class GatewayHold(RuntimeError):
    retryable = False
    error_code = "gateway_failure_limit"


def scope_for(folder):
    explicit = os.environ.get("SEEK_GATEWAY_SCOPE")
    if explicit:
        return Path(explicit).resolve()
    path = Path(folder).resolve()
    for p in (path, *path.parents):
        if re.fullmatch(r"episode_\d+", p.name):
            return p
        match = re.fullmatch(r"(?:interrupted_)?review_(\d+)(?:_.*)?", p.name)
        if match:
            return p.parent / ("episode_" + match[1])
    return path


def save(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def verify(directory):
    marker = directory / "gateway_hold.json"
    if marker.exists():
        raise GatewayHold("gateway_failure_limit: " + str(marker))

@contextmanager
def exclusive_lock(path):
    with path.open("a+b") as lock:
        if os.name != "nt":
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        else:
            import errno
            import msvcrt
            if lock.seek(0, 2) == 0:
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(0.05)
        yield


def gateway_error(error):
    code = str(getattr(error, "error_code", ""))
    match = re.match(r"(?:(?:Review|Perception) )?HTTP (\d{3})\b", str(error)) or re.fullmatch(r"http_(\d{3})", code)
    if match:
        status = int(match[1])
        if 500 <= status < 600 or (status in (408, 409, 429) and getattr(error, "retryable", False)):
            return "http_" + str(status), status
        return None
    if code in ("timeout", "connection_error", "provider_stream_truncated"):
        return code, None
    if isinstance(error, (TimeoutError, ConnectionError)):
        return type(error).__name__, None
    for cls in type(error).__mro__:
        if cls.__module__.startswith("requests.") and cls.__name__ in ("Timeout", "ConnectionError", "ChunkedEncodingError"):
            return cls.__name__, None
    return None


def run(folder, phase, body, send, logical_key=None):
    directory = scope_for(folder)
    verify(directory)
    digest = hashlib.sha256(body).hexdigest()
    ledger = directory / ".gateway_counts"
    ledger.mkdir(parents=True, exist_ok=True)
    key_digest = hashlib.sha256(logical_key.encode()).hexdigest() if logical_key else digest
    stem = phase + "-" + key_digest
    counter = ledger / (stem + ".json")
    with exclusive_lock(ledger / (stem + ".lock")):
        verify(directory)
        rec = json.loads(counter.read_text()) if counter.exists() else {}
        if rec.get("failures", 0) >= LIMIT:
            save(directory / "gateway_hold.json", rec)
            verify(directory)
        try:
            result = send()
        except Exception as exc:
            if isinstance(exc, GatewayHold):
                raise
            failure = gateway_error(exc)
            if failure is not None:
                code, status = failure
                count = rec.get("failures", 0) + 1
                rec = dict(stage="attention" if count >= LIMIT else "retrying", reason="gateway_failure_limit", phase=phase,
                           payload_sha256=digest, limit=LIMIT, failures=count,
                           last_error_code=code, last_status=status, updated=time.time(), request_folder=str(folder))
                if count >= LIMIT:
                    save(directory / "gateway_hold.json", rec)
                save(counter, rec)
                if count >= LIMIT:
                    raise GatewayHold("gateway_failure_limit: " + str(directory / "gateway_hold.json")) from exc
            raise
        counter.unlink(missing_ok=True)
        return result
