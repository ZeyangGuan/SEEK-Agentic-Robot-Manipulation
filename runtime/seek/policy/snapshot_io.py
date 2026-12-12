import gzip
import json
from pathlib import Path
from uuid import uuid4


def load_snapshot(path):
    data = path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix == '.gz' else data)


def snapshot_path(root, episode):
    plain = root / f'memory_{episode}.json'
    zipped = plain.with_suffix('.json.gz')
    if zipped.is_file():
        if plain.is_file():
            raise ValueError(f'Multiple snapshots for episode {episode} in {root}')
        return zipped
    return plain


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid4().hex}.tmp')
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    path = Path(path)
    raw = (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n').encode()
    if path.suffix == '.gz':
        raw = gzip.compress(raw, compresslevel=1, mtime=0)
    atomic_bytes(path, raw)
