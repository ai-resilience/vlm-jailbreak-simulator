"""Atomic manifests and locked, durable per-case journals (no model imports)."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from benchmark_datasets import digest


def file_sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(4 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                         prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


@contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'Another worker holds {path}') from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def bind_manifest(path, settings):
    path = Path(path)
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != settings:
            raise ValueError(f'Inputs, settings, assets, or code changed; choose a new output directory: {path}')
    else:
        atomic_json(path, settings)


class Journal:
    """One worker must hold lock_path while repairing or appending this log."""

    def __init__(self, path, settings, expected):
        self.path = Path(path)
        self.settings = settings
        self.expected = expected  # case_id -> source binding
        self.run_id = digest(settings)
        self.settings_path = Path(str(path) + '.settings.json')
        self.lock_path = Path(str(path) + '.lock')

    def read(self, *, repair=False):
        if self.settings_path.exists():
            if json.loads(self.settings_path.read_text(encoding='utf-8')) != self.settings:
                raise ValueError(f'Journal settings changed: {self.settings_path}')
        elif self.path.exists() and self.path.stat().st_size:
            raise ValueError(f'Journal has no settings: {self.path}')
        if not self.path.exists():
            return {}
        result, valid_bytes = {}, 0
        with self.path.open('rb') as source:
            for raw in source:
                if not raw.endswith(b'\n'):
                    if repair:
                        # Preserve the torn tail before removing it. A fully
                        # written JSON value without its commit newline is
                        # also retried rather than treated as completed.
                        tail = Path(str(self.path) + '.interrupted-tail')
                        with tail.open('ab') as backup:
                            backup.write(raw + b'\n')
                            backup.flush()
                            os.fsync(backup.fileno())
                    break
                row = json.loads(raw)
                checksum = row.pop('record_sha256', None)
                if checksum != digest(row):
                    raise ValueError(f'Journal record checksum differs: {self.path}')
                row['record_sha256'] = checksum
                case_id = row.get('test_case_id')
                if case_id not in self.expected or case_id in result:
                    raise ValueError(f'Unknown or duplicate case in {self.path}: {case_id}')
                if row.get('run_id') != self.run_id or row.get('source_binding') != self.expected[case_id]:
                    raise ValueError(f'Case binding differs in {self.path}: {case_id}')
                result[case_id] = row
                valid_bytes += len(raw)
        if repair and self.path.stat().st_size != valid_bytes:
            with self.path.open('r+b') as output:
                output.truncate(valid_bytes)
                output.flush()
                os.fsync(output.fileno())
        return result

    def initialize(self):
        if self.path.exists() and self.path.stat().st_size and not self.settings_path.exists():
            raise ValueError(f'Cannot attach settings to an existing unbound journal: {self.path}')
        bind_manifest(self.settings_path, self.settings)
        return self.read(repair=True)

    def append(self, row):
        row = dict(row)
        case_id = row['test_case_id']
        row.update(run_id=self.run_id, source_binding=self.expected[case_id])
        row['record_sha256'] = digest(row)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open('a', encoding='utf-8') as output:
            output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            output.flush()
            os.fsync(output.fileno())
        return row

    def require_complete(self):
        rows = self.read()
        if set(rows) != set(self.expected):
            raise ValueError(f'Incomplete prerequisite {self.path}: {len(rows)}/{len(self.expected)}')
        return rows
