"""Maintain a shared, machine-local inventory of probe artifacts; never delete them."""

from __future__ import annotations

import argparse
import contextlib
import csv
import ctypes
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from functools import lru_cache


STATES = ('running', 'retained', 'cleanup_proposed', 'cleaned', 'protected')


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')


def ledger_path() -> Path:
    repo = Path(__file__).resolve().parents[1]
    common = subprocess.run(
        ['git', '-C', str(repo), 'rev-parse', '--path-format=absolute', '--git-common-dir'],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return Path(common).parent / 'local' / 'probe_inventory.json'


@contextlib.contextmanager
def locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a+b') as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b'0')
            handle.flush()
        handle.seek(0)
        started = time.monotonic()
        while True:
            try:
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() - started > 10:
                    raise TimeoutError(f'Inventory is busy: {path}')
                time.sleep(0.1)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_UN)


def read(path: Path) -> dict:
    if not path.exists():
        return {'version': 1, 'updated_at': timestamp(), 'entries': {}}
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('version') != 1 or not isinstance(data.get('entries'), dict):
        raise ValueError('Unsupported or corrupt probe inventory')
    return data


def listing_rows(data: dict) -> list[dict]:
    return [{'id': key, 'state': value['state'], 'path': value['path'],
             'physical_gib': round(value['measurement']['physical_bytes'] / 2**30, 6)
             if 'measurement' in value and not value['measurement']['errors'] else None,
             'measured_at': value.get('measurement', {}).get('measured_at'),
             'measurement_errors': len(value.get('measurement', {}).get('errors', [])),
             'owner': value['owner'], 'purpose': value['purpose'], 'reason': value['reason']}
            for key, value in data['entries'].items()]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.probe-inventory-csv-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                'id', 'state', 'path', 'physical_gib', 'measured_at',
                'measurement_errors', 'owner', 'purpose', 'reason',
            ])
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def write(path: Path, data: dict) -> None:
    data['updated_at'] = timestamp()
    fd, temporary = tempfile.mkstemp(prefix='.probe-inventory-', dir=path.parent)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        write_csv(path.with_suffix('.csv'), listing_rows(data))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def upsert(ledger: Path, identifier: str, **values) -> None:
    if values.get('state') not in (None, *STATES):
        raise ValueError('Unknown state')
    with locked(ledger):
        data = read(ledger)
        entry = data['entries'].get(identifier, {})
        changes = {k: v for k, v in values.items() if v is not None}
        artifact_path = changes.get('path', entry.get('path'))
        if not artifact_path or not Path(artifact_path).is_absolute():
            raise ValueError('Artifact path must be absolute')
        if 'path' in changes:
            changes['path'] = str(Path(changes['path']).absolute())
            if entry.get('path') != changes['path']:
                entry.pop('measurement', None)
        entry.update(changes)
        if not entry.get('owner') or not entry.get('purpose') or not entry.get('reason'):
            raise ValueError('Owner, purpose and retention/cleanup reason are required')
        if entry.get('state') not in STATES:
            raise ValueError('State is required')
        entry['updated_at'] = timestamp()
        data['entries'][identifier] = entry
        write(ledger, data)


class _Standard(ctypes.Structure):
    _fields_ = [
        ('allocation', ctypes.c_int64), ('size', ctypes.c_int64),
        ('links', ctypes.c_uint32), ('deleting', ctypes.c_byte), ('directory', ctypes.c_byte),
    ]


@lru_cache(maxsize=1)
def _windows_api():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                       ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    create.restype = ctypes.c_void_p
    info = kernel.GetFileInformationByHandleEx
    info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    info.restype = ctypes.c_int
    close = kernel.CloseHandle
    close.argtypes = [ctypes.c_void_p]
    close.restype = ctypes.c_int
    return create, info, close


def _windows_measure(path: Path) -> tuple[int, int, int]:
    create, info, close = _windows_api()
    handle = create(str(path), 0x80, 7, None, 3, 0x00200000, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        result = _Standard()
        if not info(handle, 1, ctypes.byref(result), ctypes.sizeof(result)):
            raise ctypes.WinError(ctypes.get_last_error())
        return result.size, result.allocation, result.links
    finally:
        close(handle)


def measure(path: Path) -> dict:
    result = {'measured_at': timestamp(), 'exists': False, 'files': 0,
              'logical_bytes': 0, 'physical_bytes': 0, 'reclaimable_estimate_bytes': 0,
              'skipped_links': 0, 'errors': [], 'newest_file_mtime': None}
    try:
        path.lstat()
        result['exists'] = True
    except FileNotFoundError:
        # Missing output directories remain registered before a probe creates them.
        return result
    except OSError as error:
        result['errors'].append({'path': str(path), 'error': str(error)})
        return result
    pending = [path]
    identities = {}
    while pending:
        current = pending.pop()
        try:
            current_stat = current.lstat()
            if stat.S_ISLNK(current_stat.st_mode) or getattr(current_stat, 'st_file_attributes', 0) & 1024:
                result['skipped_links'] += 1
                continue
            if stat.S_ISDIR(current_stat.st_mode):
                pending.extend(current.iterdir())
                continue
            if not stat.S_ISREG(current_stat.st_mode):
                continue
            if os.name == 'nt':
                size, allocation, links = _windows_measure(current)
            else:
                size, allocation, links = current_stat.st_size, current_stat.st_blocks * 512, current_stat.st_nlink
            identity = (current_stat.st_dev, current_stat.st_ino)
            group = identities.setdefault(identity, {'allocation': allocation, 'links': links, 'seen': 0})
            group['seen'] += 1
            result['logical_bytes'] += size
            result['files'] += 1
            result['newest_file_mtime'] = max(result['newest_file_mtime'] or 0, current_stat.st_mtime)
        except OSError as error:
            result['errors'].append({'path': str(current), 'error': str(error)})
    result['physical_bytes'] = sum(group['allocation'] for group in identities.values())
    result['reclaimable_estimate_bytes'] = sum(
        group['allocation'] for group in identities.values() if group['seen'] == group['links']
    )
    return result


def refresh(path: Path, identifiers: list[str] | None = None) -> dict:
    with locked(path):
        entries = read(path)['entries']
        selected = identifiers if identifiers is not None else list(entries)
        snapshots = {key: dict(entries[key]) for key in selected}
    measurements = {key: measure(Path(entry['path'])) for key, entry in snapshots.items()}
    with locked(path):
        data = read(path)
        for key, measurement in measurements.items():
            current = data['entries'].get(key)
            if current and current['path'] == snapshots[key]['path']:
                previous = current.get('measurement', {}).get('measured_at', '')
                if previous <= measurement['measured_at']:
                    current['measurement'] = measurement
        write(path, data)
    return measurements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, help='Override the shared local ledger')
    commands = parser.add_subparsers(dest='command', required=True)
    register = commands.add_parser('register')
    register.add_argument('--id', required=True)
    register.add_argument('--path', required=True)
    register.add_argument('--owner', required=True)
    register.add_argument('--purpose', required=True)
    register.add_argument('--kind', required=True)
    register.add_argument('--state', choices=STATES, required=True)
    register.add_argument('--reason', required=True)
    change = commands.add_parser('status')
    change.add_argument('--id', required=True)
    change.add_argument('--state', choices=STATES, required=True)
    change.add_argument('--reason', required=True)
    update = commands.add_parser('refresh')
    update.add_argument('--id', action='append')
    listing = commands.add_parser('list')
    listing.add_argument('--csv', type=Path)
    args = parser.parse_args()
    path = args.ledger.absolute() if args.ledger else ledger_path()
    if args.command == 'register':
        upsert(path, args.id, **{k: getattr(args, k) for k in ['path','owner','purpose','kind','state','reason']})
    elif args.command == 'status':
        upsert(path, args.id, state=args.state, reason=args.reason)
    elif args.command == 'refresh':
        measurements = refresh(path, args.id)
        failures = {key: r['errors'] for key, r in measurements.items() if r['errors']}
        print(json.dumps({'ledger': str(path), 'refreshed': len(measurements), 'errors': failures}, ensure_ascii=False))
        if failures:
            raise SystemExit(1)
    else:
        with locked(path):
            data = read(path)
            rows = listing_rows(data)
            if args.csv:
                write_csv(args.csv, rows)
        print(json.dumps({'ledger': str(path), 'entries': rows}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
