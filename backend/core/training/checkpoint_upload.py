"""Bounded checkpoint outbox; Hub work never runs on a training thread."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import uuid

from filelock import FileLock, Timeout

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from api.param_defaults import TRAINING_DEFAULTS


KEYS = tuple(key for key in TRAINING_DEFAULTS if key.startswith('hf_upload_'))
MANIFEST = 'sushiui-checkpoints.json'
PREFIX = 'checkpoints/'
_JOB = re.compile(r'[a-f0-9]{32}\Z')


class UploadRefused(ValueError):
    """Permanent publication refusal; never a training failure."""


def settings(values):
    result = {key: values.get(key, TRAINING_DEFAULTS[key]) for key in KEYS}
    for key in ('hf_upload_enabled', 'hf_upload_private', 'hf_upload_squash_history'):
        if type(result[key]) is not bool:
            raise UploadRefused('invalid_upload_boolean')
    for key in ('hf_upload_account', 'hf_upload_repo_name'):
        if not isinstance(result[key], str):
            raise UploadRefused('invalid_upload_name')
    if result['hf_upload_gated'] not in ('off', 'auto', 'manual'):
        raise UploadRefused('invalid_upload_gating')
    for key, low, high in (('hf_upload_keep_last', 1, 10000),
            ('hf_upload_max_retries', 0, 10), ('hf_upload_retry_cooldown_seconds', 1, 86400)):
        if type(result[key]) is not int or not low <= result[key] <= high:
            raise UploadRefused('invalid_upload_limit')
    return result


def repository(values, run_name):
    account = values['hf_upload_account'].strip()
    name = (values['hf_upload_repo_name'] or run_name).strip()
    if not account:
        raise UploadRefused('account_required')
    from huggingface_hub.utils import validate_repo_id
    if '/' in account or '/' in name:
        raise UploadRefused('separate_account_and_repo_name')
    validate_repo_id(account + '/' + name)
    return account + '/' + name


def _read(path, fallback=None):
    try:
        if path.stat().st_size > 2 * 1024 * 1024:
            return fallback
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return fallback


def _write(path, value):
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temporary.write_text(json.dumps(value, allow_nan=False, indent=2), encoding='utf-8')
        # Windows refuses the replace while the status endpoint has the target open.
        for attempt in range(10):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def _status(root, state, *, log_event=True, **fields):
    record = dict(state=state, updated_at=time.time(), **fields)
    _write(root / 'status.json', record)
    if log_event:
        with (root / 'events.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
    if state == 'completed':
        _write(root / 'last_success.json', record)


def _progress(root, state, **fields):
    try:
        _status(root, state, log_event=False, **fields)
    except OSError:
        # A missed progress sample must not fail or retry an upload.
        pass


def status(output_dir, *, include_queue=False):
    if not output_dir:
        return {}
    root = Path(output_dir) / '.hf_upload'
    record = _read(root / 'status.json', {})
    if include_queue:
        job = _read(root / 'pending.json', {}) or _read(root / 'active.json', {})
        if job and not record:
            return dict(state='queued', step=job['step'], repo=job.get('config', {}).get('repo'))
        if job and job['id'] != record.get('id'):
            record['queued_step'] = job['step']
    return record


def _drop(root, job):
    identity = job.get('id', '')
    path = root / 'jobs' / identity
    if _JOB.fullmatch(identity) and path.parent.resolve() == (root / 'jobs').resolve() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)


def _sweep(root):
    kept = {_read(root / name, {}).get('id') for name in ('active.json', 'pending.json')}
    jobs = root / 'jobs'
    if jobs.is_dir():
        for path in jobs.iterdir():
            if path.name not in kept and _JOB.fullmatch(path.name):
                _drop(root, dict(id=path.name))


def _spawn(root):
    flags = 0
    if os.name == 'nt':
        flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
    with (root / 'worker.log').open('a', encoding='utf-8') as log:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()), '--worker', str(root)],
            stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
            creationflags=flags, start_new_session=os.name != 'nt')


def configure(trainer, values):
    root = Path(trainer.output_dir) / '.hf_upload'
    try:
        trainer._hf_upload_settings = settings(values)
        if trainer._hf_upload_settings['hf_upload_enabled']:
            repository(trainer._hf_upload_settings, trainer.run_name)
            (root / 'disabled.json').unlink(missing_ok=True)
        elif root.is_dir():
            _write(root / 'disabled.json', dict(disabled=True))
    except Exception as error:
        trainer._hf_upload_settings = settings({})
        if root.is_dir():
            try:
                _write(root / 'disabled.json', dict(disabled=True))
            except OSError:
                pass
        print(f'[HubUpload] Disabled: {type(error).__name__}; account and valid repository are required; training continues')


def enqueue(trainer, step, files, *, spawn=None):
    """Pin finished model files before local pruning; no contents/network read here."""
    values = getattr(trainer, '_hf_upload_settings', None)
    if not values or not values['hf_upload_enabled']:
        return False
    root = Path(trainer.output_dir) / '.hf_upload'
    job = None
    try:
        repo = repository(values, trainer.run_name)
        root.mkdir(parents=True, exist_ok=True)
        with FileLock(str(root / 'queue.lock'), timeout=0):
            _sweep(root)
            if (root / 'jobs').exists() and len(list((root / 'jobs').iterdir())) >= 4:
                raise UploadRefused('spool_cleanup_pending')
            old_config = _read(root / 'config.json', {})
            old_status = status(trainer.output_dir)
            creation = _read(root / 'active.json', {}) if old_config.get('repo') == repo else {}
            if old_status.get('state') == 'blocked' and (
                    old_config.get('settings') != values or
                    (old_status.get('retry_exhausted') and time.time() >= old_status.get('updated_at', 0) + values['hf_upload_retry_cooldown_seconds'])):
                failed = _read(root / 'active.json')
                if failed:
                    _drop(root, failed)
                    (root / 'active.json').unlink(missing_ok=True)
            config = dict(settings=values, repo=repo, run_name=trainer.run_name,
                parent_pid=os.getpid(), owner=hashlib.sha256(
                    f'{Path(trainer.output_dir).resolve()}:{getattr(trainer,"run_id",None)}:{trainer.run_name}'.encode()).hexdigest())
            job = dict(id=uuid.uuid4().hex, step=int(step), files=[], queued_at=time.time(),
                owner=config['owner'], config=config)
            if creation.get('creation_attempted') and not creation.get('creation_settings_applied'):
                for key in ('creation_attempted', 'created_repo', 'creation_settings_applied'):
                    if key in creation:
                        job[key] = creation[key]
            folder = root / 'jobs' / job['id']
            folder.mkdir(parents=True)
            output = Path(trainer.output_dir).resolve()
            for source in files:
                source = Path(source)
                if (not source.is_file() or source.is_symlink() or not source.resolve().is_relative_to(output)
                        or source.suffix not in ('.safetensors', '.json', '.moss-resume')):
                    raise UploadRefused('unsupported_model_artifact')
                relative = source.relative_to(trainer.output_dir).as_posix()
                if relative.startswith('.') or any(part.startswith('.') for part in Path(relative).parts):
                    raise UploadRefused('hidden_artifact')
                target = folder / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                os.link(source, target)
                info = target.stat()
                job['files'].append(dict(name=relative, size=info.st_size, mtime_ns=info.st_mtime_ns))
            if not job['files']:
                raise UploadRefused('empty_checkpoint')
            previous = _read(root / 'pending.json')
            _write(root / 'config.json', config)
            _write(root / 'pending.json', job)
            if previous:
                _drop(root, previous)
            if not (root / 'active.json').exists():
                _status(root, 'queued', id=job['id'], step=int(step), repo=repo)
        (spawn or _spawn)(root)
        return True
    except Exception as error:
        if job:
            # A queued job remains durable even if process creation failed.
            pending = _read(root / 'pending.json', {})
            if pending.get('id') != job['id']:
                _drop(root, job)
        print(f'[HubUpload] Queue skipped: {type(error).__name__}; training continues')
        return False


def notify_checkpoint(trainer, step):
    values = getattr(trainer, '_hf_upload_settings', None)
    if not values or not values['hf_upload_enabled']:
        return
    try:
        from core.training.base_trainer import _checkpoint_member_files
        matches = [path for path, saved_step in trainer._get_sorted_checkpoints() if saved_step == int(step)]
        if len(matches) != 1:
            raise UploadRefused('checkpoint_entry_not_unique')
        enqueue(trainer, step, _checkpoint_member_files(matches[0]))
    except Exception as error:
        print(f'[HubUpload] Checkpoint not queued: {type(error).__name__}; training continues')


def _artifact_path(root, job, name):
    directory = root / 'jobs' / job['id']
    path = directory / name
    if not path.resolve().is_relative_to(directory.resolve()):
        raise UploadRefused('invalid_spool_path')
    return path


def _hash_files(root, job, *, report=None):
    if not _JOB.fullmatch(job.get('id', '')):
        raise UploadRefused('invalid_job_identity')
    for member in job['files']:
        relative = Path(member['name'])
        if relative.is_absolute() or '..' in relative.parts or relative.drive:
            raise UploadRefused('invalid_spool_path')
    records = []
    buffer = memoryview(bytearray(1024 * 1024))
    bytes_hashed = 0
    report_at = time.monotonic() + 1
    for member in job['files']:
        relative = Path(member['name'])
        if relative.is_absolute() or '..' in relative.parts or relative.drive:
            raise UploadRefused('invalid_spool_path')
        path = _artifact_path(root, job, member['name'])
        before = path.stat()
        if (before.st_size, before.st_mtime_ns) != (member['size'], member['mtime_ns']):
            raise UploadRefused('checkpoint_changed')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while size := stream.readinto(buffer):
                digest.update(buffer[:size])
                bytes_hashed += size
                now = time.monotonic()
                if report is not None and now >= report_at:
                    report(bytes_hashed)
                    report_at = now + 1
        after = path.stat()
        if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            raise UploadRefused('checkpoint_changed_during_hash')
        records.append(dict(name=member['name'], size=member['size'], sha256=digest.hexdigest()))
    return records


class HubRemote:
    def __init__(self, root, api=None):
        from huggingface_hub import HfApi
        self.root = root
        self.api = api or HfApi()

    def _manifest(self, repo, revision):
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(repo, MANIFEST, revision=revision, cache_dir=self.root / 'hub-cache')
        result = _read(Path(path))
        if not isinstance(result, dict):
            raise UploadRefused('invalid_remote_manifest')
        return result


    def _members(self, config, manifest):
        if (manifest.get('version') != 1 or manifest.get('owner') != config['owner']
                or not isinstance(manifest.get('checkpoints'), list)):
            raise UploadRefused('invalid_owned_manifest')
        members = {}
        for record in manifest['checkpoints']:
            step = record.get('step')
            if type(step) is not int or step < 0 or record.get('prefix') != f'{PREFIX}step-{step:012d}/':
                raise UploadRefused('invalid_owned_paths')
            for member in record['files']:
                name = member['name']
                relative = Path(name)
                if (not name or '\\' in name or relative.is_absolute() or relative.drive
                        or '..' in relative.parts or type(member.get('size')) is not int or member['size'] < 0
                        or not re.fullmatch(r'[a-f0-9]{64}', member.get('sha256', ''))):
                    raise UploadRefused('invalid_owned_member')
                key = record['prefix'] + name
                if key in members:
                    raise UploadRefused('duplicate_owned_member')
                members[key] = member
        return members

    def _gc_path(self, config):
        key = hashlib.sha256(f"{config['repo']}:{config['owner']}".encode()).hexdigest()
        return self.root / f'lfs-gc-{key}.json'

    def _gc_journal(self, config):
        path = self._gc_path(config)
        journal = (_read(path) if path.exists() else
            dict(repo=config['repo'], owner=config['owner'], objects={}))
        if (not isinstance(journal, dict) or journal.get('repo') != config['repo']
                or journal.get('owner') != config['owner'] or not isinstance(journal.get('objects'), dict)):
            raise UploadRefused('invalid_lfs_cleanup_journal')
        for oid, record in journal['objects'].items():
            if (not re.fullmatch(r'[a-f0-9]{64}', oid) or not isinstance(record, dict)
                    or type(record.get('size')) is not int or record['size'] < 0):
                raise UploadRefused('invalid_lfs_cleanup_journal')
        return journal

    def _remember_retired(self, config, members):
        path = self._gc_path(config)
        journal = self._gc_journal(config)
        for name, member in members.items():
            previous = journal['objects'].get(member['sha256'])
            if previous and previous['size'] != member['size']:
                raise UploadRefused('lfs_cleanup_size_conflict')
            journal['objects'][member['sha256']] = dict(size=member['size'], source=name)
        _write(path, journal)

    def _dedicated_main(self, config):
        refs = self.api.list_repo_refs(config['repo'], repo_type='model', include_pull_requests=True)
        if ([branch.name for branch in refs.branches] != ['main'] or refs.tags or refs.pull_requests
                or getattr(refs, 'converts', [])):
            raise UploadRefused('remote_refs_changed')

    def _verify_members(self, info, members):
        metadata = {item.rfilename: item for item in info.siblings}
        for name, member in members.items():
            stored = metadata.get(name)
            if stored is None or stored.size != member['size']:
                raise UploadRefused('remote_model_size_mismatch')
            if stored.lfs is not None and stored.lfs.sha256 != member['sha256']:
                raise UploadRefused('remote_model_hash_mismatch')

    def _preserved_members(self, info, members):
        # The Hub may maintain .gitattributes when adding LFS files.
        return {item.rfilename: (item.size, getattr(item, 'blob_id', None),
                    item.lfs.sha256 if item.lfs is not None else None)
            for item in info.siblings
            if item.rfilename not in members and item.rfilename not in ('.gitattributes', MANIFEST)}

    def _verify_preserved(self, info, members, preserved):
        if self._preserved_members(info, members) != preserved:
            raise UploadRefused('unmanaged_repository_files_changed')

    def reclaim_lfs(self, config, manifest, expected_head):
        api, repo = self.api, config['repo']
        if not config['settings']['hf_upload_squash_history']:
            raise UploadRefused('lfs_cleanup_requires_history_option')
        if not callable(getattr(api, 'list_lfs_files', None)) or not callable(getattr(api, 'permanently_delete_lfs_files', None)):
            raise UploadRefused('lfs_cleanup_api_required')
        self._dedicated_main(config)
        if len(api.list_repo_commits(repo, repo_type='model', revision='main')) != 1:
            raise UploadRefused('lfs_cleanup_requires_squashed_history')
        members = self._members(config, manifest)
        head = api.repo_info(repo, repo_type='model', files_metadata=True)
        if head.sha != expected_head or self._manifest(repo, head.sha) != manifest:
            raise UploadRefused('remote_head_changed')
        self._verify_members(head, members)
        kept = {item.lfs.sha256 for item in head.siblings if item.lfs is not None}
        journal = self._gc_journal(config)
        inventory = {item.file_oid: item for item in api.list_lfs_files(repo, repo_type='model')}
        if not kept.issubset(inventory):
            raise ConnectionError('Retained LFS inventory is not visible yet')
        obsolete = []
        for oid, record in journal['objects'].items():
            if not re.fullmatch(r'[a-f0-9]{64}', oid):
                raise UploadRefused('invalid_lfs_cleanup_oid')
            if oid in inventory and oid not in kept:
                item = inventory[oid]
                if item.size != record['size']:
                    raise UploadRefused('lfs_cleanup_size_conflict')
                obsolete.append(item)
        if (self.root / 'disabled.json').exists():
            raise UploadRefused('upload_disabled_before_lfs_cleanup')
        self._dedicated_main(config)
        if api.repo_info(repo, repo_type='model').sha != expected_head:
            raise UploadRefused('remote_head_changed')
        if obsolete:
            # All refs already point to one verified commit without these OIDs.
            api.permanently_delete_lfs_files(repo, obsolete, repo_type='model', rewrite_history=False)
        remaining = {item.file_oid for item in api.list_lfs_files(repo, repo_type='model')}
        if any(item.file_oid in remaining for item in obsolete) or not kept.issubset(remaining):
            raise ConnectionError('LFS object reclamation is not verified yet')
        self._dedicated_main(config)
        final = api.repo_info(repo, repo_type='model', files_metadata=True)
        if final.sha != expected_head or self._manifest(repo, final.sha) != manifest:
            raise UploadRefused('remote_head_changed')
        self._verify_members(final, members)
        _write(self._gc_path(config), dict(repo=repo, owner=config['owner'], objects={}))
        return dict(lfs_reclamation_verified=True, lfs_objects_deleted=len(obsolete),
            lfs_bytes_deleted=sum(item.size for item in obsolete), lfs_objects_remaining=len(remaining),
            lfs_unmanaged_objects_preserved=len(remaining - {member['sha256'] for member in members.values()}))

    def publish(self, config, job, files, *, report=None):
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        from huggingface_hub.errors import RepositoryNotFoundError
        report = report or (lambda phase: None)
        api, repo, values = self.api, config['repo'], config['settings']
        try:
            info = api.repo_info(repo, repo_type='model', files_metadata=True)
        except RepositoryNotFoundError:
            job['creation_attempted'] = True
            if (self.root / 'active.json').exists():
                _write(self.root / 'active.json', job)
            api.create_repo(repo, repo_type='model', private=values['hf_upload_private'], exist_ok=False)
            job['created_repo'] = True
            if (self.root / 'active.json').exists():
                _write(self.root / 'active.json', job)
            info = api.repo_info(repo, repo_type='model', files_metadata=True)
        if job.get('creation_attempted') and not job.get('created_repo') and not any(item.rfilename == MANIFEST for item in info.siblings):
            expected_gate = False if values['hf_upload_gated'] == 'off' else values['hf_upload_gated']
            if info.private != values['hf_upload_private'] or info.gated != expected_gate:
                raise UploadRefused('creation_outcome_settings_unverified')
            job['creation_settings_applied'] = True
            if (self.root / 'active.json').exists():
                _write(self.root / 'active.json', job)
        if job.get('created_repo') and not job.get('creation_settings_applied'):
            if values['hf_upload_gated'] != 'off':
                api.update_repo_settings(repo, repo_type='model', gated=values['hf_upload_gated'])
            job['creation_settings_applied'] = True
            if (self.root / 'active.json').exists():
                _write(self.root / 'active.json', job)
        refs = api.list_repo_refs(repo, repo_type='model', include_pull_requests=True)
        if values['hf_upload_squash_history'] and (
                [branch.name for branch in refs.branches] != ['main'] or refs.tags or refs.pull_requests or getattr(refs, 'converts', [])):
            raise UploadRefused('history_compaction_requires_dedicated_main')
        names = {item.rfilename for item in info.siblings}
        previous = self._manifest(repo, info.sha) if MANIFEST in names else None
        if previous and (previous.get('version') != 1 or previous.get('owner') != config['owner']):
            raise UploadRefused('remote_owner_conflict')
        if not previous and names - {'.gitattributes', 'README.md'}:
            raise UploadRefused('repository_not_empty_or_managed')
        previous = previous or dict(version=1, owner=config['owner'], checkpoints=[])
        records = previous['checkpoints']
        prefix = f'{PREFIX}step-{job["step"]:012d}/'
        record = dict(id=job['id'], step=job['step'], prefix=prefix, files=files)
        same = next((item for item in records if item['id'] == job['id']), None)
        if same and same != record:
            raise UploadRefused('remote_job_identity_conflict')
        candidates = ([record] + [item for item in records if item['step'] != job['step']])[:values['hf_upload_keep_last']]
        allowed = {item['prefix'] + member['name'] for item in candidates for member in item['files']}
        owned = {item['prefix'] + member['name'] for item in records for member in item['files']}
        if any(not name.startswith(PREFIX) or '..' in Path(name).parts for name in owned):
            raise UploadRefused('invalid_owned_paths')
        manifest = dict(version=1, owner=config['owner'], checkpoints=candidates)
        old_members, new_members = self._members(config, previous), self._members(config, manifest)
        self._verify_members(info, old_members)
        preserved = self._preserved_members(info, old_members)
        if any(name == other or name.startswith(other + '/') or other.startswith(name + '/')
                for name in new_members for other in preserved):
            raise UploadRefused('unmanaged_repository_path_conflict')
        self._remember_retired(config, {name: member for name, member in old_members.items()
            if name not in new_members or new_members[name]['sha256'] != member['sha256']})
        if same is None:
            operations = [CommitOperationAdd(path_in_repo=prefix + member['name'],
                path_or_fileobj=str(_artifact_path(self.root, job, member['name']))) for member in files
                if prefix + member['name'] in allowed]
            operations += [CommitOperationDelete(path_in_repo=name) for name in sorted((names & owned) - allowed)]
            operations.append(CommitOperationAdd(path_in_repo=MANIFEST,
                path_or_fileobj=json.dumps(manifest, sort_keys=True, allow_nan=False).encode()))
            report('publishing')
            api.create_commit(repo, repo_type='model', revision='main', operations=operations,
                commit_message=f'SushiUI checkpoint {job["step"]}', parent_commit=info.sha, num_threads=1)
        # Reconcile a lost commit response before any retry or history rewrite.
        report('verifying')
        head = api.repo_info(repo, repo_type='model', files_metadata=True)
        verified = self._manifest(repo, head.sha)
        if verified != manifest or not any(item == record for item in verified.get('checkpoints', [])):
            raise UploadRefused('remote_publication_not_verified')
        self._verify_members(head, new_members)
        self._verify_preserved(head, new_members, preserved)
        if values['hf_upload_squash_history']:
            report('compacting_history')
            refs = api.list_repo_refs(repo, repo_type='model', include_pull_requests=True)
            if [branch.name for branch in refs.branches] != ['main'] or refs.tags or refs.pull_requests or getattr(refs, 'converts', []):
                raise UploadRefused('remote_refs_changed')
            api.super_squash_history(repo, repo_type='model', branch='main',
                commit_message=f'SushiUI retained checkpoints through {job["step"]}')
            if len(api.list_repo_commits(repo, repo_type='model', revision='main')) != 1:
                raise ConnectionError('History compaction is not visible yet')
        final = api.repo_info(repo, repo_type='model', files_metadata=True)
        if self._manifest(repo, final.sha) != verified:
            raise UploadRefused('remote_head_changed')
        self._verify_members(final, new_members)
        self._verify_preserved(final, new_members, preserved)
        reclaimed = dict(lfs_reclamation_verified=False)
        if values['hf_upload_squash_history']:
            report('reclaiming_storage')
            reclaimed = self.reclaim_lfs(config, verified, final.sha)
        return dict(repo=repo, step=job['step'], checkpoints=len(verified['checkpoints']),
            commit=final.sha, files=files, history_compacted=values['hf_upload_squash_history'],
            quota_reflection='asynchronous_up_to_36h', **reclaimed)


def _failure(error):
    response = getattr(error, 'response', None)
    code = getattr(response, 'status_code', None)
    permanent = isinstance(error, (UploadRefused, ValueError, FileNotFoundError)) or code in (400, 401, 403, 404, 413, 422)
    return not permanent, str(code or (str(error) if isinstance(error, UploadRefused) else type(error).__name__))


def _alive(pid):
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except (OSError, TypeError, ValueError):
        return False


def retry(output_dir, *, spawn=None):
    root = Path(output_dir) / '.hf_upload'
    if not root.is_dir():
        return False
    with FileLock(str(root / 'queue.lock'), timeout=0):
        if status(output_dir).get('state') != 'blocked':
            return False
        job = _read(root / 'active.json')
        if not job:
            return False
        pending = _read(root / 'pending.json')
        if pending:
            if job.get('creation_attempted') and not job.get('creation_settings_applied'):
                for key in ('creation_attempted', 'created_repo', 'creation_settings_applied'):
                    if key in job:
                        pending[key] = job[key]
            _drop(root, job)
            job = pending
            (root / 'pending.json').unlink(missing_ok=True)
        job['attempts'] = 0
        job.pop('next_retry_at', None)
        _write(root / 'active.json', job)
        _status(root, 'queued', id=job['id'], step=job['step'])
    (spawn or _spawn)(root)
    return True


def run_worker(root, *, remote=None, sleep=time.sleep, alive=_alive):
    root = Path(root)
    with FileLock(str(root / 'worker.lock'), timeout=5):
        remote = remote or HubRemote(root)
        while True:
            if (root / 'disabled.json').exists():
                _status(root, 'disabled')
                return
            with FileLock(str(root / 'queue.lock'), timeout=5):
                _sweep(root)
                config = _read(root / 'config.json')
                if not config:
                    return
                job = _read(root / 'active.json')
                if not job:
                    job = _read(root / 'pending.json')
                    if job:
                        _write(root / 'active.json', job)
                        (root / 'pending.json').unlink(missing_ok=True)
            if not job:
                if not alive(config['parent_pid']):
                    return
                sleep(2)
                continue
            config = job.get('config', config)
            previous = status(root.parent)
            if previous.get('state') == 'blocked' and previous.get('id') == job['id']:
                return
            try:
                identity = dict(id=job['id'], step=job['step'], repo=config['repo'])
                total = sum(member['size'] for member in job['files'])
                _status(root, 'hashing', **identity, bytes_hashed=0, bytes_total=total)
                files = _hash_files(root, job, report=lambda count: _progress(
                    root, 'hashing', **identity, bytes_hashed=count, bytes_total=total))
                settings_now = config['settings']
                result = None
                if job.get('next_retry_at', 0) > time.time():
                    sleep(job['next_retry_at'] - time.time())
                for attempt in range(job.get('attempts', 0), settings_now['hf_upload_max_retries'] + 1):
                    if (root / 'disabled.json').exists():
                        _status(root, 'disabled', step=job['step'])
                        return
                    job['attempts'] = attempt + 1
                    _write(root / 'active.json', job)
                    _status(root, 'uploading', **identity, attempt=attempt + 1, phase='checking_repository')
                    try:
                        result = remote.publish(config, job, files, report=lambda phase: _progress(
                            root, 'uploading', **identity, attempt=attempt + 1, phase=phase))
                        break
                    except Exception as error:
                        retry, code = _failure(error)
                        if not retry or attempt == settings_now['hf_upload_max_retries']:
                            raise
                        delay = min(86400, settings_now['hf_upload_retry_cooldown_seconds'] * 2 ** attempt)
                        job['next_retry_at'] = time.time() + delay
                        _write(root / 'active.json', job)
                        _status(root, 'cooldown', id=job['id'], step=job['step'], repo=config['repo'],
                            attempt=attempt + 1, next_retry_at=time.time() + delay, error_code=code)
                        sleep(delay)
                if result is None:
                    raise UploadRefused('retry_limit_reached')
                _status(root, 'completed', id=job['id'], **result)
                with FileLock(str(root / 'queue.lock'), timeout=5):
                    (root / 'active.json').unlink(missing_ok=True)
                    _drop(root, job)
            except Exception as error:
                retry, code = _failure(error)
                _status(root, 'blocked', id=job['id'], step=job['step'], repo=config['repo'],
                    error_code=code, retry_exhausted=retry)
                return


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Use --worker <run-output/.hf_upload>')
    try:
        run_worker(Path(sys.argv[2]).resolve())
    except Timeout:
        pass
