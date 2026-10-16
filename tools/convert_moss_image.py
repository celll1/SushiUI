"""Acquire pinned MOSS DiT shards, verify and convert without a persistent HF cache."""
from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
import re
from pathlib import Path
import sys
import urllib.request

RELEASES = {
    'base': ('OpenMOSS-Team/MOSS-Image-Base', '1ceede80badddd6a7812069619edaa5633587192'),
    'sft': ('OpenMOSS-Team/MOSS-Image-SFT', 'fc5de0d56fc910cbca6f6625a70f5f582b26deb1'),
}


def fetch(url, path, *, expected_size=None):
    path=Path(path)
    offset=path.stat().st_size if path.exists() else 0
    if expected_size is not None and offset>expected_size:
        raise ValueError(f'Download exceeds expected size: {path}')
    if expected_size is not None and offset==expected_size:
        return
    request=urllib.request.Request(url,headers={'Range':f'bytes={offset}-'}) if offset else url
    with urllib.request.urlopen(request,timeout=120) as response:
        status=getattr(response,'status',200)
        if status==206:
            value=response.headers.get('Content-Range','')
            content_range=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',value)
            if not content_range or int(content_range[1])!=offset:
                raise ValueError('Download Content-Range does not match the staged offset')
            if expected_size is not None and int(content_range[3])!=expected_size:
                raise ValueError('Download Content-Range total differs from the pinned source size')
        elif status!=200:
            raise ValueError(f'Unexpected download status: {status}')
        mode='ab' if status==206 and offset else ('wb' if path.exists() else 'xb')
        with open(path,mode) as stream:
            while chunk:=response.read(8*1024*1024):
                stream.write(chunk)
    if expected_size is not None and path.stat().st_size!=expected_size:
        raise ValueError(f'Download incomplete: {path}; rerun to resume the staged bytes')


@contextmanager
def artifact_lock(root):
    lock=Path(root)/'.conversion.lock'
    with open(lock,'x',encoding='utf-8') as stream:
        json.dump(dict(pid=os.getpid()),stream)
    try:
        yield
    finally:
        lock.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=RELEASES, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--component', choices=('transformer','text_encoder'), default='transformer')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    from core.models.moss_image.conversion import convert_shard, sha256_file
    from core.models.moss_image.model import validate_config
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    component=args.component
    variant='base' if component=='text_encoder' else args.variant
    repo, revision = RELEASES[variant]
    root = args.output_root.resolve()/('shared' if component=='text_encoder' else variant)
    root.mkdir(parents=True, exist_ok=True)
    with artifact_lock(root):
        with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true', timeout=60) as response:
            info = json.load(response)
        if info['sha'] != revision:
            raise ValueError('Unexpected HF revision')
        entries = {entry['rfilename']: entry for entry in info['siblings']}
        base = f'https://huggingface.co/{repo}/resolve/{revision}/'
        provenance = dict(repo=repo, revision=revision, format='int8_tensorwise_convrot')
        if component=='text_encoder':provenance['component']=component
        manifest_path = root/'conversion_manifest.json'
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest['provenance'] != provenance:
                raise ValueError('Existing conversion provenance differs')
        else:
            manifest = dict(provenance=provenance, status='converting', shards=[])
        index_name='model.safetensors.index.json' if component=='text_encoder' else 'diffusion_pytorch_model.safetensors.index.json'
        for name in ['LICENSE','README.md',f'{component}/config.json',f'{component}/{index_name}']:
            destination = root/('source_index.json' if name.endswith('.index.json') else name)
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not destination.exists():
                partial = destination.with_name(destination.name+'.download')
                if partial.exists():
                    raise FileExistsError(f'Incomplete metadata download: {partial}')
                fetch(base+name, partial)
                partial.replace(destination)
        config = json.loads((root/component/'config.json').read_text())
        if component=='transformer':config=validate_config(config)
        else:
            from core.models.moss_image.text import text_config
            text_config(config)
        weight_map = json.loads((root/'source_index.json').read_text())['weight_map']
        sources = sorted(set(weight_map.values()))
        if any(Path(name).name != name or ':' in name for name in sources):
            raise ValueError('Source shards must have local basenames')
        staging = root/'.source-staging'
        staging.mkdir(exist_ok=True)
        output_map = {}
        for source_name in sources:
            source_entry = entries[component+'/'+source_name]
            expected = source_entry['lfs']
            output = root/component/source_name
            prior = next((row for row in manifest['shards'] if row['file']==source_name), None)
            source = staging/source_name
            if prior is not None:
                if not output.is_file() or sha256_file(output) != prior['sha256']:
                    raise ValueError(f'Existing converted shard differs: {output}')
                source.unlink(missing_ok=True)
                output_map.update({key:source_name for key in prior['keys']})
                continue
            if not source.exists() or source.stat().st_size<expected['size']:
                print(f'Downloading/resuming {source_name}', flush=True)
                fetch(base+component+'/'+source_name, source,expected_size=expected['size'])
            if source.stat().st_size != expected['size'] or sha256_file(source) != expected['sha256']:
                raise ValueError(f'Unverified source shard; remove this task-owned incomplete file before retry: {source}')
            keys = {key for key, name in weight_map.items() if name == source_name}
            print(f'Converting {source_name}', flush=True)
            row = convert_shard(source, output, config, expected_keys=keys, provenance=provenance, component=component)
            row['source_sha256'] = expected['sha256']
            manifest['shards'].append(row)
            pending = manifest_path.with_suffix('.json.partial')
            pending.write_text(json.dumps(manifest, indent=2))
            pending.replace(manifest_path)
            source.unlink()
            output_map.update({key:source_name for key in row['keys']})
            print(f'Verified {output.name}: {row["bytes"]} bytes; removed staged original', flush=True)
        index = root/component/index_name
        index_partial = index.with_suffix('.json.partial')
        index_partial.write_text(json.dumps(dict(metadata=dict(model_type='moss_image_text' if component=='text_encoder' else 'moss_image', **provenance), weight_map=output_map), indent=2))
        index_partial.replace(index)
        manifest['status'] = 'converted_shards_verified'
        pending = manifest_path.with_suffix('.json.partial')
        pending.write_text(json.dumps(manifest, indent=2))
        pending.replace(manifest_path)
        staging.rmdir()
        print(f'Converted {component} package: {root}. Full pipeline acceptance remains separate.', flush=True)



if __name__ == '__main__':
    main()
