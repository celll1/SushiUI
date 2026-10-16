"""Acquire pinned MOSS DiT shards, verify and convert without a persistent HF cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.request

RELEASES = {
    'base': ('OpenMOSS-Team/MOSS-Image-Base', '1ceede80badddd6a7812069619edaa5633587192'),
    'sft': ('OpenMOSS-Team/MOSS-Image-SFT', 'fc5de0d56fc910cbca6f6625a70f5f582b26deb1'),
}


def fetch(url, path):
    with urllib.request.urlopen(url, timeout=120) as response, open(path, 'xb') as stream:
        while chunk := response.read(8*1024*1024):
            stream.write(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=RELEASES, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'backend'))
    import torch
    from core.models.moss_image.conversion import convert_shard, sha256_file
    from core.models.moss_image.model import validate_config
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    repo, revision = RELEASES[args.variant]
    root = args.output_root.resolve()/args.variant
    root.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true', timeout=60) as response:
        info = json.load(response)
    if info['sha'] != revision:
        raise ValueError('Unexpected HF revision')
    entries = {entry['rfilename']: entry for entry in info['siblings']}
    base = f'https://huggingface.co/{repo}/resolve/{revision}/'
    provenance = dict(repo=repo, revision=revision, format='int8_tensorwise_convrot')
    manifest_path = root/'conversion_manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['provenance'] != provenance:
            raise ValueError('Existing conversion provenance differs')
    else:
        manifest = dict(provenance=provenance, status='converting', shards=[])
    for name in ['LICENSE','README.md','transformer/config.json','transformer/diffusion_pytorch_model.safetensors.index.json']:
        destination = root/('source_index.json' if name.endswith('.index.json') else name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            partial = destination.with_name(destination.name+'.download')
            if partial.exists():
                raise FileExistsError(f'Incomplete metadata download: {partial}')
            fetch(base+name, partial)
            partial.replace(destination)
    config = validate_config(json.loads((root/'transformer/config.json').read_text()))
    weight_map = json.loads((root/'source_index.json').read_text())['weight_map']
    sources = sorted(set(weight_map.values()))
    if any(Path(name).name != name or ':' in name for name in sources):
        raise ValueError('Source shards must have local basenames')
    staging = root/'.source-staging'
    staging.mkdir(exist_ok=True)
    output_map = {}
    for source_name in sources:
        source_entry = entries['transformer/'+source_name]
        expected = source_entry['lfs']
        output = root/'transformer'/source_name
        prior = next((row for row in manifest['shards'] if row['file']==source_name), None)
        if prior is not None:
            if not output.is_file() or sha256_file(output) != prior['sha256']:
                raise ValueError(f'Existing converted shard differs: {output}')
            output_map.update({key:source_name for key in prior['keys']})
            continue
        source = staging/source_name
        if not source.exists():
            print(f'Downloading {source_name}', flush=True)
            fetch(base+'transformer/'+source_name, source)
        if source.stat().st_size != expected['size'] or sha256_file(source) != expected['sha256']:
            raise ValueError(f'Unverified source shard; remove this task-owned incomplete file before retry: {source}')
        keys = {key for key, name in weight_map.items() if name == source_name}
        print(f'Converting {source_name}', flush=True)
        row = convert_shard(source, output, config, expected_keys=keys, provenance=provenance)
        row['source_sha256'] = expected['sha256']
        manifest['shards'].append(row)
        pending = manifest_path.with_suffix('.json.partial')
        pending.write_text(json.dumps(manifest, indent=2))
        pending.replace(manifest_path)
        source.unlink()
        output_map.update({key:source_name for key in row['keys']})
        print(f'Verified {output.name}: {row["bytes"]} bytes; removed staged original', flush=True)
    index = root/'transformer/diffusion_pytorch_model.safetensors.index.json'
    index_partial = index.with_suffix('.json.partial')
    index_partial.write_text(json.dumps(dict(metadata=dict(model_type='moss_image', **provenance), weight_map=output_map), indent=2))
    index_partial.replace(index)
    manifest['status'] = 'converted_shards_verified'
    pending = manifest_path.with_suffix('.json.partial')
    pending.write_text(json.dumps(manifest, indent=2))
    pending.replace(manifest_path)
    staging.rmdir()
    print(f'Converted DiT package: {root}. Shared TE/VAE remain a separate integration stage.', flush=True)


if __name__ == '__main__':
    main()
