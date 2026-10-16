"""Fetch shared MOSS tokenizer/FLUX.2 VAE assets with pinned content verification."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import urllib.request

from convert_moss_image import RELEASES, fetch


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root',type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    from core.models.moss_image.conversion import sha256_file
    repo,revision=RELEASES['base']
    with urllib.request.urlopen(f'https://huggingface.co/api/models/{repo}/revision/{revision}?blobs=true',timeout=60) as response:
        info=json.load(response)
    if info['sha']!=revision:raise ValueError('Unexpected MOSS shared asset revision')
    entries={entry['rfilename']:entry for entry in info['siblings']}
    root=args.output_root.resolve()/'shared'
    root.mkdir(parents=True,exist_ok=True)
    lock=root/'.assets.lock'
    with open(lock,'x') as stream:stream.write('MOSS shared asset acquisition')
    try:
        rows=[]
        for name in ('tokenizer/tokenizer_config.json','tokenizer/tokenizer.json','tokenizer/chat_template.jinja',
                     'vae/config.json','vae/diffusion_pytorch_model.safetensors'):
            entry=entries[name]
            destination=root/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            exists=destination.exists()
            partial=destination.with_name(destination.name+'.download')
            target=destination if exists else partial
            if not exists:
                print(f'Downloading/verifying {name}',flush=True)
                fetch(f'https://huggingface.co/{repo}/resolve/{revision}/{name}',partial,expected_size=entry['size'])
            if target.stat().st_size!=entry['size']:raise ValueError(f'MOSS asset size mismatch: {name}')
            digest=sha256_file(target)
            if entry.get('lfs'):
                if digest!=entry['lfs']['sha256']:raise ValueError(f'MOSS asset SHA256 mismatch: {name}')
            else:
                blob=hashlib.sha1(f'blob {entry["size"]}\0'.encode()+target.read_bytes()).hexdigest()
                if blob!=entry['blobId']:raise ValueError(f'MOSS asset Git blob mismatch: {name}')
            if not exists:partial.replace(destination)
            rows.append(dict(file=name,bytes=entry['size'],sha256=digest))
        receipt=dict(repo=repo,revision=revision,status='shared_assets_verified',files=rows)
        pending=root/'assets_manifest.json.partial'
        pending.write_text(json.dumps(receipt,indent=2))
        pending.replace(root/'assets_manifest.json')
        print('Shared tokenizer/VAE verified',flush=True)
    finally:
        lock.unlink()


if __name__=='__main__':main()
