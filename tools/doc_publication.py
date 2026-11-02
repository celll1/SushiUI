"""Reject private per-item evidence in publishable documentation."""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import json
from pathlib import Path
import posixpath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
NUMERICAL_FIGURES = {
    'docs/audits/data/ANIMA_RUN185_GENERATION_PROFILE_2026_10_24.png': 'e94d5b6d5b9147fee10319fb564699979f89f73b1e086290243e48cab973e0c6',
    'docs/audits/data/CNN_SCALE_EPSILON_COMPARISON_2026_10_25.png': 'fc72c10bdb8189b61a3d4bafb459c6e4a8468308bab17b20fe047e93bbcd98f8',
    'docs/audits/data/RUN185_CNN_TRAINING_NUMERICS_2026_10_25.png': '8f2bccd379f884e468ee1cfcc987763e0cf329f4ef1a9b3cd11edd4ea7ef29c1',
    'docs/audits/data/vae_swap_schedule_oracle_2026-10.png': 'b3831616aa51617222ad6a256b6f3d7f8c505a76b1b1f553d73ca8f8cdab6da3',
}
MEDIA_SUFFIXES = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.avif', '.bmp', '.tiff', '.svg',
                  '.mp4', '.webm', '.pdf', '.npy', '.npz', '.pt', '.pth', '.safetensors'}
PRIVATE_FIELDS = {'prompt', 'positive_prompt', 'negative_prompt', 'caption', 'caption_text',
                  'positive_tags', 'negative_tags', 'fine_detail_tags', 'coarse_tags', 'tag_data',
                  'image_path', 'item_id', 'image_id', 'gallery_id', 'sample_id'}
WINDOWS_PATH = re.compile(r'(?i)(?<![A-Za-z0-9_])[a-z]:[\\/]')
IMAGE_ENCODING = re.compile(rb'data:[^,\s]+;base64,[A-Za-z0-9+/=_-]{48,}|(?:iVBORw0KGgo|/9j/)[A-Za-z0-9+/=]{64,}')
INDIVIDUAL_ID = re.compile(r'\bgallery\s*#?\s*\d+|\bitem\s*#?\s*\d+|/datasets/\d+/items/\d+', re.I | re.ASCII)
GALLERY_IDENTIFIER = re.compile(r'\bgallery\s*#?\s*\d+|/datasets/\d+/items/\d+', re.I | re.ASCII)
API_FIXTURE_SHA256 = 'cc790128dd367862b982b0ab9f023079c30ffd5fc6cac63ba49b756b7412b594'


def public_document(path: str) -> bool:
    return path.startswith('docs/') or path.endswith(('.md', '.rst')) or path == 'openapi.yaml'


def compile_private_terms(terms: list[str], regex: bool = False) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(term if regex else re.escape(term), re.I | re.ASCII) for term in terms)


def scan_file(path: str, data: bytes, private_terms: tuple[re.Pattern, ...] = ()) -> list[str]:
    if not public_document(path) or path.startswith('docs/legal/licenses/'):
        return []
    errors = []
    if path.startswith('docs/') and Path(path).suffix.lower() in MEDIA_SUFFIXES:
        expected = NUMERICAL_FIGURES.get(path)
        if expected is None or hashlib.sha256(data).hexdigest() != expected:
            errors.append('unreviewed media/tensor; keep individual images private')
        return errors
    if path.startswith('docs/audits/') and path.endswith('.json'):
        errors.append('raw audit JSON belongs in ignored private evidence')
    if b'\x00' in data:
        errors.append('binary payload in a text document')
        return errors
    text = data.decode('utf-8', 'replace')
    if WINDOWS_PATH.search(text):
        errors.append('machine-specific absolute path')
    if private_terms and any(pattern.search(text) for pattern in private_terms):
        errors.append('individual tag/name from the private audit lexicon')
    if path.startswith('docs/') and (GALLERY_IDENTIFIER.search(text) or
            path.startswith('docs/audits/') and INDIVIDUAL_ID.search(text)):
        errors.append('individual gallery/item identifier')
    for match in IMAGE_ENCODING.finditer(data):
        try:
            decoded = base64.b64decode(match.group().split(b',')[-1], validate=True)
        except (ValueError, binascii.Error):
            decoded = b''
        if path != 'openapi.yaml' or len(decoded) != 77 or hashlib.sha256(decoded).hexdigest() != API_FIXTURE_SHA256:
            errors.append('embedded raster/tensor payload')
            break
    if path.startswith('docs/') and re.search(r'<(?:img|image)\b[^>\n]*\b(?:src|srcset|(?:xlink:)?href)\s*=', text, re.I):
        errors.append('embedded HTML/SVG image')
    if path.startswith('docs/'):
        targets = re.findall(r'!\[[^\]]*\]\(([^)\s]+)', text)
        if any(posixpath.normpath(posixpath.join(posixpath.dirname(path), target)) not in NUMERICAL_FIGURES
               for target in targets) or re.search(r'!\[[^\]]*\]\[', text):
            errors.append('unreviewed inline image reference')
    if path.startswith('docs/') and path.endswith('.json'):
        try:
            stack = [json.loads(text)]
            while stack:
                value = stack.pop()
                if isinstance(value, dict):
                    if any(str(k).casefold() in PRIVATE_FIELDS and v not in (None, '', [], {}) for k, v in value.items()):
                        errors.append('per-item prompt/tag/image evidence in public JSON')
                        break
                    stack.extend(value.values())
                elif isinstance(value, list):
                    if len(value) > 4096 and all(type(v) in (int, float) for v in value):
                        errors.append('large numeric payload requires private evidence review')
                        break
                    stack.extend(value)
        except (ValueError, RecursionError):
            errors.append('invalid or excessively nested JSON')
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--private-terms', type=Path, help='Ignored audit lexicon; never commit its contents')
    parser.add_argument('--staged', action='store_true', help='Inspect actual index blobs')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    patterns = ()
    if args.private_terms:
        lexicon = json.loads(args.private_terms.read_text(encoding='utf-8'))
        patterns = compile_private_terms(lexicon['terms'], lexicon.get('regex', False))
    if args.staged:
        entries = subprocess.check_output(['git', 'ls-files', '-s', '-z'], cwd=ROOT).split(b'\x00')
        items = [(entry.split(b'\t', 1)[1].decode(), entry.split(b'\t', 1)[0].split()[1].decode())
                 for entry in entries if entry]
    else:
        names = subprocess.check_output(['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z'], cwd=ROOT)
        items = [(name.decode(), None) for name in names.split(b'\x00') if name]
    findings = []
    count = 0
    for name, oid in items:
        if not public_document(name):
            continue
        path = ROOT / name
        if oid is None and not path.is_file():
            continue
        data = subprocess.check_output(['git', 'cat-file', 'blob', oid], cwd=ROOT) if oid else path.read_bytes()
        count += 1
        findings.extend({'path': name, 'reason': reason} for reason in scan_file(name, data, patterns))
    report = {'checked_documents': count, 'findings': findings, 'staged': args.staged}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    for finding in findings:
        print(f"{finding['path']}: {finding['reason']}")
    print(f'{len(findings)} publication issue(s) in {count} documents.')
    return 1 if findings else 0


if __name__ == '__main__':
    raise SystemExit(main())
