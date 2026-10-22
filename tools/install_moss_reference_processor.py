"""Install compatible local Qwen processor config for MOSS without model weights."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True)
    parser.add_argument('--source',type=Path,required=True,help='Local Qwen config.json and preprocessor_config.json')
    parser.add_argument('--destination',type=Path)
    parser.add_argument('--source-info',type=Path,help='Optional JSON provenance such as repo and pinned revision')
    args=parser.parse_args()
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'backend'))
    from core.models.moss_image.reference_processor import install
    source_info=json.loads(args.source_info.read_text(encoding='utf-8')) if args.source_info else None
    folder,record=install(args.model,args.source,destination=args.destination,source_info=source_info)
    print(json.dumps(dict(path=str(folder),**record),ensure_ascii=False))


if __name__=='__main__':main()
