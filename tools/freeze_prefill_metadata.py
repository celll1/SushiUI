"""Freeze scalar subset metadata only; never opens dataset images or models."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle


class Scalars(pickle.Unpickler):
    def find_class(self,*args):raise ValueError('Non-scalar metadata refused')


def freeze(manifest,fixture,output,*,refresh=False):
    if output.exists():raise FileExistsError('Fresh metadata snapshot directory required')
    allowed={str(Path(row['image_path']).resolve()) for row in fixture['records']};seen=set();rows=[]
    if not allowed:raise ValueError('Empty subset fixture')
    output.mkdir(parents=True)
    for row in manifest['records']:
        source=Path(row['path']);before=source.stat();raw=source.read_bytes();after=source.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns):raise ValueError('Metadata changed during snapshot')
        source_sha=hashlib.sha256(raw).hexdigest()
        if source_sha!=row['sha256'] and not refresh:raise ValueError('Source SHA changed; explicit metadata refresh required')
        data=Scalars(io.BytesIO(raw)).load();items=[]
        for item in data['items']:
            path=str(Path(item['image_path']).resolve())
            if path in allowed:items.append(item);seen.add(path)
        payload=dict(data,items=items);target=output/f'dataset-{int(row["dataset_id"])}.pkl'
        if target.exists():raise ValueError('Duplicate metadata dataset ID')
        encoded=pickle.dumps(payload,protocol=4);target.write_bytes(encoded)
        rows.append(dict(dataset_id=row['dataset_id'],path=str(target.resolve()),sha256=hashlib.sha256(encoded).hexdigest(),
            items=len(items),source_sha256=source_sha,previous_source_sha256=row['sha256'],source_refreshed=source_sha!=row['sha256']))
    if seen!=allowed:raise ValueError('Admitted fixture items missing from scalar metadata')
    result=dict(records=rows,subset_only=True,image_reads=0,model_reads=0)
    (output/'metadata-sources.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,required=True);parser.add_argument('--fixture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--refresh-current-metadata',action='store_true')
    args=parser.parse_args()
    result=freeze(json.loads(args.manifest.read_text(encoding='utf-8')),json.loads(args.fixture.read_text(encoding='utf-8')),
        args.output,refresh=args.refresh_current_metadata)
    print('SCALAR_METADATA_FROZEN',sum(row['items'] for row in result['records']),len(result['records']))


if __name__=='__main__':main()
