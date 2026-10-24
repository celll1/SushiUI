"""Metadata-only admission before agent-operated real-image reads."""
from pathlib import Path

RATINGS={'g':'general','s':'sensitive','q':'questionable','e':'explicit',
         'general':'general','sensitive':'sensitive','questionable':'questionable','explicit':'explicit'}

def admit_general(record, expected_path):
    if Path(record['image_path']).resolve()!=Path(expected_path).resolve():
        raise ValueError('General image admission: source path changed')
    ratings=set()
    def add(value):
        token=str(value).strip().casefold()
        if token.startswith('rating:'):token=token.split(':',1)[1].strip()
        if token not in RATINGS:raise ValueError('General image admission: unknown rating')
        ratings.add(RATINGS[token])
    for caption in record.get('captions',()):
        if str(caption.get('source_field','')).casefold()=='rating' or str(caption.get('caption_type','')).casefold()=='rating':
            add(caption['content'])
        if caption.get('caption_type')=='tags':
            for token in caption['content'].split(','):
                token=token.strip().casefold()
                if token in ('general','sensitive','questionable','explicit') or token.startswith('rating:'):add(token)
        for tag in caption.get('tag_data') or ():
            if str(tag.get('category','')).casefold()=='rating':add(tag['tag'])
    if ratings!={'general'}:raise ValueError('General image admission: missing or conflicting rating')
    return {'rating':'general','item_id':record['id'],'dataset_id':record['dataset_id']}
