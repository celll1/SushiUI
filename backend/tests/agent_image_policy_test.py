"""Agent admission must fail closed before any image is opened."""
import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from agent_image_policy import admit_general

def record(*tokens):
    return {'id':12,'dataset_id':19,'image_path':'general.png','captions':[{'caption_type':'tags','content':','.join(tokens)}]}

@pytest.mark.parametrize('token',['general','rating:general','rating:g'])
def test_exact_general_admitted_without_image_io(token):
    assert admit_general(record(token),'general.png')['rating']=='general'

@pytest.mark.parametrize('token',['sensitive','questionable','explicit','rating:s','rating:q','rating:e','rating:unknown'])
def test_conflict_or_unknown_refused_even_with_general(token):
    with pytest.raises(ValueError):admit_general(record('general',token),'general.png')

def test_missing_rating_or_path_change_refused():
    with pytest.raises(ValueError):admit_general(record('landscape'),'general.png')
    with pytest.raises(ValueError):admit_general(record('general'),'other.png')

def test_metadata_and_categorized_rating_conflicts_are_not_ignored():
    a=record('general');a['captions'].append({'caption_type':'metadata','source_field':'rating','content':'e'})
    with pytest.raises(ValueError):admit_general(a,'general.png')
    a=record('general');a['captions'][0]['tag_data']=[{'category':'Rating','tag':'sensitive'}]
    with pytest.raises(ValueError):admit_general(a,'general.png')
