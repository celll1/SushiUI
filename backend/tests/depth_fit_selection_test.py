"""Selection uses private fitting rows and restores a better initialization."""
import torch

from core.depth.selection import FitSelection,split


def call(model,args,kwargs):
    return model(*args,**kwargs)


def test_fit_prompt_split_is_disjoint_and_covers_trajectory():
    rows=[dict(prompt=p,ordinal=i) for p in (0,1) for i in range(8)]
    fitting,validation,reused=split(rows)
    assert not reused and len(validation)==6
    assert not {id(r) for r in fitting}&{id(r) for r in validation}
    assert {r['prompt'] for r in validation}=={0,1}
    assert {r['ordinal'] for r in validation}=={0,4,7}


def test_selection_restores_best_without_using_public_holdout():
    model=torch.nn.Linear(1,1,bias=False)
    model.weight.data.fill_(1)
    row=dict(args=(torch.ones(1,1),),kwargs={},target=torch.ones(1,1),prompt=0)
    selection=FitSelection(model,[row],call)
    selection.track(model.parameters())
    model.weight.data.fill_(4)
    selection.consider(1)
    selection.restore()
    assert model.weight.item()==1 and selection.selected_update==0
    assert selection.report()['snapshot_bytes']==4


def test_selection_tracks_newly_trainable_parameters_and_updates_snapshot():
    model=torch.nn.Linear(1,1)
    model.weight.data.fill_(0);model.bias.data.fill_(0)
    row=dict(args=(torch.ones(1,1),),kwargs={},target=torch.ones(1,1),prompt=0)
    selection=FitSelection(model,[row],call)
    selection.track([model.weight])
    model.weight.data.fill_(.5)
    selection.consider(1)
    selection.track([model.bias])
    model.bias.data.fill_(.5)
    selection.consider(2)
    model.weight.data.fill_(4);model.bias.data.fill_(4)
    selection.restore()
    assert model.weight.item()==.5 and model.bias.item()==.5
    assert selection.selected_update==2
