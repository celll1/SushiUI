"""Native Control conditioning identity refuses mismatches before any mutation."""
from copy import deepcopy
import json
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import AddedToken
from iris_3b_full_trainer_test import cpu_threads
from iris_3b_text_artifacts_test import fixture
from iris_3b_control_text_artifacts_test import network,equal_state
from core.models.iris_3b.conditioning_contract import conditioning_contract,METADATA_KEY
from core.models.iris_3b.control_artifacts import save_control,load_control,restore_control,inspect_control
from core.models.iris_3b.control_generation import control_decoder
from core.models.iris_3b.text_artifacts import decoder_artifact


def save(tmp_path,model,encoder,kind='lllite',decoder=True):
    path=tmp_path/'control.safetensors'
    control=network(model,kind)
    save_control(control,model,path,step=2,epoch=0,
                 text_decoder=decoder_artifact(encoder.decoder) if decoder else None,
                 text_conditioning=conditioning_contract(encoder))
    return path,control


@pytest.mark.parametrize('kind',['lllite','standard'])
def test_contract_roundtrip_restore_generation_and_request_rollback(tmp_path,kind):
    model,cfg,encoder=fixture(tmp_path)
    original=deepcopy(encoder.decoder.state_dict())
    contract=conditioning_contract(encoder)
    with torch.no_grad():next(encoder.decoder.parameters()).add_(.1)
    learned=deepcopy(encoder.decoder.state_dict())
    path,source=save(tmp_path,model,encoder,kind)
    loaded,_=load_control(path,model,device='cpu',dtype=torch.float32)
    assert loaded._iris_text_conditioning_contract==contract
    encoder.decoder.load_state_dict(original)
    with control_decoder(encoder,[loaded]):equal_state(encoder.decoder.state_dict(),learned)
    equal_state(encoder.decoder.state_dict(),original)
    target=network(model,kind)
    restore_control(target,model,path,text_encoder=encoder,require_text_decoder=True,require_conditioning=True)
    equal_state(target.state_dict(),source.state_dict())
    equal_state(encoder.decoder.state_dict(),learned)
    assert target._iris_text_conditioning_contract==contract
    assert inspect_control(path)['step']==2


@pytest.mark.parametrize('fault',['layers','length','prefix','suffix','pad','tokenizer','special_tokens','overflow','dim'])
@pytest.mark.parametrize('decoder',[True,False])
def test_semantic_mismatch_refuses_generation_and_restore_before_mutation(tmp_path,fault,decoder):
    model,cfg,encoder=fixture(tmp_path)
    path,source=save(tmp_path,model,encoder,decoder=decoder)
    loaded,_=load_control(path,model,device='cpu',dtype=torch.float32)
    if fault=='layers':encoder.hidden_layers=(1,)
    elif fault=='length':encoder.max_length+=1;encoder.caption_budget+=1
    elif fault=='prefix':encoder._prefix_ids[0]+=1
    elif fault=='suffix':encoder._suffix_ids[0]+=1
    elif fault=='pad':encoder._pad_id+=1
    elif fault=='tokenizer':encoder.tokenizer.backend_tokenizer.add_tokens([AddedToken('new_semantic_token')])
    elif fault=='special_tokens':encoder.tokenizer.split_special_tokens=True
    elif fault=='overflow':encoder.cfg.on_caption_overflow='error'
    else:encoder.dim+=1
    before=deepcopy(encoder.decoder.state_dict());target=network(model,'lllite')
    control=deepcopy(target.state_dict())
    with pytest.raises(ValueError,match='conditioning/tokenizer'):
        with control_decoder(encoder,[loaded]):pytest.fail('Mismatched conditioning entered generation')
    with pytest.raises(ValueError,match='conditioning/tokenizer'):
        restore_control(target,model,path,text_encoder=encoder)
    equal_state(target.state_dict(),control);equal_state(encoder.decoder.state_dict(),before)
    assert not hasattr(encoder,'_iris_decoder_checkpoint_identity')


def test_identity_ignores_paths_residency_attention_and_observability(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    before=conditioning_contract(encoder)
    encoder.cfg.pretrained='different/local/path'
    encoder.cfg.dtype='float16';encoder.cfg.attn_implementation='eager'
    encoder.cfg.null_embed_dir='different/cache';encoder.cfg.compile=True
    encoder.cfg.on_caption_overflow='silent';encoder.calls=127;encoder.overflow_tokens=1024
    encoder.tokenizer.backend_tokenizer.enable_padding(length=1024)
    encoder.tokenizer.backend_tokenizer.enable_truncation(max_length=1024)
    assert conditioning_contract(encoder)==before


@pytest.mark.parametrize('fault',['version','keys','layers','token_id','budget','digest','overflow','empty_prefix','duplicate','oversized','decoder_dim','decoder_layers','model_length','special_tokens'])
def test_malformed_contract_refused_during_header_inspection(tmp_path,fault):
    model,cfg,encoder=fixture(tmp_path)
    path,_=save(tmp_path,model,encoder)
    with safe_open(str(path),framework='pt',device='cpu') as handle:
        state={key:handle.get_tensor(key) for key in handle.keys()};metadata=handle.metadata()
    contract=json.loads(metadata[METADATA_KEY])
    if fault=='version':contract['schema_version']=True
    elif fault=='keys':contract['unknown']='x'
    elif fault=='layers':contract['hidden_layers']=[1,1]
    elif fault=='token_id':contract['prefix_ids']=[True]
    elif fault=='budget':contract['caption_budget']+=1
    elif fault=='digest':contract['tokenizer_sha256']='g'*64
    elif fault=='overflow':contract['overflow']='ignore'
    elif fault=='empty_prefix':contract['prefix_ids']=[]
    elif fault=='decoder_dim':contract['dim']+=1
    elif fault=='decoder_layers':contract['hidden_layers']=[999]
    elif fault=='model_length':contract['max_length']+=1;contract['caption_budget']+=1
    elif fault=='special_tokens':contract['split_special_tokens']=1
    raw=json.dumps(contract)
    if fault=='duplicate':raw=raw[:-1]+',"dim":32}'
    elif fault=='oversized':raw=' '*65537
    metadata[METADATA_KEY]=raw
    save_file(state,str(path),metadata=metadata)
    with pytest.raises(ValueError,match='conditioning'):
        inspect_control(path)
    with pytest.raises(ValueError,match='conditioning'):
        load_control(path,model,device='cpu',dtype=torch.float32)


def test_legacy_compatibility_and_strict_decoder_resume_contract(tmp_path):
    model,cfg,encoder=fixture(tmp_path)
    source=network(model,'lllite');path=tmp_path/'legacy.safetensors'
    save_control(source,model,path,step=2,epoch=0,text_decoder=decoder_artifact(encoder.decoder))
    loaded,_=load_control(path,model,device='cpu',dtype=torch.float32)
    assert loaded._iris_text_conditioning_contract is None
    with control_decoder(encoder,[loaded]):pass
    target=network(model,'lllite');control=deepcopy(target.state_dict());text=deepcopy(encoder.decoder.state_dict())
    with pytest.raises(ValueError,match='requires its text conditioning'):
        restore_control(target,model,path,text_encoder=encoder,require_conditioning=True)
    equal_state(target.state_dict(),control);equal_state(encoder.decoder.state_dict(),text)
    restore_control(target,model,path,text_encoder=encoder)
    assert target._iris_text_conditioning_contract is None


@pytest.mark.parametrize('fault',['dim','layers','oversized'])
def test_export_contract_decoder_mismatch_preserves_existing_file(tmp_path,fault):
    model,cfg,encoder=fixture(tmp_path)
    path,source=save(tmp_path,model,encoder)
    before=path.read_bytes();contract=conditioning_contract(encoder)
    if fault=='dim':contract['dim']+=1
    elif fault=='layers':contract['hidden_layers']=[999]
    else:contract['prefix_ids']=[10**30]*4096
    with pytest.raises(ValueError,match='conditioning'):
        save_control(source,model,path,step=3,epoch=0,text_decoder=decoder_artifact(encoder.decoder),text_conditioning=contract)
    assert path.read_bytes()==before


@pytest.mark.parametrize('kind',['lllite','standard'])
def test_pretrained_adapter_refuses_conditioning_before_decoder_changes(tmp_path,kind):
    from types import SimpleNamespace
    from api.param_defaults import TRAINING_DEFAULTS
    from core.training.adapters.iris_3b_control_adapter import Iris3BControlAdapter
    model,cfg,encoder=fixture(tmp_path);model.requires_grad_(False)
    original=deepcopy(encoder.decoder.state_dict())
    with torch.no_grad():next(encoder.decoder.parameters()).add_(.1)
    path,_=save(tmp_path,model,encoder,kind)
    encoder.decoder.load_state_dict(original);encoder._pad_id+=1
    owner=SimpleNamespace(transformer=model,iris_3b_encoder=encoder,
                          blocks_to_swap=TRAINING_DEFAULTS['blocks_to_swap'],
                          lllite_conditioning_channels=5,lllite_rank=3,weight_dtype=torch.float32)
    adapter=Iris3BControlAdapter(owner,kind,3)
    with pytest.raises(ValueError,match='conditioning/tokenizer'):
        adapter.create_controlnet(True,str(path))
    equal_state(encoder.decoder.state_dict(),original)
    assert not hasattr(encoder,'_iris_decoder_checkpoint_identity')
