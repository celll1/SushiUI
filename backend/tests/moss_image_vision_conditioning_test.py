"""Actual native Qwen vision inputs reach the MOSS conditioning/loss graph."""
from copy import deepcopy
import pytest
import torch
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast,Qwen3VLProcessor,Qwen2VLImageProcessor,Qwen3VLVideoProcessor
from core.models.moss_image.conditioning import encode_prompts
from core.models.moss_image.vision_conditioning import prepare_reference_inputs,validate_packet
from moss_image_loader_test import saved_components


def setup(root):
    parts=saved_components(root)
    vocab={f'token_{index}':index for index in range(64)}
    for index,value in ((0,'[UNK]'),(1,'user'),(2,'assistant'),(3,'a'),(4,'cat'),
        (58,'[PAD]'),(59,'<|vision_start|>'),(60,'<|vision_end|>'),(61,'<|image_pad|>'),(62,'<|video_pad|>')):
        del vocab[f'token_{index}'];vocab[value]=index
    raw=Tokenizer(WordLevel(vocab,unk_token='[UNK]'));raw.pre_tokenizer=Whitespace()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=raw,unk_token='[UNK]',pad_token='[PAD]',
        additional_special_tokens=['<|vision_start|>','<|vision_end|>','<|image_pad|>','<|video_pad|>'])
    tokenizer.chat_template="user {% if messages[0]['content'] is string %}{{ messages[0]['content'] }}{% else %}{% for item in messages[0]['content'] %}{% if item['type']=='image' %}<|vision_start|><|image_pad|><|vision_end|> {% else %}{{ item['text'] }}{% endif %}{% endfor %}{% endif %} assistant"
    options=dict(patch_size=2,temporal_patch_size=2,merge_size=2,size={'shortest_edge':16,'longest_edge':64})
    processor=Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(**options),tokenizer=tokenizer,
        video_processor=Qwen3VLVideoProcessor(**options))
    parts['tokenizer']=tokenizer
    return parts,processor


def images():return [Image.new('RGB',(8,8),'red'),Image.new('RGB',(8,4),'blue')]


def encode(parts,processor,refs,*,prompts=None,grad=False,budget=64):
    return encode_prompts(parts['text_encoder'],parts['tokenizer'],prompts or ['a cat']*len(refs),
        device='cpu',max_sequence_length=budget,requires_grad=grad,reference_images=refs,processor=processor)


@pytest.mark.parametrize('dtype',[torch.float32,torch.bfloat16])
def test_actual_image_packet_matches_native_qwen_and_preserves_text_only(tmp_path,dtype):
    parts,processor=setup(tmp_path);model=parts['text_encoder'].to(dtype=dtype)
    refs=[images(),[],[images()[1]]];prompts=['a cat','','a']
    packets=prepare_reference_inputs(model,parts['tokenizer'],processor,prompts,refs,device='cpu',max_sequence_length=64)
    actual,mask=encode(parts,processor,refs,prompts=prompts)
    assert not actual.requires_grad and not mask.requires_grad
    for index,packet in enumerate(packets):
        if packet is None:
            expected,_=encode_prompts(model,parts['tokenizer'],[prompts[index]],device='cpu',max_sequence_length=64)
        else:
            with torch.no_grad():expected=model(**packet,use_cache=False,return_dict=True).last_hidden_state
        length=expected.shape[1]
        torch.testing.assert_close(actual[index,:length],expected[0],atol=0,rtol=0)
        assert mask[index,:length].all() and not mask[index,length:].any()
        assert actual[index,length:].count_nonzero()==0
    baseline,base_mask=encode_prompts(model,parts['tokenizer'],prompts,device='cpu',max_sequence_length=64)
    plain,plain_mask=encode(parts,None,[[],[],[]],prompts=prompts)
    torch.testing.assert_close(plain,baseline,atol=0,rtol=0);assert torch.equal(plain_mask,base_mask)
    swapped,_=encode(parts,processor,[[Image.new('RGB',(8,8),'green'),images()[1]]])
    assert not torch.equal(actual[:1,:swapped.shape[1]],swapped)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('ownership',['vision','language','joint'])
def test_real_moss_loss_routes_visual_and_language_gradients(tmp_path,ownership,*,packed=False,dtype=torch.float32,checkpointing=False):
    parts,processor=setup(tmp_path)
    if packed:
        from moss_image_text_training_test import pack_text
        from core.models.moss_image.text import load_text_encoder
        pack_text(tmp_path)
        parts['text_encoder']=load_text_encoder(tmp_path/'shared'/'text_encoder',dtype=dtype)
    model=parts['text_encoder'].to(dtype=dtype);dit=parts['transformer'].to(dtype=dtype)
    model.requires_grad_(False);dit.requires_grad_(False)
    if checkpointing:
        model.train();model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if ownership in ('vision','joint'):model.visual.requires_grad_(True)
    if ownership in ('language','joint'):model.language_model.requires_grad_(True)
    original={key:value.detach().clone() for key,value in model.state_dict().items()}
    embedding,mask=encode(parts,processor,[images()],grad=True)
    latent=torch.linspace(-1,1,128,dtype=dtype).reshape(1,8,4,4)
    prediction=dit(latent,torch.tensor([400.]),embedding,mask).sample
    prediction.float().square().mean().backward()
    for name,module in (('vision',model.visual),('language',model.language_model)):
        expected=ownership in (name,'joint')
        assert any(p.grad is not None and p.grad.abs().sum()>0 for p in module.parameters())==expected
    assert all(p.grad is None for p in dit.parameters())
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.001)
    optimizer.step()
    for name,prefix in (('vision','visual.'),('language','language_model.')):
        changed=any(not torch.equal(value,model.state_dict()[key]) for key,value in original.items() if key.startswith(prefix))
        assert changed==(ownership in (name,'joint'))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('damage',['batch','flat','type','processor','geometry','tokens','budget','reserved'])
def test_reference_inputs_refuse_before_encoder_forward(tmp_path,monkeypatch,damage):
    parts,processor=setup(tmp_path);refs=[images()];budget=64
    if damage=='batch':refs=[]
    elif damage=='flat':refs=images()
    elif damage=='type':refs=[['not an image']]
    elif damage=='processor':processor=None
    elif damage=='geometry':processor.image_processor.patch_size=4
    elif damage=='tokens':parts['text_encoder'].config.image_token_id=57
    elif damage=='budget':budget=3
    def forbidden(*args,**kwargs):raise AssertionError('Malformed image packet must refuse before Qwen forward')
    monkeypatch.setattr(parts['text_encoder'],'forward',forbidden)
    with pytest.raises(ValueError):encode(parts,processor,refs,prompts=['<|image_pad|>'] if damage=='reserved' else None,budget=budget)
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('damage',['grid','patches','nan','types','placeholder','mask','missing','video','non_tensor'])
def test_processor_packet_integrity(tmp_path,damage):
    parts,processor=setup(tmp_path);model=parts['text_encoder']
    packet=prepare_reference_inputs(model,parts['tokenizer'],processor,['a'],[images()],device='cpu',max_sequence_length=64)[0]
    packet=deepcopy(packet)
    if damage=='grid':packet['image_grid_thw'][0,1]=3
    elif damage=='patches':packet['pixel_values']=packet['pixel_values'][:-1]
    elif damage=='nan':packet['pixel_values'][0,0]=float('nan')
    elif damage=='types':packet['mm_token_type_ids'].zero_()
    elif damage=='placeholder':packet['input_ids'][packet['input_ids']==model.config.vision_start_token_id]=1
    elif damage=='mask':packet['attention_mask'][0,0]=0
    elif damage=='missing':del packet['mm_token_type_ids']
    elif damage=='video':packet['video_grid_thw']=torch.ones(1,3,dtype=torch.long)
    elif damage=='non_tensor':packet['mm_token_type_ids']=None
    with pytest.raises(ValueError):validate_packet(model,packet,2,64)


@pytest.mark.parametrize('failure',[False,True])
def test_reference_position_state_is_restored_on_success_or_failure(tmp_path,monkeypatch,failure):
    parts,processor=setup(tmp_path);model=parts['text_encoder'];previous=torch.tensor([[17]])
    model.rope_deltas=previous
    if failure:
        native=model.forward
        def fail(*args,**kwargs):
            native(*args,**kwargs)
            raise RuntimeError('interrupted image forward')
        monkeypatch.setattr(model,'forward',fail)
        with pytest.raises(RuntimeError,match='interrupted'):encode(parts,processor,[images()])
    else:encode(parts,processor,[images()])
    assert model.rope_deltas is previous


def test_late_packet_budget_failure_precedes_all_qwen_forwards(tmp_path,monkeypatch):
    parts,processor=setup(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('All reference packets must validate before forwarding')
    monkeypatch.setattr(parts['text_encoder'],'forward',forbidden)
    with pytest.raises(ValueError,match='budget'):
        encode(parts,processor,[[images()[0]],[images()[0]]],prompts=['a','a '*80],budget=32)


def test_local_processor_encoder_and_optimizer_roundtrip(tmp_path):
    from safetensors.torch import save_file
    from core.models.moss_image.text import load_text_encoder
    parts,processor=setup(tmp_path);model=parts['text_encoder'];dit=parts['transformer']
    model.requires_grad_(False);model.visual.requires_grad_(True);dit.requires_grad_(False)
    optimizer=torch.optim.AdamW(model.visual.parameters(),lr=.001)
    def update(components,active_processor,active_optimizer):
        active_optimizer.zero_grad(set_to_none=True)
        embedding,mask=encode(components,active_processor,[images()],grad=True)
        dit(torch.linspace(-1,1,128).reshape(1,8,4,4),torch.tensor([400.]),embedding,mask).sample.square().mean().backward()
        active_optimizer.step()
    update(parts,processor,optimizer)
    folder=tmp_path/'restored';folder.mkdir()
    processor.save_pretrained(folder)
    model.config.to_json_file(folder/'config.json')
    save_file({key:value.contiguous() for key,value in model.state_dict().items()},str(folder/'model.safetensors'))
    restored_processor=Qwen3VLProcessor.from_pretrained(folder,local_files_only=True)
    restored=load_text_encoder(folder,dtype=torch.float32)
    restored.requires_grad_(False);restored.visual.requires_grad_(True)
    other=dict(parts,text_encoder=restored,tokenizer=restored_processor.tokenizer)
    for actual,wanted in zip(encode(parts,processor,[images()]),encode(other,restored_processor,[images()])):
        torch.testing.assert_close(actual,wanted,atol=0,rtol=0)
    continued=torch.optim.AdamW(restored.visual.parameters(),lr=.001)
    continued.load_state_dict(deepcopy(optimizer.state_dict()))
    update(parts,processor,optimizer);update(other,restored_processor,continued)
    for key,value in model.state_dict().items():torch.testing.assert_close(value,restored.state_dict()[key],atol=0,rtol=0)
    expected=optimizer.state_dict()['state'];actual=continued.state_dict()['state']
    for index,state in expected.items():
        for key,value in state.items():
            if torch.is_tensor(value):torch.testing.assert_close(value,actual[index][key],atol=0,rtol=0)
            else:assert value==actual[index][key]
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('flag',['train_image_encoder','train_vision_encoder','use_reference_images','vision_encoder_path'])
def test_public_vision_flags_remain_refused_until_complete_wiring(tmp_path,monkeypatch,flag):
    from core.models.moss_image.training_options import preflight_training
    from core.models.moss_image import loader
    setup(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('Unwired public vision mode must refuse before component load')
    monkeypatch.setattr(loader,'load_components',forbidden)
    config=dict(base_model_path=str(tmp_path/'base'),training_method='lora',train_unet=True,
        **{flag:'missing.safetensors' if flag=='vision_encoder_path' else True})
    with pytest.raises(ValueError):preflight_training(config,method='lora')

@pytest.mark.parametrize('packed,dtype,checkpointing',[
    (True,torch.float32,False),(True,torch.bfloat16,False),
    (False,torch.float32,True),(True,torch.float32,True)])
def test_visual_gradients_cross_frozen_packed_or_checkpointed_language(tmp_path,packed,dtype,checkpointing):
    test_real_moss_loss_routes_visual_and_language_gradients(tmp_path,'vision',packed=packed,dtype=dtype,checkpointing=checkpointing)