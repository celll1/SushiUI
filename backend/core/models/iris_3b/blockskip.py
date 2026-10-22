"""Two-stream folded trunk execution with replayed dropout randomness."""
import torch
from api.param_defaults import TRAINING_DEFAULTS


def validate(options, depth=None):
    enabled=options.get("blockskip_enable",TRAINING_DEFAULTS["blockskip_enable"])
    if type(enabled) is not bool:
        raise ValueError("Iris blockskip_enable requires a boolean")
    if not enabled:return None
    front=options.get("blockskip_front",TRAINING_DEFAULTS["blockskip_front"])
    back=options.get("blockskip_back",TRAINING_DEFAULTS["blockskip_back"])
    if any(type(value) is not int or value<0 for value in (front,back)):
        raise ValueError("Iris blockskip_front/back require nonnegative integers")
    if depth is not None and front+back>=depth:
        raise ValueError("Iris folded BlockSkip requires at least one middle trunk block")
    method=options.get("training_method")
    if method not in (None,"full","full_finetune","lora","controlnet"):
        raise ValueError("Iris folded BlockSkip supports full fine-tune, LoRA and native Control")
    for key in ("tread_enable","block_skip_rate"):
        if options.get(key,TRAINING_DEFAULTS[key]):
            raise ValueError(f"Iris folded BlockSkip cannot combine with {key}")
    if options.get("blocks_to_swap",TRAINING_DEFAULTS["blocks_to_swap"]):
        from .partition_training import config_value
        if not config_value(options,"training_enabled"):
            raise ValueError("Iris folded BlockSkip with Block Swap requires region training")
    return front,back


def folded_trunk(model,s,y,cond,rope_img,rope_txt,options,capture,policy,every,*,control_context=None,grid=None,block_capture=None):
    from .checkpointing import main_policy,run_region
    front,back=validate(dict(options,blockskip_enable=True),len(model.blocks))
    end=len(model.blocks)-back
    if any(not front<index<=end for index in capture):
        raise ValueError("Iris folded BlockSkip captures must be inside the middle trunk")
    def run(index,a,b,checkpoint):
        from .control_network import controlled_block
        output=run_region(model,controlled_block(model.blocks[index],control_context,stream="blocks",index=index,grid=grid),
                         (a,b,cond,rope_img,rope_txt),main_policy(model,checkpoint,index),index,every)
        if block_capture is not None:block_capture(f"blocks.{index}",output[0])
        return output
    if not front and not back:
        features={}
        for index in range(len(model.blocks)):
            s,y=run(index,s,y,policy)
            if index+1 in capture:features[index+1]=s
        return s,y,features
    cuda=s.device.type=="cuda"
    devices=[s.device.index] if cuda else []
    with torch.no_grad():
        a,b=s,y
        for index in range(len(model.blocks)):
            if index==front:
                first_a,first_b=a.detach(),b.detach()
                cpu_state=torch.get_rng_state()
                cuda_state=torch.cuda.get_rng_state(s.device) if cuda else None
            if index==end:last_a,last_b=a,b
            a,b=run(index,a,b,"none")
        if end==len(model.blocks):last_a,last_b=a,b
        delta_a,delta_b=a-last_a,b-last_b
    # Replay consumes the middle's masks once; the PiT head sees full-pass RNG.
    with torch.random.fork_rng(devices=devices):
        torch.set_rng_state(cpu_state)
        if cuda:torch.cuda.set_rng_state(cuda_state,s.device)
        a=first_a+(s-s.detach())
        b=first_b+(y-y.detach())
        features={}
        for index in range(front,end):
            a,b=run(index,a,b,policy)
            if index+1 in capture:features[index+1]=a
        return a+delta_a,b+delta_b,features
