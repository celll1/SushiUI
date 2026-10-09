"""Instance-local normalized attention guidance for text-first Iris trunks."""
import math
import torch

NAG_KEYS=("nag_enable","nag_scale","nag_tau","nag_alpha","nag_sigma_end","nag_negative_prompt")

def resolve_nag(params=None):
    from api.param_defaults import GENERATION_DEFAULTS
    result={key:GENERATION_DEFAULTS[key] for key in NAG_KEYS}
    if params:result.update({key:params[key] for key in NAG_KEYS if key in params})
    if type(result["nag_enable"]) is not bool or not isinstance(result["nag_negative_prompt"],str):
        raise ValueError("Iris NAG requires a boolean enable and string negative prompt")
    for key in NAG_KEYS[1:5]:
        value=result[key]
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(f"Iris {key} must be finite and nonnegative")
    if result["nag_tau"]<=0 or result["nag_alpha"]>1:
        raise ValueError("Iris NAG requires positive tau and alpha in [0,1]")
    return result

def enabled(controls):
    return controls["nag_enable"] and controls["nag_scale"]!=1 and controls["nag_alpha"]!=0

def guide_attention(output, context):
    from core.inference.nag_dit import nag_guidance
    batch,start,text_len,controls=context
    expected=start+2*batch
    if output.shape[0]!=expected or not 0<=text_len<output.shape[2]:
        raise ValueError("Iris NAG attention batch/token layout mismatch")
    tokens=output.transpose(1,2)
    positive=tokens[start:start+batch,text_len:]
    negative=tokens[-batch:,text_len:]
    shape=positive.shape
    guided=nag_guidance(positive.reshape(*shape[:2],-1),negative.reshape(*shape[:2],-1),scale=controls["nag_scale"],tau=controls["nag_tau"],alpha=controls["nag_alpha"],norm_p=2).reshape(shape)
    result=tokens.clone()
    result[start:start+batch,text_len:]=guided
    result[-batch:,text_len:]=guided
    return result.transpose(1,2)
