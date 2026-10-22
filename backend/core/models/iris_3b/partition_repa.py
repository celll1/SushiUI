"""Area-weighted core alignment against one whole-image teacher grid."""
from core.training.repa import prepare_repa_targets,project_repa_alignment,record_repa_alignment


def prepare(trainer,ctx,plan):
    depth=getattr(trainer.transformer,'_repa_tap_depth',None)
    if not getattr(trainer,'repa_enable',False) or ctx.repa_pixels is None or depth is None:return None
    trainer._ensure_repa_on_device()
    targets=prepare_repa_targets(trainer,ctx.repa_pixels,plan.full_height,plan.full_width)
    if targets.ndim!=3 or targets.shape[1]!=plan.full_tokens:
        raise ValueError('Iris region REPA teacher grid disagrees with the canvas')
    return int(depth)+1,targets.reshape(targets.shape[0],plan.full_height,plan.full_width,-1)


def core_loss(trainer,output,prepared,region,plan,index):
    depth,targets=prepared
    features=output.features[depth]
    height,width=region.input.bottom-region.input.top,region.input.right-region.input.left
    if features.ndim!=3 or features.shape[:2]!=(targets.shape[0],height*width):
        raise ValueError('Iris region REPA tap does not restore the complete input grid')
    box=region.core_in_input
    student=features.reshape(features.shape[0],height,width,-1)[:,box.top:box.bottom,box.left:box.right]
    box=region.core
    target=targets[:,box.top:box.bottom,box.left:box.right]
    alignment=project_repa_alignment(trainer,student.flatten(1,2),target.flatten(1,2),
        profile_name=f'projector_region_{index}')
    return alignment*(region.core.tokens/plan.full_tokens)


def record(trainer,value):
    record_repa_alignment(trainer,value)
