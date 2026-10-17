"""Per-MNT frozen Qwen labels retain true empty-caption lengths and features."""
import torch


def select_empty_condition(embeddings,mask,labels,blank):
    if embeddings.ndim!=3 or mask.shape!=embeddings.shape[:2] or mask.dtype!=torch.bool:
        raise ValueError('MOSS per-MNT positive conditioning shape/mask mismatch')
    if labels is None or labels.shape!=(embeddings.shape[0],) or labels.dtype!=torch.bool:
        raise ValueError('MOSS per-MNT null labels must be a boolean batch vector')
    empty,empty_mask=blank
    if empty_mask.ndim==1:empty_mask=empty_mask.unsqueeze(0)
    if (empty.ndim!=3 or empty.shape[0]!=1 or empty.shape[2]!=embeddings.shape[2]
            or empty_mask.shape!=empty.shape[:2] or empty_mask.dtype!=torch.bool
            or not empty_mask.any() or not mask.any(dim=1).all()):
        raise ValueError('MOSS per-MNT empty-caption conditioning mismatch')
    if not labels.any():return embeddings,mask
    length=max(embeddings.shape[1],empty.shape[1])
    features=embeddings.new_zeros(embeddings.shape[0],length,embeddings.shape[2])
    masks=torch.zeros(embeddings.shape[0],length,device=features.device,dtype=torch.bool)
    features[:,:embeddings.shape[1]]=embeddings
    masks[:,:mask.shape[1]]=mask
    selected=labels.to(device=features.device)
    features[selected]=0;masks[selected]=False
    features[selected,:empty.shape[1]]=empty.detach().to(device=features.device,dtype=features.dtype)
    masks[selected,:empty_mask.shape[1]]=empty_mask.to(device=masks.device)
    return features,masks
