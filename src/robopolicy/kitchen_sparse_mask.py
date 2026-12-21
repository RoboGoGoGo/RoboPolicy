"""Balance supervision of small visible objects against much larger backgrounds."""

from torch.nn import functional as fn


def sparse_foreground_loss(logits, native_masks):
    """Retain even small occupied feature cells and avoid an all-background optimum."""
    if logits.ndim!=3 or native_masks.ndim!=3 or len(logits)!=len(native_masks):
        raise ValueError("Visual mask logits and native masks need aligned image batches")
    target = fn.adaptive_max_pool2d(native_masks.float().unsqueeze(1),logits.shape[-2:])[:,0]
    positive = target.sum((-1,-2))
    negative = (1-target).sum((-1,-2))
    positive_loss = (fn.softplus(-logits)*target).sum((-1,-2))/positive.clamp_min(1)
    negative_loss = (fn.softplus(logits)*(1-target)).sum((-1,-2))/negative.clamp_min(1)
    active = positive>0
    balanced = (positive_loss+negative_loss)/(1.+active.float())
    prediction = logits.sigmoid()
    overlap = (2*(prediction*target).sum((-1,-2))+1)/(prediction.sum((-1,-2))+positive+1)
    return (balanced+1.-overlap).mean()
