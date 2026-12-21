"""Allow only calibrated camera subsets under an unchanged robot contract."""


def same_camera_subset(observed, trained):
    if observed == trained:
        return True
    available = observed.get("camera_shapes", {})
    expected = trained.get("camera_shapes", {})
    if not available or any(name not in expected or expected[name] != shape for name,shape in available.items()):
        return False
    ignored = {"camera_shapes", "camera_vertical_fov_deg"}
    if ({k:v for k,v in observed.items() if k not in ignored}
            != {k:v for k,v in trained.items() if k not in ignored}):
        return False
    original_fov = trained.get("camera_vertical_fov_deg",{})
    return observed.get("camera_vertical_fov_deg",{}) == {name:value for name,value in original_fov.items()
                                                          if name in available}


def remove_random_views(images, probability, *, generator=None):
    """Train on whole-view dropouts without dropping all views from any example."""
    import torch

    batch, views = images.shape[:2]
    if views < 2 or not 0 < probability < 1:
        raise ValueError("Camera dropout requires two views and a probability strictly between zero and one")
    device = images.device
    noise = torch.rand(batch,views,device=device,generator=generator)
    keep = noise >= probability
    best = noise.argmax(dim=1,keepdim=True)
    keep.scatter_(1,best,True)
    return images*keep[:,:,None,None,None]
