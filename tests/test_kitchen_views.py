import torch

from robopolicy.kitchen_views import remove_random_views, same_camera_subset


def test_subset_accepts_only_unchanged_named_calibrated_views():
    sizes = {"left": [96,96,3],"right": [96,96,3],"wrist": [96,96,3]}
    trained = {"camera_shapes": sizes,"camera_vertical_fov_deg": {"left": 58.,"right": 58.},
               "camera_rig":"native","robots":["BodyA"]}
    wrist_only = {"camera_shapes":{"wrist": sizes["wrist"]},"camera_rig":"native","robots":["BodyA"]}
    assert same_camera_subset(wrist_only,trained)
    assert not same_camera_subset({**wrist_only,"camera_shapes":{}},trained)
    assert not same_camera_subset({**wrist_only,"robots":["BodyB"]},trained)
    assert not same_camera_subset({**wrist_only,"camera_rig":"other"},trained)
    assert not same_camera_subset({**wrist_only,"camera_shapes":{"left":[96,96,3]}},trained)


def test_training_dropout_uses_whole_views_and_never_removes_every_view():
    images = torch.ones(256,3,3,8,8)
    edited = remove_random_views(images,.65,generator=torch.Generator().manual_seed(19))
    kept = edited.any(dim=(2,3,4))
    assert bool(kept.any(dim=1).all())
    assert bool((kept.sum(1)==1).any()) and bool((kept.sum(1)==2).any()) and bool((kept.sum(1)==3).any())
    assert torch.equal(edited,images*kept[:,:,None,None,None])
