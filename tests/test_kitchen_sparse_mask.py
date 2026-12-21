import torch

from robopolicy.kitchen_sparse_mask import sparse_foreground_loss


def test_a_single_native_pixel_survives_downsampling_and_improves_the_objective():
    truth = torch.zeros(2,96,96,dtype=torch.bool)
    truth[0,50,43] = True
    background = torch.full((2,24,24),-5.)
    correct = background.clone()
    correct[0,12,10] = 5.
    assert sparse_foreground_loss(correct,truth)<sparse_foreground_loss(background,truth)
    scores = background.clone().requires_grad_()
    sparse_foreground_loss(scores,truth).backward()
    assert scores.grad[0,12,10]<0
    assert scores.grad[1,12,10]>0
