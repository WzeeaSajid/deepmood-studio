import torch
import pytest
from deepmood.model import MoodTransferNet,model_parameters,stats
from deepmood.targets import palette_target,training_loss


def test_model_shape_and_backprop():
    torch.manual_seed(3)
    net=MoodTransferNet(width=8)
    source=torch.rand(2,3,16,21)
    ref=torch.rand(2,3,23,19)
    output=net(source,ref)
    assert output.shape==source.shape
    target=palette_target(source,ref)
    loss,_=training_loss(output,target,source)
    loss.backward()
    assert torch.isfinite(loss)
    assert net.affine.weight.grad is not None
    assert model_parameters(net)>0


def test_model_initial_identity():
    net=MoodTransferNet(width=8)
    x=torch.rand(1,3,16,16)
    y=torch.rand(1,3,17,21)
    assert torch.allclose(net(x,y),x,atol=1e-6)


def test_reference_conditioning():
    torch.manual_seed(10)
    net=MoodTransferNet(width=8)
    x=torch.rand(1,3,16,16)
    ref1=torch.zeros(1,3,16,16)
    ref2=torch.ones(1,3,16,16)
    with torch.no_grad():
        # Force a known non-zero learned affine effect to verify reference pathway.
        net.affine.weight.fill_(0.1)
        out1=net(x,ref1)
        out2=net(x,ref2)
    assert not torch.allclose(out1,out2)


def test_pseudo_target_reference_effect():
    x=torch.ones(1,3,16,16)*.5
    r=torch.ones(1,3,16,16)*.8
    target=palette_target(x,r)
    assert float(target.mean())>float(x.mean())
    assert not torch.allclose(target,x)


def test_bad_input():
    net=MoodTransferNet(width=8)
    with pytest.raises(ValueError):
        net(torch.zeros(1,1,16,16),torch.zeros(1,3,16,16))
    with pytest.raises(ValueError):
        net(torch.zeros(1,3,16,16),torch.zeros(2,3,16,16))


def test_stats():
    x=torch.ones(2,3,10,10)*.4
    s=stats(x)
    assert s.shape==(2,6)
    assert torch.allclose(s[:,:3],torch.full_like(s[:,:3],.4))


def test_weights_are_updated_by_training():
    torch.manual_seed(8)
    net=MoodTransferNet(width=8)
    optimizer=torch.optim.Adam(net.parameters(),lr=1e-2)
    x=torch.rand(2,3,16,16)
    r=torch.rand(2,3,17,20)*.7
    before=net.affine.weight.detach().clone()
    for _ in range(2):
        out=net(x,r)
        loss,_=training_loss(out,palette_target(x,r),x)
        optimizer.zero_grad();loss.backward();optimizer.step()
    assert not torch.allclose(before,net.affine.weight)
