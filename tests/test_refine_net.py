import torch

from core.rendering.refine_net import IN_CH, RefineNet, make_input


def test_starts_as_identity_and_can_learn_a_correction():
    torch.manual_seed(0)
    net = RefineNet()
    render = torch.rand(2, 3, 64, 64)
    x = make_input(render, torch.rand(2, 3, 3, 64, 64), torch.ones(2, 3, 64, 64))
    assert x.shape[1] == IN_CH
    assert torch.allclose(net(x), render, atol=1e-6)               # zero-initialised output layer: starts as the pass-through
    target = (render * 0.8 + 0.1)                                   # a fixed colour correction the network can learn
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    l0 = float((net(x) - target).abs().mean())
    for _ in range(300):
        opt.zero_grad()
        loss = (net(x) - target).abs().mean()
        loss.backward()
        opt.step()
    assert float(loss) < 0.3 * l0
