import pytest
import torch

from event_finance_frame.models.neural.ant import AntTransformer, PearsonCorrLoss


@pytest.mark.parametrize("grouped", [False, True])
def test_ant_regression(grouped):
    torch.manual_seed(42)
    model = AntTransformer(
        6,
        num_layers=2,
        d_model=16,
        num_heads=4,
        d_ff=32,
        use_grouped_freq_attention=grouped,
        dropout=0,
    )
    x = torch.randn(8, 5, 6)
    pred, _, gates = model(x)
    assert pred.shape == (8, 1) and len(gates) == 2
    loss = PearsonCorrLoss()(pred, torch.randn(8))
    loss.backward()
    grad = model.input_proj.weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    _, _, opened = model(x, enable_pruning=False)
    assert all(torch.all(gate == 1) for gate in opened)


def test_cross_layer_ignores_padding():
    torch.manual_seed(42)
    model = AntTransformer(3, num_layers=3, d_model=16, num_heads=4, d_ff=32).eval()
    x = torch.randn(8, 6, 3)
    mask = torch.ones(8, 6)
    mask[:, -2:] = 0
    with torch.inference_mode():
        expected = model(x, mask)[0]
        x[:, -2:] = 10 * torch.randn_like(x[:, -2:])
        torch.testing.assert_close(model(x, mask)[0], expected)
