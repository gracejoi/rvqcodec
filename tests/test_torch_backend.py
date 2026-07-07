import pytest

torch = pytest.importorskip("torch")

from rvqcodec.backends.torch_rvq import build_torch_rvq  # noqa: E402


def test_forward_shapes() -> None:
    model = build_torch_rvq(n_quantizers=4, codebook_size=32, dim=8)
    x = torch.randn(16, 8)
    quantized, codes, loss = model(x)
    assert quantized.shape == x.shape
    assert codes.shape == (4, 16)
    assert loss.ndim == 0


def test_straight_through_passes_gradient() -> None:
    model = build_torch_rvq(n_quantizers=2, codebook_size=16, dim=4)
    x = torch.randn(8, 4, requires_grad=True)
    quantized, _, _ = model(x)
    quantized.sum().backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


def test_training_reduces_reconstruction_loss() -> None:
    torch.manual_seed(0)
    data = torch.randn(128, 6)
    model = build_torch_rvq(n_quantizers=4, codebook_size=64, dim=6)
    opt = torch.optim.Adam(model.parameters(), lr=0.1)

    def recon_error() -> float:
        with torch.no_grad():
            quantized, _, _ = model(data)
            return float((quantized - data).pow(2).mean())

    start = recon_error()
    for _ in range(50):
        opt.zero_grad()
        quantized, _, commit = model(data)
        loss = (quantized - data).pow(2).mean() + 0.25 * commit
        loss.backward()
        opt.step()
    assert recon_error() < start
