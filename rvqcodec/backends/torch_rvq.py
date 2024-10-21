"""A differentiable residual vector quantizer implemented in PyTorch.

This backend is for *training* codebooks with gradient descent (e.g. jointly
with a neural encoder), which the NumPy k-means core cannot do. Encoding is a
hard nearest-neighbour lookup; the straight-through estimator copies the
gradient past that non-differentiable step so the encoder can still learn.

``torch`` is imported lazily, so ``import rvqcodec`` never requires it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # pragma: no cover
    from torch import Tensor


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise ImportError(
            "the torch backend requires PyTorch; install it with `pip install rvqcodec[torch]`"
        ) from exc
    return torch


def build_torch_rvq(n_quantizers: int, codebook_size: int, dim: int) -> Any:
    """Construct a :class:`TorchResidualVQ` (kept as a factory so torch stays lazy)."""
    torch = _require_torch()
    nn = torch.nn

    class VectorQuantizerModule(nn.Module):
        """A single learnable codebook with straight-through gradients."""

        def __init__(self, size: int, d: int) -> None:
            super().__init__()
            self.codebook = nn.Parameter(torch.randn(size, d) * (d**-0.5))

        def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            # x: (batch, dim). Distances: ||x||^2 - 2 x.c^T + ||c||^2.
            cb = self.codebook
            dist = x.pow(2).sum(1, keepdim=True) - 2 * x @ cb.t() + cb.pow(2).sum(1)
            indices = dist.argmin(dim=1)
            quantized = cb[indices]
            # VQ-VAE losses: the codebook term pulls entries toward their inputs,
            # the commitment term pulls the (upstream) inputs toward the codebook.
            codebook_loss = (quantized - x.detach()).pow(2).mean()
            commit_loss = (quantized.detach() - x).pow(2).mean()
            loss = codebook_loss + 0.25 * commit_loss
            # straight-through: forward uses quantized, backward flows to x
            passthrough = x + (quantized - x).detach()
            return passthrough, indices, loss

    class TorchResidualVQ(nn.Module):
        """Stack of learnable codebooks over successive residuals."""

        def __init__(self, n_q: int, size: int, d: int) -> None:
            super().__init__()
            self.stages = nn.ModuleList(VectorQuantizerModule(size, d) for _ in range(n_q))

        def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            residual = x
            quantized = torch.zeros_like(x)
            codes = []
            loss = x.new_zeros(())
            for stage in self.stages:
                passthrough, indices, stage_loss = stage(residual)
                quantized = quantized + passthrough
                residual = residual - passthrough.detach()
                codes.append(indices)
                loss = loss + stage_loss
            return quantized, torch.stack(codes, dim=0), loss / len(self.stages)

    return TorchResidualVQ(n_quantizers, codebook_size, dim)
