"""Structure-preserving losses for ARPES 2D-cut denoising."""

from __future__ import annotations

import math

import torch
from torch import nn

try:
    from pytorch_msssim import ms_ssim
except ImportError as error:
    raise RuntimeError("CompositeDenoisingLoss requires the pytorch-msssim dependency.") from error


class CompositeDenoisingLoss(nn.Module):
    """Combine pixel, structural, and directional-gradient denoising losses."""

    epsilon = 1.0e-6

    def __init__(
        self,
        charbonnier: float = 0.80,
        ms_ssim: float = 0.15,
        gradient: float = 0.05,
        linear: float = 0.0,
    ) -> None:
        super().__init__()
        weights = (charbonnier, ms_ssim, gradient)
        if any(weight < 0 for weight in weights) or not math.isclose(
            sum(weights), 1.0, rel_tol=0.0, abs_tol=1.0e-8
        ):
            raise ValueError(
                "composite loss weights must be nonnegative and sum to one within 1e-8"
            )
        if linear < 0 or not math.isfinite(linear):
            raise ValueError("loss linear weight must be nonnegative and finite")
        self.charbonnier_weight = charbonnier
        self.ms_ssim_weight = ms_ssim
        self.gradient_weight = gradient
        self.linear_weight = linear

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        transform_stats: list[dict[str, object]] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Return the weighted loss and detached, unweighted component metrics."""
        charbonnier = self._charbonnier(prediction, target)
        structure = 1 - ms_ssim(
            prediction.clamp(0.0, 1.0),
            target.clamp(0.0, 1.0),
            data_range=1.0,
            size_average=True,
        )
        gradient = self._gradient(prediction, target)
        linear = (
            self._linear_intensity(prediction, target, transform_stats)
            if self.linear_weight > 0
            else prediction.new_zeros(())
        )
        total = (
            self.charbonnier_weight * charbonnier
            + self.ms_ssim_weight * structure
            + self.gradient_weight * gradient
            + self.linear_weight * linear
        )
        components = {
            "charbonnier": charbonnier.detach(),
            "ms_ssim": structure.detach(),
            "gradient": gradient.detach(),
        }
        if self.linear_weight > 0:
            components["linear"] = linear.detach()
        return total, components

    @staticmethod
    def _linear_intensity(
        prediction: torch.Tensor,
        target: torch.Tensor,
        transform_stats: list[dict[str, object]] | None,
    ) -> torch.Tensor:
        """Relative L1 error after inverting the per-sample intensity transform."""
        if transform_stats is None:
            return prediction.new_zeros(())
        # Default DataLoader collate turns the per-sample dicts into a dict of
        # batched tensors; handle that first, then the plain list form.
        if isinstance(transform_stats, dict):
            stats = transform_stats.get("transform_stats")
            if not isinstance(stats, dict) or "lower" not in stats or "scale" not in stats:
                return prediction.new_zeros(())
            lower = torch.as_tensor(
                stats["lower"], device=prediction.device, dtype=prediction.dtype
            ).reshape(-1, 1, 1)
            scale = torch.as_tensor(
                stats["scale"], device=prediction.device, dtype=prediction.dtype
            ).reshape(-1, 1, 1)
            pred = torch.expm1(prediction[:, 0] * scale + lower).clamp_min(0.0)
            targ = torch.expm1(target[:, 0] * scale + lower).clamp_min(0.0)
            denominator = targ.flatten(1).sum(dim=1).clamp_min(1.0e-6)
            return ((pred - targ).abs().flatten(1).sum(dim=1) / denominator).mean()
        values: list[torch.Tensor] = []
        for index, metadata in enumerate(transform_stats):
            stats = metadata.get("transform_stats") if isinstance(metadata, dict) else None
            if not isinstance(stats, dict) or "lower" not in stats or "scale" not in stats:
                continue
            lower = float(stats["lower"])
            scale = float(stats["scale"])
            pred = torch.expm1(prediction[index, 0] * scale + lower).clamp_min(0.0)
            targ = torch.expm1(target[index, 0] * scale + lower).clamp_min(0.0)
            denominator = targ.sum().clamp_min(1.0e-6)
            values.append((pred - targ).abs().sum() / denominator)
        if not values:
            return prediction.new_zeros(())
        return torch.stack(values).mean()

    @classmethod
    def _charbonnier(cls, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return torch.sqrt((prediction - target).square() + cls.epsilon).mean()

    @classmethod
    def _gradient(cls, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        alpha_prediction = prediction[..., :, 1:] - prediction[..., :, :-1]
        alpha_target = target[..., :, 1:] - target[..., :, :-1]
        ev_prediction = prediction[..., 1:, :] - prediction[..., :-1, :]
        ev_target = target[..., 1:, :] - target[..., :-1, :]
        return (
            cls._charbonnier(alpha_prediction, alpha_target)
            + cls._charbonnier(ev_prediction, ev_target)
        ) / 2
