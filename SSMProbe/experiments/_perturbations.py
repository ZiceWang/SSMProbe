"""Matched post-processor perturbations for the two CUB audits."""

import torch
from PIL import Image


def to_rgb(image) -> Image.Image:
    return image.convert("RGB") if isinstance(image, Image.Image) else Image.fromarray(image).convert("RGB")


def add_noise(pixels: torch.Tensor, std: float, generator: torch.Generator) -> torch.Tensor:
    """Use a dedicated stream so backbone randomness cannot affect the noise."""
    noise = torch.randn(pixels.shape, device=pixels.device, dtype=pixels.dtype, generator=generator)
    return pixels + std * noise
