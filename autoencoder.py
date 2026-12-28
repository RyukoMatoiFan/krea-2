import os

import torch
from einops import rearrange
from torch import Tensor, nn


class QwenAutoencoder(nn.Module):
    """qwen-ae-f8-16c: the Qwen-Image VAE (f8, 16 latent channels)."""

    def __init__(self, vae_id="Qwen/Qwen-Image", *, local_files_only=False):
        super().__init__()
        from diffusers import AutoencoderKLQwenImage

        standalone = os.path.isfile(os.path.join(vae_id, "config.json"))
        self.ae = AutoencoderKLQwenImage.from_pretrained(
            vae_id, subfolder=None if standalone else "vae", local_files_only=local_files_only)
        self.compression = 8
        self.channels = 16
        self.register_buffer("latents_mean", torch.tensor(self.ae.latents_mean).view(1, -1, 1, 1, 1))
        self.register_buffer("latents_std", torch.tensor(self.ae.latents_std).view(1, -1, 1, 1, 1))

    def decode(self, x: Tensor) -> Tensor:
        x = rearrange(x, "b c h w -> b c 1 h w")
        x = (x * self.latents_std) + self.latents_mean
        return rearrange(self.ae.decode(x).sample, "b c 1 h w -> b c h w")
