"""The networks, in PyTorch.

AE: the plain autoencoder. Encoder 784 -> 512 -> ReLU -> latent; decoder latent -> 512 -> ReLU ->
784. The decoder returns logits (sigmoid of them is the picture); the loss is binary cross-entropy
summed over the 784 pixels, averaged over the pictures in the batch.
"""

import torch
import torch.nn.functional as F
from torch import nn


class AE(nn.Module):
    def __init__(self, latent: int = 2):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, latent))
        self.decoder = nn.Sequential(nn.Linear(latent, 512), nn.ReLU(), nn.Linear(512, 784))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        # with logits: same value as sigmoid + BCE, without overflow when the decoder is very sure
        rec = F.binary_cross_entropy_with_logits(self.decode(self.encode(x)), x, reduction="sum")
        return rec / len(x)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
