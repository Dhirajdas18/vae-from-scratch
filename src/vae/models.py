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


def kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(N(mu, e^logvar) || N(0, 1)) per picture, summed over the latent numbers."""
    return 0.5 * (mu**2 + logvar.exp() - 1 - logvar).sum(1)


class VAE(nn.Module):
    """The post's VAE: the encoder gives a mean mu and a log-variance per latent number; a code is
    drawn as z = mu + eps * e^(logvar / 2) (the reparameterization step), then decoded. beta
    weights the KL term in the training loss (1 = the plain VAE)."""

    def __init__(self, latent: int = 2, beta: float = 1.0):
        super().__init__()
        self.beta = beta
        self.encoder = nn.Sequential(nn.Linear(784, 512), nn.ReLU())
        self.mu = nn.Linear(512, latent)
        self.logvar = nn.Linear(512, latent)
        self.decoder = nn.Sequential(nn.Linear(latent, 512), nn.ReLU(), nn.Linear(512, 784))

    def stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.mu(h), self.logvar(h)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.stats(x)[0]

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(z)

    def parts(self, x: torch.Tensor, eps: torch.Tensor | None = None):
        """(reconstruction, KL), each summed per picture and averaged over the batch. eps ~ N(0, I)
        is drawn from torch's global generator unless given."""
        mu, logvar = self.stats(x)
        if eps is None:
            eps = torch.randn_like(mu)
        z = mu + eps * (0.5 * logvar).exp()
        rec = F.binary_cross_entropy_with_logits(self.decode(z), x, reduction="sum") / len(x)
        return rec, kl(mu, logvar).mean()

    def loss(self, x: torch.Tensor, eps: torch.Tensor | None = None) -> torch.Tensor:
        """Training loss per picture: reconstruction + beta * KL (beta 1: the negative ELBO)."""
        rec, k = self.parts(x, eps)
        return rec + self.beta * k


class CVAE(VAE):
    """Conditional VAE: the encoder and the decoder are also told the class (one-hot), so the code
    only has to hold what the class does not (style, shape, shade), and the decoder can be asked
    for a class."""

    def __init__(self, latent: int = 2, beta: float = 1.0, classes: int = 10):
        super().__init__(latent, beta)
        self.classes = classes
        self.encoder = nn.Sequential(nn.Linear(784 + classes, 512), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(latent + classes, 512), nn.ReLU(),
                                     nn.Linear(512, 784))

    def _with(self, a: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return torch.cat([a, F.one_hot(y, self.classes).to(a.dtype)], 1)

    def stats(self, x, y):
        h = self.encoder(self._with(x, y))
        return self.mu(h), self.logvar(h)

    def encode(self, x, y):
        return self.stats(x, y)[0]

    def decode(self, z, y):
        return self.decoder(self._with(z, y))

    def parts(self, x, y, eps=None):
        mu, logvar = self.stats(x, y)
        if eps is None:
            eps = torch.randn_like(mu)
        z = mu + eps * (0.5 * logvar).exp()
        rec = F.binary_cross_entropy_with_logits(self.decode(z, y), x, reduction="sum") / len(x)
        return rec, kl(mu, logvar).mean()

    def loss(self, x, y, eps=None):
        rec, k = self.parts(x, y, eps)
        return rec + self.beta * k
