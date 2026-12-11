# Dreaming up clothes from 2 numbers

A variational autoencoder (VAE) squeezes every Fashion-MNIST picture into just 2 numbers, then turns
2 numbers that never came from a real picture into new clothes. Trained in PyTorch; its
backpropagation is rebuilt by hand in NumPy and checked equal to PyTorch's.

Idea from a Neuron post.

**[Open the live lab](https://dhirajdas18.github.io/vae-from-scratch/)**: drag a point over the
2-number map and the network draws what it stands for, in your browser.

## Features

- [x] Plain autoencoder with 2 numbers: where real clothes land, and what random points decode to
- [x] The VAE: sampling with the reparameterization trick, the KL penalty, the loss by hand
- [ ] Dreaming: a 12×12 grid of new clothes and the map of where real clothes land
- [ ] Walking between clothes, and the β knob
- [ ] More numbers: 2 vs 8 vs 32
- [ ] Ask for a class: the conditional VAE

## Plain autoencoder with 2 numbers

An encoder squeezes each 28×28 picture (784 pixel values) into 2 numbers; a decoder draws the
picture back from them. Both are small dense networks: 784 → 512 → 2 and 2 → 512 → 784, 806,674
weights in all. They learn together by making the drawn picture match the real one, pixel by pixel
(binary cross-entropy, BCE). No class labels are used. The backpropagation is written out by hand
in NumPy (`vae/numpy_ae.py`) and matches PyTorch's autograd to 1e-10.

![Where test pictures land](docs/t1_map.png)

Each class gathers in its own region, but nothing asks the codes to fill any particular shape:
with seed 0 they run from about −8 to +10 across and −7 to +4 up and down (average standard
deviation 3.83 per axis over the 5 networks).

To judge pictures without looking at them one by one, a separate classifier (the *judge*, trained on
real pictures only, 86.2% test accuracy) labels each picture and says how sure it is. Two numbers
per set of pictures: the share it calls with at least 90% confidence, and how its calls spread over
the 10 classes (0 = all one class, 2.30 = perfectly even).

| Pictures (5 networks: mean, min–max) | judge ≥ 90% sure | spread of its calls |
|---|---|---|
| real test pictures | 72.0% | 2.28 |
| the same pictures rebuilt by the autoencoder | 54.2% (51.6–57.1) | 2.21 |
| decoded from random points, N(0, I) | 46.1% (35.6–53.2) | **1.36** (1.15–1.57) |
| decoded from random points, Gaussian fitted to its own codes | 49.5% (45.6–54.3) | 2.15 |

![Real, rebuilt and random](docs/t1_dreams.png)

- **Random points from the standard bell curve land in too few places.** N(0, I) covers only the
  middle of a map about 4 times wider, so the judge's calls pile into a few classes (spread 1.36
  vs 2.28 for real pictures). In the chart above, several of these decodes are faint smudges.
- **Fitted to its own codes, the plain autoencoder does better than "junk".** The judge is nearly as
  sure about these decodes (49.5%) as about pictures the autoencoder rebuilt from real ones (54.2%).
  With only 2 numbers the gaps are smaller than the usual story says; the real problem is that
  the codes have no known shape to sample from. The VAE gives them one.
- **Rebuilt pictures are blurry:** 2 numbers keep the outline and shade, not the print on a
  T-shirt or the strap of a bag (test loss 255.2 nats per picture, 255.1–255.5).

## The VAE

The VAE's encoder gives two things per latent number instead of one: a mean μ and a log-variance
log σ² (one extra 512 → 2 layer, 807,700 weights in all). Training draws a code near μ,
z = μ + ε·σ with ε a standard normal number (the *reparameterization step*: the randomness sits in
ε, so gradients still flow to μ and σ). The loss adds a second term to the rebuild error: the KL
divergence from N(μ, σ²) to the standard bell curve N(0, 1), ½ Σ (μ² + σ² − 1 − log σ²), which
is 0 only when μ = 0 and σ = 1. Together, rebuild + KL is the negative *ELBO*.

The closed-form KL agrees with a Monte Carlo estimate (200,000 draws, within 4 standard errors), and
the backpropagation by hand through the sampling step (`vae/numpy_vae.py`) matches PyTorch's
autograd to 1e-10 when both get the same ε. Pushed to log σ² of about ±30, both still give finite
losses and gradients.

| Test loss, nats per picture (5 networks: mean, min–max) | rebuild | KL | total |
|---|---|---|---|
| plain autoencoder | 255.2 (255.1–255.5) | – | 255.2 |
| VAE | 257.0 (256.1–257.4) | 6.37 (6.27–6.49) | 263.4 (262.5–263.7) |

![Real and rebuilt](docs/t2_rebuild.png)

- **The KL term costs little rebuilding.** The VAE rebuilds test pictures only 1.8 nats worse than
  the plain autoencoder, even though its loss decodes a drawn code z = μ + εσ, not the fixed code
  the autoencoder uses. The rows above decode the VAE from μ.
- **The codes now sit near the bell curve.** The spread of the codes (standard deviation of μ per
  axis, training pictures) is 1.25 (1.22–1.27), against 3.83 (3.58–4.05) for the autoencoder: the
  KL term pulls the map in around (0, 0). Whether random points now decode into good clothes is
  measured in the next topic.
- **Each picture still gets a sharp spot, not a blur.** The average σ is 0.059 (0.057–0.061), far
  below the bell curve's 1: the rebuild term wants precise codes, and with only 2 numbers it wins
  most of that argument with the KL term.

![Loss per epoch](docs/t2_curve.png)

15 epochs (the original post's) is not the end of training: run on, seed 0's validation loss goes
from 263.4 at epoch 15 to its best, 261.4, at epoch 28 (1.96 nats, 0.7%, lower). Every number here
uses 15 epochs, fixed before testing.

The live lab can switch between the two networks.

## Quick start

```bash
uv sync
VAE_DOWNLOAD=1 uv run pytest -q    # first run fetches Fashion-MNIST (pinned by SHA-256)
uv run vae train --kind ae --seed 0  # one autoencoder, validation loss per epoch (about 10 seconds)
uv run vae report 1                # trains 5 autoencoders and the judge if not cached, rebuilds docs/
uv run vae report 2                # trains 5 VAEs (and seed 0 to 30 epochs) if not cached
```

```python
from vae import data, latent, train

s = data.splits()                       # train / val / test, pixels in [0, 1]
model, history = train.get("ae", 0)     # seed 0: cached in runs/, or trained
Z = latent.encode(model, s["test"][0])  # 2 numbers per picture
pictures = latent.decode(model, Z)      # drawn back
```

## Design

| Module | What it does |
|---|---|
| `vae/data.py` | Loads Fashion-MNIST (official files, pinned by SHA-256), fixed 55,000 / 5,000 split |
| `vae/models.py` | The networks in PyTorch: the autoencoder and the VAE (encoder, decoder, loss, KL) |
| `vae/numpy_ae.py`, `vae/numpy_vae.py` | The same forward passes, losses and backpropagation by hand in NumPy, to check autograd |
| `vae/train.py` | Mini-batch Adam on CPU; weights cached per settings and seed in `runs/` |
| `vae/judge.py` | The judge: a classifier trained once on real pictures, frozen |
| `vae/latent.py` | Encode, fit a Gaussian to codes, sample from it, decode |
| `vae/report.py`, `vae/cli.py` | `vae report <topic>` and `vae train`: charts and the numbers behind them in `docs/` |
| `site/decoder.js` | The decoder in JavaScript for the live lab, tested against PyTorch through Node |

Settings are fixed before any test number is read: batch 128, Adam 1e-3, 15 epochs (the original
post's), 5 seeds. MIT licence.
