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
- [x] Dreaming: a 12×12 grid of new clothes and the map of where real clothes land
- [x] Walking between clothes, and the β knob
- [x] More numbers: 2 vs 8 vs 32
- [x] Ask for a class: the conditional VAE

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

## Dreaming: the grid and the map

The 144 points below are fixed by a rule, not picked: 12 values per axis at the bell curve's
5th to 95th percentiles, the same for both networks. Every picture is decoded from 2 numbers no
real picture was given.

![The same 144 points, decoded by each network](docs/t3_grids.png)

The VAE fills the grid with shoes on the left, bags at the top and shirts, coats and trousers on
the right, with a faint seam around z₁ ≈ −0.3 where the shoes meet the garments. The plain
autoencoder's codes spread about 3 times wider (topic 2), so the same 144 points cover only the middle of its map; in seed 0 that is
high heels, faint smudges and a few blurry tops.

![Where test pictures land, VAE](docs/t3_map.png)

| Pictures (5 networks: mean, min–max) | judge ≥ 90% sure | spread of its calls |
|---|---|---|
| real test pictures | 72.0% | 2.28 |
| autoencoder, decoded from N(0, I) points | 46.1% (35.6–53.2) | 1.36 (1.15–1.57) |
| autoencoder, Gaussian fitted to its codes | 49.5% (45.6–54.3) | 2.15 (2.09–2.16) |
| autoencoder, the 144-point grid | 45.8% (34.7–51.4) | 1.35 (1.17–1.56) |
| VAE, test pictures rebuilt (from μ) | 51.4% (47.3–55.5) | 2.20 (2.17–2.24) |
| **VAE, decoded from N(0, I) points** | **49.4%** (46.7–52.0) | **2.14** (2.11–2.19) |
| VAE, the 144-point grid | 47.1% (45.1–50.7) | 2.13 (2.10–2.17) |

N(0, I) points are the same 1,000 draws for both networks. Autoencoder rows 1–2 come from topic 1's
report (`t1.json`), the rest from this topic's (`t3.json`).

- **The VAE makes the bell curve the right place to sample.** Its N(0, I) dreams spread over the
  classes almost like real pictures (2.14 vs 2.28); the autoencoder's pile into a few (1.36).
- **It does not make sharper clothes.** The judge is about as sure of the VAE's dreams (49.4%) as of
  the autoencoder's decodes from a Gaussian fitted to its own codes (49.5%). With 2 numbers, the
  VAE's gain is a known shape to sample from, not better pictures.

**Not copies.** For each decode, the pixel distance to its nearest of the 55,000 training pictures,
against the same distance for real test pictures (which the networks never saw):

| Pictures (5 networks) | median distance | nearer than 95% of real test pictures | closest |
|---|---|---|---|
| real test pictures | 3.49 | – | 0.08 |
| VAE, test pictures rebuilt (from μ) | 2.75 (2.73–2.76) | 7.4% (7.0–7.9) | 1.42 (1.40–1.47) |
| VAE, the 144-point grid | 2.60 (2.53–2.73) | 13.5% (9.7–20.1) | 1.46 (1.42–1.52) |
| VAE, decoded from N(0, I) points | 2.65 (2.56–2.77) | 14.0% (11.3–16.2) | 1.45 (1.39–1.52) |

![Dreams and their nearest training pictures](docs/t3_copies.png)

- **No dream is a copy.** None comes closer than 1.39 to any training picture, while some real test
  pictures sit 0.08 from one (near-duplicates inside Fashion-MNIST).
- **Being blurry makes them look near.** Dreams sit nearer to training pictures than real pictures
  do (median 2.65 vs 3.49), but so do the rebuilds of test pictures the network never trained on
  (2.75): a smooth average shape is near many pictures without copying any.

The live lab shows the same grid for either network and has a random dream button.

## Walking between clothes, and the β knob

**Walks.** Take two real test pictures, find their codes, and decode evenly spaced points on the
straight line between them. The end pictures are fixed by a rule (the first test picture of each
class), all 45 class pairs are measured, and 4 fixed pairs are drawn. A pixel cross-fade of the two
real pictures is the control: what "in between" means without a network.

![Walks between real test pictures](docs/t4_walks.png)

| Walks (45 pairs, 48 stops each; 5 networks: mean, min–max) | in-between pictures judged ≥ 90% sure | biggest single step, share of the whole change |
|---|---|---|
| pixel cross-fade | 53.1% | – (even by construction) |
| autoencoder | 53.1% (48.1–56.4) | 0.042 (0.036–0.046) |
| VAE | 48.7% (46.7–50.0) | 0.037 (0.034–0.040) |

A walk whose picture changed evenly would score 1/47 = 0.021; one that changed all at once, 1.

- **The network walks through clothes; the cross-fade walks through ghosts.** The cross-fade shows
  two pictures stacked; the networks show one garment turning into another (a T-shirt fades into a
  pale shirt, then a boot). This is the reason to walk in code space.
- **The judge cannot see that difference.** It is as sure of the ghosts (53.1%) as of the
  autoencoder's walks (53.1%). It was trained on real pictures only, and why it trusts blends was
  not measured; either way "judged sure" is not a realism score here, and the chart is the evidence.
- **The VAE's walks change a little more evenly** (biggest step 0.037 vs 0.042, smaller in 4 of 5
  seeds), and the judge is less sure of their in-between pictures in 5 of 5 seeds. In seed 0's T-shirt → ankle boot walk, the autoencoder jumps from a pale shirt to a boot in
  one step; the VAE passes through high heels.

**The β knob.** The VAE's training loss is rebuild + β × KL. β = 1 is the plain VAE; larger β pushes
the codes harder toward N(0, I), smaller β lets them spread to rebuild better. Five networks per β,
the same settings otherwise. Test numbers are always scored at β = 1 (rebuild + KL), so every row is
on the same scale.

![What the β knob trades](docs/t4_beta.png)

| β (5 networks: mean, min–max) | test loss (rebuild + KL) | rebuild | KL | N(0, I) dreams judged ≥ 90% sure | spread of the judge's calls |
|---|---|---|---|---|---|
| 0.5 | 263.8 (263.0–264.2) | 256.2 | 7.66 | 48.4% (46.2–53.0) | 2.07 (2.03–2.12) |
| **1** | **263.4** (262.5–263.7) | 257.0 | 6.37 | **49.4%** (46.7–52.0) | 2.14 (2.11–2.19) |
| 2 | 264.2 (263.6–264.5) | 258.8 | 5.41 | 48.4% (44.8–51.3) | 2.19 (2.18–2.21) |
| 4 | 266.6 (266.1–267.4) | 262.2 | 4.42 | 42.7% (41.8–44.3) | 2.23 (2.22–2.24) |

Real test pictures: 72.0% sure, spread 2.28 (from topic 1's `t1.json`). Dreams are the same 1,000 N(0, I) points for every β.

![The same 144 points for each β](docs/t4_grids.png)

- **β trades rebuild for KL, steadily.** From β 0.5 to 4, rebuild loss rises 256.2 → 262.2 and KL
  falls 7.66 → 4.42 nats. The sum is lowest at β = 1, as it should be: β = 1 is the setting that
  trains on exactly that sum.
- **Larger β covers the classes more evenly, but the judge is less sure of what it draws.** The spread of the judge's
  calls on dreams climbs toward real pictures' 2.28 (2.07 → 2.23), while its ≥ 90%-sure share drops
  from about 49% to 42.7% at β = 4.
- **β barely changes how evenly walks change** (biggest step 0.037 → 0.035, ranges overlapping).
- **Neither number switches off.** Each axis keeps at least 2.1 nats of KL in every β = 4 network, so both still
  carry information (a much larger β can make a VAE ignore a number; not seen here).

The live lab walks between any two classes and switches the VAE between the four β values.

## More numbers: 2 vs 8 vs 32

The same VAE with 8 and 32 latent numbers instead of 2 (β 1, every other setting the same, 5
networks each). The loss alone cannot rank them fairly: it is only a lower bound on how well a
network explains a picture, and the bound is looser for some networks than others. So each test
picture is also scored by an **importance-sampled log-likelihood**: draw 100 codes from the
encoder's guess for that picture and average how well each explains it, weighted by how likely the
code is under the bell curve against how likely the encoder was to pick it. This is the standard
estimate for VAEs (Burda et al., 2016); with more draws it gets closer to the true value on average.

![2, 8 or 32 latent numbers](docs/t5_sizes.png)

| Latent numbers (5 networks: mean, min–max) | −log p(x), 100 draws | loss (rebuild + KL) | rebuild | KL | axes in use | dreams judged ≥ 90% sure | spread of its calls |
|---|---|---|---|---|---|---|---|
| 2 | 261.9 (261.2–262.2) | 263.4 | 257.0 | 6.37 | 2 of 2 | **49.4%** (46.7–52.0) | 2.14 |
| 8 | 240.9 (240.8–241.0) | 242.9 | 228.6 | 14.32 | 8 of 8 | 41.8% (40.3–43.5) | 2.15 |
| 32 | **240.2** (240.2–240.3) | 242.8 | 226.8 | 15.93 | 17.2 (14–22) of 32 | 41.6% (39.9–42.6) | 2.14 |

Nats per picture, lower is better. An axis is "in use" when its code moves across test pictures
(variance of μ above 0.01). Pixels are grey values scored with the same per-pixel cross-entropy the
loss uses, so these compare networks fairly but are not true probabilities of grey pictures.

![Rebuilt and dreamed with 2, 8 and 32 numbers](docs/t5_pictures.png)

- **2 → 8 numbers is a big step; 8 → 32 is almost nothing.** −log p(x) falls 21.0 nats from 2 to
  8, then 0.6 more at 32. The rebuilds show it: 8 numbers bring back stripes and prints that 2
  lose.
- **Given 32 numbers, the VAE uses about half.** Only 14–22 of the 32 axes carry anything; the rest
  give the same code for every picture. A used axis costs KL, so it has to pay for itself. 2 and 8 use all of
  theirs.
- **More numbers rebuild better but dream worse by the judge's count.** Dreams from 8 or 32 numbers
  have sharper detail, but the judge calls 41.6–41.8% of them clear clothes against 49.4% with 2,
  and in the picture several are mixtures (a bag-like shoe, a striped blob). Why was not measured.
  One likely reason: real codes may not fill the whole 8- or 32-dimensional bell curve, so random
  points land between them.
- **The loss is a close bound here.** The importance-sampled score is 1.5, 2.0 and 2.5 nats better
  than the loss for 2, 8 and 32 numbers: the ranking does not change.

With more than 2 numbers the map can no longer be drawn directly. Flattened to 2 directions by PCA,
the 32-number map (seed 0) still groups the classes, but those 2 directions keep only 23% of the
codes' variance, so classes that overlap here may be apart in the other directions.

![32 numbers flattened by PCA](docs/t5_map32.png)

## Ask for a class: the conditional VAE

A plain VAE dreams a random kind of clothing. The conditional VAE is also told the class: the
encoder sees the picture and its label, and the decoder gets the 2 numbers plus the label (one-hot:
10 slots, a 1 in the class's slot). Then you can ask it for a bag. Same size and settings otherwise
(2 numbers, β 1, 5 networks).

![Asking for each class with the same codes](docs/t6_classes.png)

Every row decodes the same 12 random codes. Down a column the class changes but the style stays:
in the figure, light codes stay light and dark codes stay dark in every class. Once the label carries the class,
the 2 numbers are free to hold shade and shape.

To check "asked for a bag, got a bag", the same 1,000 N(0, I) codes are decoded once per class and
the judge names each picture. Two yardsticks: the judge's accuracy on real test pictures of that
class (it mixes up shirts and pullovers on real pictures too), and how often a class shows
up when you do not ask (the plain VAE's dreams).

![Asked for a class, got that class?](docs/t6_hits.png)

| Class (5 networks) | judge correct on real pictures | asked: judge names that class | … and ≥ 90% sure | plain VAE dreams named that class |
|---|---|---|---|---|
| T-shirt | 90.2% | 82.5% (77.3–86.1) | 31.3% | 10.9% |
| Trouser | 98.3% | 96.8% (95.0–98.0) | 88.6% | 5.7% |
| Pullover | 61.7% | 73.3% (70.0–78.4) | 6.6% | 5.1% |
| Dress | 89.6% | 91.8% (90.7–92.9) | 52.9% | 12.1% |
| Coat | 92.3% | 88.4% (83.2–92.1) | 38.5% | 7.7% |
| Sandal | 96.8% | 99.6% (99.3–100.0) | 96.5% | 23.9% |
| Shirt | 48.1% | 65.9% (62.2–69.6) | 12.0% | 5.1% |
| Sneaker | 97.8% | 92.3% (90.6–92.9) | 67.3% | 5.8% |
| Bag | 98.4% | 99.9% (99.8–100.0) | 95.1% | 16.7% |
| Ankle boot | 88.3% | 85.7% (84.1–87.5) | 70.5% | 7.1% |
| **all classes** | 86.2% | **87.6%** (86.8–88.9) | 55.9% | 10% |

- **Asking works.** The judge names the asked-for class in 87.6% of the pictures, against 5–24% for
  a class when you do not ask. Trousers, dresses, sandals, sneakers and bags come out right over 90% of
  the time.
- **The hard classes are the judge's hard classes.** Shirts (65.9%) and pullovers (73.3%) score
  lowest, but the judge gets real shirts right only 48.1% of the time and real pullovers 61.7%.
  Asked-for shirts and pullovers are named correctly *more* often than real ones. A likely reason
  (not measured): the network draws a typical shirt, without the details that make real ones
  ambiguous.
- **Fewer are clear.** Only 55.9% are named correctly and ≥ 90% sure (6.6% for pullovers). The
  judge often names the right class without being sure; on all 10,000 asked-for pictures it is
  ≥ 90% sure of 57.0%, against 49.4% for the plain VAE's dreams.
- **Being told the class also explains pictures better.** Test loss 253.4 (253.2–253.7) against the
  plain VAE's 263.4. The label is extra information (at most log 10 = 2.3 nats per picture when all
  10 classes are equally common, as in this test set), so adding 2.3 gives an upper limit for the
  conditional VAE without the label: at most 255.7, still below the plain VAE's loss and its
  importance-sampled 261.9. (Its own importance-sampled score was not computed.)

The live lab has a conditional VAE option with a class picker: the map, the grid, the walk and
random dreams are then all drawn in the chosen class.

## What each network gave (wrap-up)

All rows: 5 networks, test pictures, judge on 1,000 random N(0, I) codes (the autoencoder also from
a Gaussian fitted to its own codes). Loss = rebuild + KL in nats per picture, lower is better.

| Network | test loss | −log p(x), 100 draws | dreams judged ≥ 90% sure | spread of the judge's calls |
|---|---|---|---|---|
| real test pictures | – | – | 72.0% | 2.28 |
| plain autoencoder, 2 numbers | rebuild only: 255.2 | – | 46.1% (N(0, I)), 49.5% (fitted) | 1.36, 2.15 |
| VAE, 2 numbers | 263.4 | 261.9 | 49.4% | 2.14 |
| VAE, 8 numbers | 242.9 | 240.9 | 41.8% | 2.15 |
| VAE, 32 numbers | 242.8 | 240.2 | 41.6% | 2.14 |
| conditional VAE, 2 numbers, asked for each class | 253.4 (given the class) | – | 57.0% | 2.29 |

The autoencoder has no KL term, so its rebuild loss is not a bound on −log p(x) and does not compare
with the VAE rows. Sources: `t1.json` (real, autoencoder), `t5.json` (VAEs), `t6.json` (conditional VAE).

- **For drawing clean clothes from random codes,** ask: the conditional VAE is the only network the
  judge is sure of more often than 50%.
- **For explaining pictures** (rebuild, compress, score how usual a picture is), more numbers: 8 is
  enough here.
- **With 2 numbers and no labels,** the VAE's gain over an autoencoder is a known shape to sample
  from, not sharper pictures.

Where this leads: convolutional VAEs draw much sharper clothes than these dense layers, and
diffusion models now lead on image quality; both keep the same idea of decoding new points.
None of them is built here.

## Quick start

```bash
uv sync
VAE_DOWNLOAD=1 uv run pytest -q    # first run fetches Fashion-MNIST (pinned by SHA-256)
uv run vae train --kind ae --seed 0  # one autoencoder, validation loss per epoch (about 10 seconds)
uv run vae report 1                # trains 5 autoencoders and the judge if not cached, rebuilds docs/
uv run vae report 2                # trains 5 VAEs (and seed 0 to 30 epochs) if not cached
uv run vae report 3                # the grid, the VAE map, dreams judged and checked against copies
uv run vae report 4                # walks, and 15 more VAEs (β 0.5, 2, 4; 5 seeds each) if not cached
uv run vae report 5                # 10 more VAEs (8 and 32 numbers) if not cached; log-likelihoods
uv run vae report 6                # 5 conditional VAEs if not cached; asked-for classes judged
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
| `vae/models.py` | The networks in PyTorch: the autoencoder, the VAE (with β) and the conditional VAE (encoder, decoder, loss, KL) |
| `vae/numpy_ae.py`, `vae/numpy_vae.py` | The same forward passes, losses and backpropagation by hand in NumPy, to check autograd |
| `vae/train.py` | Mini-batch Adam on CPU; weights cached per settings and seed in `runs/` |
| `vae/judge.py` | The judge: a classifier trained once on real pictures, frozen |
| `vae/latent.py` | Encode, fit a Gaussian to codes, sample from it, decode; the fixed grid; nearest training picture; straight-line walks; importance-sampled log-likelihood; PCA to 2-D |
| `vae/report.py`, `vae/cli.py` | `vae report <topic>` and `vae train`: charts and the numbers behind them in `docs/` |
| `site/decoder.js` | The decoder in JavaScript for the live lab, tested against PyTorch through Node |

Settings are fixed before any test number is read: batch 128, Adam 1e-3, 15 epochs (the original
post's), 5 seeds. MIT licence.
