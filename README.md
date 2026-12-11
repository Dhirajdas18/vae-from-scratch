# Dreaming up clothes from 2 numbers

A variational autoencoder (VAE) squeezes every Fashion-MNIST picture into just 2 numbers, then turns
2 numbers that never came from a real picture into new clothes. Trained in PyTorch; its
backpropagation is rebuilt by hand in NumPy and checked equal to PyTorch's.

Idea from a Neuron post.

## Features

- [ ] Plain autoencoder with 2 numbers: the map has gaps, random points decode to junk
- [ ] The VAE: sampling with the reparameterization trick, the KL penalty, the loss by hand
- [ ] Dreaming: a 12×12 grid of new clothes and the map of where real clothes land
- [ ] Walking between clothes, and the β knob
- [ ] More numbers: 2 vs 8 vs 32
- [ ] Ask for a class: the conditional VAE
