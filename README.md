# undisguise

[![CI](https://github.com/SuperInstance/undisguise/actions/workflows/ci.yml/badge.svg)](https://github.com/SuperInstance/undisguise/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/SuperInstance/undisguise/blob/main/LICENSE)

**Are these two neural networks the same one in disguise?**

In a network with ReLU, a neuron can speak louder if all who listen turn it down. Neurons can trade places. One can be split in two, and one that nobody hears can be added. Every weight in the file is then another number, and not one output changes.

So a file of weights is a costume. This library takes it off.

```rust
use undisguise::{same, Answer, Layer, Network};

let net = Network::new(vec![
    Layer::new(2, vec![1.0, -2.0, 0.5, 3.0], vec![0.1, -0.2]),
    Layer::new(2, vec![1.5, -1.0], vec![0.3]),
]).unwrap();

// The neurons trade places, and one is 8 times louder.
let costume = Network::new(vec![
    Layer::new(2, vec![4.0, 24.0, 1.0, -2.0], vec![-1.6, 0.1]),
    Layer::new(2, vec![-0.125, 1.5], vec![0.3]),
]).unwrap();

assert_eq!(same(&net, &costume, 1e-9), Answer::Same);
```

```toml
[dependencies]
undisguise = "0.1"
```

## What it gives you

| | |
|---|---|
| `same(a, b, tolerance)` | **Same**, or **Different** with an input that proves it, or **Unknown**. It never guesses |
| `undisguise()` | The one form behind all costumes, without neurons that do nothing |
| `fingerprint(step)` | A SHA-256 name for a network, for a registry of models |
| `balanced()` | The costume with the smallest weights. Do this before storing weights in few bits |

No dependencies. Only addition, multiplication, division and square roots, so the names are the same on every machine with ordinary 64-bit numbers.

## What it is good for

- **A registry:** find out that an upload is a model you already have.
- **A pipeline:** check that an export or a conversion changed only the costume.
- **Storing in 4 bits:** a costume with a few loud neurons ruins it. In [our paper](https://github.com/SuperInstance/plato-papers/blob/main/series/3-the-shape-of-a-network.md) a digit reader fell from 98 to 11 percent, and balancing brought it back to 98.

## Read this before you trust it

- **ReLU only,** in fully connected layers. For tanh, GELU or SiLU a rescaled network is *another function*. The library sees weights, not activations, and cannot warn you.
- **Use `same`, not two hashes, when it matters.** A hash cuts numbers off at an edge, and with thousands of numbers one may lie right at it. `Fingerprint::closest` says how near the nearest is. `same` pairs up the neurons and allows for the noise.
- **Weights that went through 32 bits** need a tolerance of about `1e-5`. A change smaller than the tolerance goes unseen.
- **Unknown is an answer.** Two networks can compute the same thing in ways that no costume explains. Then no input tells them apart, and the weights do not match either.
- **Not a proof of theft, and not a seal.** Someone who wants to hide a copy can retrain it a little.

## How it is checked

Five shapes of network with random weights, 200 costumes each: made up to 90 times louder or quieter, shuffled, with neurons added that are unheard, constant, silent or split. All 1,000 were recognised. With one weight changed by about one percent, none passed for the same. 200 networks that went through 32-bit numbers were all recognised.

The weights in the tests are random, not trained.

A name for a network of 26,000 weights takes about ten milliseconds: `cargo run --release --example costume`.

## Is this new?

The theory is not. That scale can be moved between layers is used in *equi-normalization* (Stock and others, 2019) and *cross-layer equalization* (Nagel and others, 2021), and canonical forms have been studied. The paper above has the references. We know of no other small tool that answers the plain question.

## References

- Stock, P., Joulin, A., Gribonval, R., Graham, B. & Jégou, H. (2019). And
  the bit goes down: revisiting the quantization of neural networks. *ICLR*.
  (Equi-normalization: moving scale between layers.)
- Nagel, M. et al. (2021). Data-free quantization through weight
  equalization and bias correction. *IEEE Trans. Pattern Analysis and
  Machine Intelligence* 43(9). (Cross-layer equalization.)
- Design record and full references:
  [plato-papers series/3](https://github.com/SuperInstance/plato-papers/blob/main/series/3-the-shape-of-a-network.md).

## License

MIT

## Related

- [entropy-codec](https://github.com/SuperInstance/entropy-codec) — canonical forms and measured redundancy for byte streams
