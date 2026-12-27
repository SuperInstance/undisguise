//! Are these two neural networks the same one in disguise?
//!
//! In a network with ReLU, every hidden neuron can be made louder on the way in
//! and quieter on the way out, and neurons can change places, and no output
//! changes. The list of weights then looks entirely different. This library
//! finds the one form behind all these costumes.
//!
//! ```
//! use undisguise::{same, Answer, Layer, Network};
//!
//! // Two inputs, two hidden neurons, one output.
//! let net = Network::new(vec![
//!     Layer::new(2, vec![1.0, -2.0, 0.5, 3.0], vec![0.1, -0.2]),
//!     Layer::new(2, vec![1.5, -1.0], vec![0.3]),
//! ]).unwrap();
//!
//! // The neurons trade places, and one is 8 times louder.
//! let costume = Network::new(vec![
//!     Layer::new(2, vec![4.0, 24.0, 1.0, -2.0], vec![-1.6, 0.1]),
//!     Layer::new(2, vec![-0.125, 1.5], vec![0.3]),
//! ]).unwrap();
//!
//! assert_eq!(same(&net, &costume, 1e-9), Answer::Same);
//! assert_eq!(net.undisguise().fingerprint(1e-6).hash, costume.undisguise().fingerprint(1e-6).hash);
//! ```
//!
//! For ReLU only, between fully connected layers. For tanh, GELU or SiLU the
//! costumes are other functions, and the library cannot tell from the weights
//! which one you use.
#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![doc = include_str!("../README.md")]
mod canon;
mod hash;
mod network;

pub use canon::{same, Answer, Canonical, Fingerprint};
pub use network::{Error, Layer, Network};
