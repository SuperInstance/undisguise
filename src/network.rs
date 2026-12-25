use std::fmt;

/// One fully connected layer.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub(crate) inputs: usize,
    /// One row for each neuron: what it takes from each input.
    pub(crate) weights: Vec<f64>,
    pub(crate) bias: Vec<f64>,
}

impl Layer {
    /// `weights` holds one row after the other, each row being what one neuron
    /// takes from the `inputs`. One bias for each neuron. (PyTorch's `Linear`
    /// stores them so.) Mistakes come to light in [`Network::new`].
    pub fn new(inputs: usize, weights: Vec<f64>, bias: Vec<f64>) -> Self {
        Layer {
            inputs,
            weights,
            bias,
        }
    }

    /// The same from 32-bit numbers.
    pub fn from_f32(inputs: usize, weights: &[f32], bias: &[f32]) -> Self {
        let wide = |v: &[f32]| v.iter().map(|&x| x.into()).collect();
        Layer::new(inputs, wide(weights), wide(bias))
    }

    /// How many numbers go in.
    pub fn inputs(&self) -> usize {
        self.inputs
    }

    /// How many neurons there are.
    pub fn outputs(&self) -> usize {
        self.bias.len()
    }

    /// The weights, row by row.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// The biases.
    pub fn bias(&self) -> &[f64] {
        &self.bias
    }

    pub(crate) fn row(&self, neuron: usize) -> &[f64] {
        &self.weights[neuron * self.inputs..][..self.inputs]
    }
}

/// Fully connected layers with ReLU between them, and nothing after the last.
#[derive(Clone, Debug, PartialEq)]
pub struct Network {
    pub(crate) layers: Vec<Layer>,
}

/// What is wrong with a network.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// There is no layer.
    Empty,
    /// The numbers of this layer (counted from 0) do not fit together, or not
    /// with the layer before.
    Shape(usize),
    /// This layer holds an infinity or something that is not a number.
    NotFinite(usize),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Empty => write!(f, "a network needs at least one layer"),
            Error::Shape(l) => write!(f, "the sizes of layer {l} do not fit"),
            Error::NotFinite(l) => write!(f, "layer {l} holds a number that is not finite"),
        }
    }
}

impl std::error::Error for Error {}

impl Network {
    /// Put layers together, the first one first.
    pub fn new(layers: Vec<Layer>) -> Result<Self, Error> {
        if layers.is_empty() {
            return Err(Error::Empty);
        }
        for (i, layer) in layers.iter().enumerate() {
            let fits_before = i == 0 || layers[i - 1].outputs() == layer.inputs;
            if Some(layer.weights.len()) != layer.inputs.checked_mul(layer.outputs())
                || !fits_before
            {
                return Err(Error::Shape(i));
            }
            if !layer
                .weights
                .iter()
                .chain(&layer.bias)
                .all(|x| x.is_finite())
            {
                return Err(Error::NotFinite(i));
            }
        }
        Ok(Network { layers })
    }

    /// The layers, the first one first.
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// What the network makes of `input`.
    ///
    /// # Panics
    /// When `input` has another length than the first layer expects.
    pub fn run(&self, input: &[f64]) -> Vec<f64> {
        assert_eq!(input.len(), self.layers[0].inputs, "wrong number of inputs");
        let mut signal = input.to_vec();
        for (i, layer) in self.layers.iter().enumerate() {
            if i > 0 {
                signal.iter_mut().for_each(|x| *x = x.max(0.0));
            }
            signal = (0..layer.outputs())
                .map(|n| {
                    let taken: f64 = layer.row(n).iter().zip(&signal).map(|(w, x)| w * x).sum();
                    taken + layer.bias[n]
                })
                .collect();
        }
        signal
    }
}
