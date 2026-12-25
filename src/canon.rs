use crate::{hash::sha256, Layer, Network};

/// A network without its costume.
///
/// * Every hidden neuron takes in weights and bias of length 1. What it was
///   louder or quieter has gone to the neurons after it.
/// * Neurons that do nothing are gone, and neurons that do the same are one.
/// * The neurons of a layer are in a fixed order.
///
/// It computes what the original computes, but for rounding.
#[derive(Clone, Debug, PartialEq)]
pub struct Canonical {
    network: Network,
}

/// A short name for a network, the same in every costume.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fingerprint {
    /// SHA-256 of the sizes and the rounded numbers.
    pub hash: [u8; 32],
    /// How close the closest number is to where rounding would have gone the
    /// other way, in steps: 0 to 0.5. When the noise in your numbers is not well
    /// below this, two costumes can get different hashes. Then use [`same`].
    pub closest: f64,
}

/// What [`same`] found.
#[derive(Clone, Debug, PartialEq)]
pub enum Answer {
    /// One is the other in disguise: after undressing, all numbers agree within
    /// the tolerance.
    Same,
    /// They are different functions. For this input the outputs differ by far
    /// more than the tolerance explains.
    Different(Vec<f64>),
    /// The weights do not agree and no input was found that tells them apart.
    /// Either they differ very little or very rarely, or they are the same
    /// function in a way that rescaling and shuffling do not explain.
    Unknown,
}

impl std::fmt::Display for Fingerprint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.hash.iter().try_for_each(|b| write!(f, "{b:02x}"))
    }
}

/// The length of a neuron's weights and bias together. Scaled first, so that
/// very large and very small numbers do no harm.
fn length(layer: &Layer, neuron: usize) -> f64 {
    let all = || layer.row(neuron).iter().chain([&layer.bias[neuron]]);
    let most = all().fold(0f64, |m, x| m.max(x.abs()));
    if most == 0.0 {
        return 0.0;
    }
    most * all().map(|x| (x / most) * (x / most)).sum::<f64>().sqrt()
}

fn scale_row(layer: &mut Layer, neuron: usize, by: f64) {
    let row = &mut layer.weights[neuron * layer.inputs..][..layer.inputs];
    row.iter_mut().for_each(|w| *w /= by);
    layer.bias[neuron] /= by;
}

/// Keep only these neurons, in this order.
fn choose(layers: &mut [Layer], k: usize, keep: &[usize]) {
    let layer = &layers[k];
    let weights = keep.iter().flat_map(|&n| layer.row(n).to_vec()).collect();
    let bias = keep.iter().map(|&n| layer.bias[n]).collect();
    layers[k] = Layer::new(layer.inputs, weights, bias);
    let next = &layers[k + 1];
    let weights = (0..next.outputs())
        .flat_map(|n| keep.iter().map(move |&i| next.row(n)[i]))
        .collect();
    layers[k + 1] = Layer::new(keep.len(), weights, next.bias.clone());
}

/// Send `share` of what neuron `from` sends on through neuron `to` instead.
fn hand_over(next: &mut Layer, from: usize, to: usize, share: f64) {
    for row in next.weights.chunks_mut(next.inputs) {
        row[to] += share * row[from];
        row[from] = 0.0;
    }
}

/// The hidden neurons of layer `k` that can matter, after bringing all of them
/// to length 1 and joining the ones that are the same.
fn tidy(layers: &mut [Layer], k: usize, tolerance: f64) -> Vec<usize> {
    let (before, after) = layers.split_at_mut(k + 1);
    let (layer, next) = (&mut before[k], &mut after[0]);
    let mut keep: Vec<usize> = vec![];
    for n in 0..layer.outputs() {
        // Nothing comes in: a constant. It becomes part of the next bias.
        if layer.row(n).iter().all(|&w| w == 0.0) {
            let constant = layer.bias[n].max(0.0);
            for (row, bias) in next.weights.chunks(next.inputs).zip(&mut next.bias) {
                *bias += row[n] * constant;
            }
            continue;
        }
        // From the second layer on, all inputs are zero or more. With nothing
        // above zero to take from them, the neuron never fires.
        let silent = layer.bias[n] <= 0.0 && layer.row(n).iter().all(|&w| w <= 0.0);
        if k > 0 && silent {
            continue;
        }
        let by = length(layer, n);
        scale_row(layer, n, by);
        next.weights
            .chunks_mut(next.inputs)
            .for_each(|row| row[n] *= by);
        let alike = |&&m: &&usize| {
            (layer.bias[m] - layer.bias[n]).abs() <= tolerance
                && layer
                    .row(m)
                    .iter()
                    .zip(layer.row(n))
                    .all(|(a, b)| (a - b).abs() <= tolerance)
        };
        match keep.iter().find(alike) {
            Some(&twin) => hand_over(next, n, twin, 1.0),
            None => keep.push(n),
        }
    }
    // Nothing goes out. Twins can cancel each other, but for rounding.
    let most = next.weights.iter().fold(0f64, |m, w| m.max(w.abs()));
    keep.retain(|&n| {
        next.weights
            .chunks(next.inputs)
            .any(|row| row[n].abs() > tolerance * most)
    });
    keep
}

impl Network {
    /// Take the costume off. Numbers closer than 1e-9 count as equal: right for
    /// 64-bit weights.
    pub fn undisguise(&self) -> Canonical {
        self.undisguise_within(1e-9)
    }

    /// Take the costume off, with your own tolerance. For weights that were ever
    /// stored in 32 bits, 1e-5 is a good start.
    pub fn undisguise_within(&self, tolerance: f64) -> Canonical {
        let mut layers = self.layers.clone();
        // A neuron that goes can leave one before it with nothing to do, and one
        // after it with nothing to hear. So until nothing changes.
        loop {
            let before: usize = layers.iter().map(Layer::outputs).sum();
            for k in 0..layers.len() - 1 {
                let keep = tidy(&mut layers, k, tolerance);
                choose(&mut layers, k, &keep);
            }
            if layers.iter().map(Layer::outputs).sum::<usize>() == before {
                break;
            }
        }
        // The order. Rounded, because the same number can come out with another
        // last digit in another costume.
        let step = tolerance.max(1e-15) * 1024.0;
        for k in 0..layers.len() - 1 {
            let layer = &layers[k];
            let key = |n: usize| -> Vec<i64> {
                let all = layer.row(n).iter().chain([&layer.bias[n]]);
                all.map(|x| (x / step).round() as i64).collect()
            };
            let mut order: Vec<(Vec<i64>, usize)> =
                (0..layer.outputs()).map(|n| (key(n), n)).collect();
            order.sort();
            let order: Vec<usize> = order.into_iter().map(|(_, n)| n).collect();
            choose(&mut layers, k, &order);
        }
        Canonical {
            network: Network { layers },
        }
    }

    /// The same function, with every hidden neuron taking in as much as it gives
    /// out (squares added up). Of all rescalings this one has the smallest
    /// weights. Do this before storing weights in few bits.
    pub fn balanced(&self) -> Network {
        let mut layers = self.layers.clone();
        for _ in 0..1000 {
            let mut most = 1f64;
            for k in 0..layers.len() - 1 {
                for n in 0..layers[k].outputs() {
                    let column = |row: &[f64]| row[n];
                    let next = &layers[k + 1];
                    let out: Vec<f64> = next.weights.chunks(next.inputs).map(column).collect();
                    let out = length(&Layer::new(out.len(), out, vec![0.0]), 0);
                    let into = length(&layers[k], n);
                    let by = (into / out).sqrt();
                    if into == 0.0 || !by.is_finite() || by == 0.0 {
                        continue; // it does nothing, or is a constant
                    }
                    scale_row(&mut layers[k], n, by);
                    let next = &mut layers[k + 1];
                    next.weights
                        .chunks_mut(next.inputs)
                        .for_each(|row| row[n] *= by);
                    most = most.max(by).max(1.0 / by);
                }
            }
            if most < 1.0 + 1e-13 {
                break;
            }
        }
        Network { layers }
    }
}

impl Canonical {
    /// The undressed network.
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// A short name, from the numbers rounded to whole `step`s.
    ///
    /// Two networks with the same hash agree in every number within one step. A
    /// change smaller than that can go unseen. Different hashes do not prove
    /// that the networks are different: look at [`Fingerprint::closest`].
    pub fn fingerprint(&self, step: f64) -> Fingerprint {
        let mut bytes = b"undisguise 1".to_vec();
        bytes.extend(step.to_bits().to_le_bytes());
        let mut closest = 0.5f64;
        for layer in &self.network.layers {
            for size in [layer.inputs, layer.outputs()] {
                bytes.extend((size as u64).to_le_bytes());
            }
            for x in layer.weights.iter().chain(&layer.bias) {
                let steps = x / step;
                let whole = steps.round();
                closest = closest.min(0.5 - (steps - whole).abs());
                // Adding 0 turns a minus zero into a zero.
                bytes.extend((whole + 0.0).to_bits().to_le_bytes());
            }
        }
        Fingerprint {
            hash: sha256(&bytes),
            closest,
        }
    }
}

/// Is one of these the other in disguise?
///
/// Safer than comparing fingerprints, because it pairs up the neurons and allows
/// every number to be off by `tolerance` (try 1e-9, or 1e-5 when the weights
/// were stored in 32 bits). When they are not the same, it looks for an input
/// that proves it.
pub fn same(a: &Network, b: &Network, tolerance: f64) -> Answer {
    if a.layers[0].inputs != b.layers[0].inputs || a.outputs() != b.outputs() {
        return Answer::Unknown;
    }
    let (ca, cb) = (
        a.undisguise_within(tolerance),
        b.undisguise_within(tolerance),
    );
    if agree(&ca.network, &cb.network, tolerance) {
        return Answer::Same;
    }
    witness(a, b, tolerance).map_or(Answer::Unknown, Answer::Different)
}

/// Do all numbers agree, after pairing up the neurons layer by layer?
fn agree(a: &Network, b: &Network, tolerance: f64) -> bool {
    if a.layers.len() != b.layers.len() {
        return false;
    }
    // Input i of the present layer of b is input pairs[i] of that of a.
    let mut pairs: Vec<usize> = (0..a.layers[0].inputs).collect();
    for (k, (la, lb)) in a.layers.iter().zip(&b.layers).enumerate() {
        if la.inputs != lb.inputs || la.outputs() != lb.outputs() {
            return false;
        }
        let last = k + 1 == a.layers.len();
        // Hidden neurons have length 1. The last layer has its own scale.
        let all = la.weights.iter().chain(&la.bias);
        let scale = if last {
            all.fold(0f64, |m, x| m.max(x.abs()))
        } else {
            1.0
        };
        // Rounding adds up over the numbers and the layers.
        let near = tolerance * scale * (4.0 + 4.0 * k as f64);
        let alike = |i: usize, j: usize| {
            let (ra, rb) = (la.row(i), lb.row(j));
            (la.bias[i] - lb.bias[j]).abs() <= near
                && pairs
                    .iter()
                    .zip(rb)
                    .all(|(&p, y)| (ra[p] - y).abs() <= near)
        };
        if last {
            return (0..la.outputs()).all(|n| alike(n, n));
        }
        let mut free = vec![true; la.outputs()];
        let mut next = vec![];
        for j in 0..lb.outputs() {
            let Some(i) = (0..la.outputs()).find(|&i| free[i] && alike(i, j)) else {
                return false;
            };
            free[i] = false;
            next.push(i);
        }
        pairs = next;
    }
    false
}

/// An input for which the outputs are further apart than rounding explains.
fn witness(a: &Network, b: &Network, tolerance: f64) -> Option<Vec<f64>> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut dice = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let inputs = a.layers[0].inputs;
    let depth = a.layers.len().max(b.layers.len()) as f64;
    (0..2000).find_map(|round| {
        let size = [1.0, 0.1, 10.0, 0.01, 100.0][round % 5];
        let x: Vec<f64> = match round {
            0 => vec![0.0; inputs],
            // Every other time only a few inputs are there.
            _ => (0..inputs)
                .map(|_| {
                    if round % 2 == 0 && dice() < 0.8 {
                        0.0
                    } else {
                        size * dice()
                    }
                })
                .collect(),
        };
        let room = 100.0 * tolerance * depth * a.loudest(&x).max(b.loudest(&x));
        let far = a
            .run(&x)
            .iter()
            .zip(b.run(&x))
            .any(|(p, q)| (p - q).abs() > room);
        far.then_some(x)
    })
}

impl Network {
    fn outputs(&self) -> usize {
        self.layers[self.layers.len() - 1].outputs()
    }

    /// The most that any output could be if nothing cancelled: the size that
    /// rounding errors are measured by.
    fn loudest(&self, input: &[f64]) -> f64 {
        let mut signal: Vec<f64> = input.iter().map(|x| x.abs()).collect();
        for layer in &self.layers {
            signal = (0..layer.outputs())
                .map(|n| {
                    let taken: f64 = layer
                        .row(n)
                        .iter()
                        .zip(&signal)
                        .map(|(w, x)| w.abs() * x)
                        .sum();
                    taken + layer.bias[n].abs()
                })
                .collect();
        }
        signal.into_iter().fold(0.0, f64::max)
    }
}
