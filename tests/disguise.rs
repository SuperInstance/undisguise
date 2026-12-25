use undisguise::{same, Answer, Error, Layer, Network};

struct Dice(u64);
impl Dice {
    fn unit(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn bell(&mut self) -> f64 {
        (0..6).map(|_| self.unit()).sum::<f64>() - 3.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.unit() * n as f64) as usize
    }
}

fn network(dice: &mut Dice, sizes: &[usize]) -> Network {
    let layer = |w: &[usize], dice: &mut Dice| {
        let weights = (0..w[0] * w[1]).map(|_| dice.bell()).collect();
        Layer::new(w[0], weights, (0..w[1]).map(|_| dice.bell()).collect())
    };
    Network::new(sizes.windows(2).map(|w| layer(w, dice)).collect()).unwrap()
}

fn rows(layer: &Layer) -> Vec<Vec<f64>> {
    layer
        .weights()
        .chunks(layer.inputs())
        .map(<[f64]>::to_vec)
        .collect()
}

/// Rescale by up to a factor of e^(wide * 3), shuffle, and add a neuron that is
/// never heard, one that is constant, one that never fires and a split one.
fn disguise(net: &Network, dice: &mut Dice, wide: f64, extras: bool) -> Network {
    let mut layers: Vec<(Vec<Vec<f64>>, Vec<f64>)> = net
        .layers()
        .iter()
        .map(|l| (rows(l), l.bias().to_vec()))
        .collect();
    for k in 0..layers.len() - 1 {
        let inputs = layers[k].0[0].len();
        if extras {
            // unheard
            layers[k].0.push((0..inputs).map(|_| dice.bell()).collect());
            layers[k].1.push(dice.bell());
            layers[k + 1].0.iter_mut().for_each(|r| r.push(0.0));
            // constant, taken off the next bias again
            let (constant, bias) = (dice.unit() + 0.5, dice.bell());
            layers[k].0.push(vec![0.0; inputs]);
            layers[k].1.push(constant);
            for n in 0..layers[k + 1].1.len() {
                layers[k + 1].0[n].push(bias);
                layers[k + 1].1[n] -= bias * constant;
            }
            // split in two halves
            let n = dice.below(layers[k].1.len() - 2);
            let share = dice.bell();
            let (row, bias) = (layers[k].0[n].clone(), layers[k].1[n]);
            layers[k].0.push(row);
            layers[k].1.push(bias);
            for r in layers[k + 1].0.iter_mut() {
                r.push(r[n] * share);
                r[n] *= 1.0 - share;
            }
            // never fires: it can only do so behind another hidden layer
            if k > 0 {
                layers[k]
                    .0
                    .push((0..inputs).map(|_| -dice.unit()).collect());
                layers[k].1.push(-dice.unit());
                layers[k + 1].0.iter_mut().for_each(|r| r.push(5.0));
            }
        }
        let size = layers[k].1.len();
        for n in 0..size {
            let by = (wide * dice.bell()).exp();
            layers[k].0[n].iter_mut().for_each(|w| *w *= by);
            layers[k].1[n] *= by;
            layers[k + 1].0.iter_mut().for_each(|r| r[n] /= by);
        }
        for n in (1..size).rev() {
            let m = dice.below(n + 1);
            layers[k].0.swap(n, m);
            layers[k].1.swap(n, m);
            layers[k + 1].0.iter_mut().for_each(|r| r.swap(n, m));
        }
    }
    let layer =
        |(rows, bias): (Vec<Vec<f64>>, Vec<f64>)| Layer::new(rows[0].len(), rows.concat(), bias);
    Network::new(layers.into_iter().map(layer).collect()).unwrap()
}

fn apart(a: &Network, b: &Network, dice: &mut Dice) -> f64 {
    (0..50)
        .map(|_| {
            let x: Vec<f64> = (0..a.layers()[0].inputs()).map(|_| dice.bell()).collect();
            let (p, q) = (a.run(&x), b.run(&x));
            let most = p.iter().fold(1.0, |m: f64, v| m.max(v.abs()));
            p.iter()
                .zip(q)
                .fold(0.0, |m: f64, (p, q)| m.max((p - q).abs() / most))
        })
        .fold(0.0, f64::max)
}

const SHAPES: [&[usize]; 5] = [
    &[3, 2],
    &[4, 6, 2],
    &[2, 5, 5, 1],
    &[8, 16, 16, 4],
    &[5, 7, 6, 5, 3],
];

#[test]
fn two_hundred_costumes_one_network() {
    let mut dice = Dice(1);
    for shape in SHAPES {
        let net = network(&mut dice, shape);
        let bare = net.undisguise();
        assert!(apart(&net, bare.network(), &mut dice) < 1e-12);
        let name = bare.fingerprint(1e-6);
        for i in 0..200 {
            let costume = disguise(&net, &mut dice, 1.5, i % 2 == 1);
            assert!(
                apart(&net, &costume, &mut dice) < 1e-9,
                "the test's own disguise is wrong"
            );
            assert_eq!(same(&net, &costume, 1e-9), Answer::Same, "{shape:?} {i}");
            if name.closest > 1e-6 {
                assert_eq!(
                    costume.undisguise().fingerprint(1e-6).hash,
                    name.hash,
                    "{shape:?} {i}"
                );
            }
        }
    }
}

#[test]
fn undressing_twice_changes_nothing() {
    let mut dice = Dice(2);
    for shape in SHAPES {
        let net = network(&mut dice, shape);
        let once = disguise(&net, &mut dice, 1.0, true).undisguise();
        let twice = once.network().undisguise();
        assert_eq!(same(once.network(), twice.network(), 1e-12), Answer::Same);
        let sizes = |n: &Network| n.layers().iter().map(Layer::outputs).collect::<Vec<_>>();
        assert_eq!(
            sizes(once.network()),
            sizes(&net),
            "the extra neurons are gone"
        );
    }
}

/// One weight, one percent larger, in disguise. And an input that proves it.
#[test]
fn a_changed_weight_shows() {
    let mut dice = Dice(3);
    for shape in SHAPES {
        for _ in 0..40 {
            let net = network(&mut dice, shape);
            let k = dice.below(net.layers().len());
            let mut layers = net.layers().to_vec();
            let mut weights = layers[k].weights().to_vec();
            let i = dice.below(weights.len());
            weights[i] = weights[i] * 1.01 + 0.001;
            layers[k] = Layer::new(layers[k].inputs(), weights, layers[k].bias().to_vec());
            let changed = disguise(&Network::new(layers).unwrap(), &mut dice, 1.0, true);
            match same(&net, &changed, 1e-9) {
                Answer::Same => panic!("missed"),
                Answer::Different(x) => {
                    let (p, q) = (net.run(&x), changed.run(&x));
                    assert!(p.iter().zip(q).any(|(p, q)| (p - q).abs() > 1e-9));
                }
                // The change may sit behind a neuron that never fires.
                Answer::Unknown => assert!(apart(&net, &changed, &mut dice) < 1e-6),
            }
        }
    }
}

#[test]
fn weights_that_went_through_32_bits() {
    let mut dice = Dice(4);
    let mut found = 0;
    for shape in SHAPES {
        for _ in 0..40 {
            let net = network(&mut dice, shape);
            let costume = disguise(&net, &mut dice, 1.0, false);
            let narrow = |l: &Layer| {
                let f = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
                Layer::from_f32(l.inputs(), &f(l.weights()), &f(l.bias()))
            };
            let costume = Network::new(costume.layers().iter().map(narrow).collect()).unwrap();
            found += u32::from(same(&net, &costume, 1e-5) == Answer::Same);
            assert!(!matches!(same(&net, &costume, 1e-5), Answer::Different(_)));
        }
    }
    assert_eq!(found, 200);
}

/// Rows that agree in the first numbers, so that the order hangs on rounding.
#[test]
fn symmetric_weights() {
    let mut dice = Dice(5);
    let hidden = vec![1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0];
    let net = Network::new(vec![
        Layer::new(2, hidden, vec![0.0; 4]),
        Layer::new(4, vec![1.0, -2.0, 3.0, -4.0], vec![0.5]),
    ])
    .unwrap();
    let name = net.undisguise().fingerprint(1e-6).hash;
    for _ in 0..500 {
        let costume = disguise(&net, &mut dice, 2.0, true);
        assert_eq!(same(&net, &costume, 1e-9), Answer::Same);
        assert_eq!(costume.undisguise().fingerprint(1e-6).hash, name);
    }
}

#[test]
fn networks_that_come_to_nothing() {
    // The only hidden neuron never matters, so the output is a constant.
    let constant = Network::new(vec![
        Layer::new(1, vec![0.0], vec![2.0]),
        Layer::new(1, vec![3.0], vec![1.0]),
    ])
    .unwrap();
    let bare = constant.undisguise();
    assert_eq!(bare.network().run(&[123.0]), [7.0]);
    assert_eq!(bare.network().layers()[0].outputs(), 0);
    let deeper = Network::new(vec![
        Layer::new(1, vec![0.0], vec![1.0]),
        Layer::new(1, vec![1.0], vec![0.0]),
        Layer::new(1, vec![7.0], vec![0.0]),
    ])
    .unwrap();
    assert_eq!(deeper.undisguise().network().run(&[-5.0]), [7.0]);
    assert_eq!(same(&deeper, &deeper.balanced(), 1e-9), Answer::Same);
}

#[test]
fn balancing_keeps_the_function_and_makes_weights_smallest() {
    let mut dice = Dice(6);
    let size = |n: &Network| -> f64 {
        n.layers()
            .iter()
            .flat_map(|l| l.weights().iter().chain(l.bias()))
            .map(|x| x * x)
            .sum()
    };
    for shape in SHAPES {
        let net = network(&mut dice, shape);
        let costume = disguise(&net, &mut dice, 1.5, false);
        let (a, b) = (net.balanced(), costume.balanced());
        assert!(apart(&net, &b, &mut dice) < 1e-9);
        assert!((size(&a) / size(&b) - 1.0).abs() < 1e-9);
        assert!(
            size(&a) <= size(&net) * (1.0 + 1e-12) && size(&b) <= size(&costume) * (1.0 + 1e-12)
        );
    }
}

#[test]
fn what_is_refused() {
    let one = |i, w, b| Network::new(vec![Layer::new(i, w, b)]);
    assert_eq!(Network::new(vec![]), Err(Error::Empty));
    assert_eq!(one(2, vec![1.0; 3], vec![0.0]), Err(Error::Shape(0)));
    assert_eq!(one(1, vec![f64::NAN], vec![0.0]), Err(Error::NotFinite(0)));
    assert_eq!(
        one(1, vec![1.0], vec![f64::INFINITY]),
        Err(Error::NotFinite(0))
    );
    let (a, b) = (
        Layer::new(1, vec![1.0], vec![0.0]),
        Layer::new(2, vec![1.0; 2], vec![0.0]),
    );
    assert_eq!(Network::new(vec![a, b]), Err(Error::Shape(1)));
}
