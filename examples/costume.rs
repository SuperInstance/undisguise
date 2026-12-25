//! A network of the size of a small digit reader, put in a costume and
//! recognised. `cargo run --release --example costume`
use std::time::Instant;
use undisguise::{same, Answer, Layer, Network};

fn main() {
    let mut s = 7u64;
    let mut roll = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    };
    let sizes = [64, 128, 128, 10];
    let mut layer = |i: usize, o: usize| {
        let weights = (0..i * o).map(|_| roll() * 0.2).collect();
        Layer::new(i, weights, (0..o).map(|_| roll() * 0.1).collect())
    };
    let net = Network::new(sizes.windows(2).map(|w| layer(w[0], w[1])).collect()).unwrap();

    // The costume: neuron n is 2^(n mod 9 - 4) times louder, and all stand in
    // the opposite order.
    let mut layers = net.layers().to_vec();
    for k in 0..layers.len() - 1 {
        let by = |n: usize| 2f64.powi((n % 9) as i32 - 4);
        let (now, next) = (&layers[k], &layers[k + 1]);
        let (i, o) = (now.inputs(), now.outputs());
        let weights = (0..o)
            .rev()
            .flat_map(|n| now.weights()[n * i..][..i].iter().map(move |w| w * by(n)));
        let bias = (0..o).rev().map(|n| now.bias()[n] * by(n));
        let now = Layer::new(i, weights.collect(), bias.collect());
        let weights = next
            .weights()
            .chunks(o)
            .flat_map(|r| (0..o).rev().map(move |n| r[n] / by(n)));
        layers[k + 1] = Layer::new(o, weights.collect(), next.bias().to_vec());
        layers[k] = now;
    }
    let costume = Network::new(layers).unwrap();

    let first = |n: &Network| {
        format!(
            "{:+.3} {:+.3} {:+.3}",
            n.layers()[0].weights()[0],
            n.layers()[0].weights()[1],
            n.layers()[0].weights()[2]
        )
    };
    println!(
        "first weights as stored:   {}   and   {}",
        first(&net),
        first(&costume)
    );
    let t = Instant::now();
    let name = net.undisguise().fingerprint(1e-6);
    let took = t.elapsed();
    println!("name of the network:       {name}");
    println!(
        "name of the costume:       {}",
        costume.undisguise().fingerprint(1e-6)
    );
    println!(
        "closest to a rounding edge: {:.6} steps; {:.1} ms for a name",
        name.closest,
        took.as_secs_f64() * 1e3
    );
    let t = Instant::now();
    assert_eq!(same(&net, &costume, 1e-9), Answer::Same);
    println!("same: yes, in {:.1} ms", t.elapsed().as_secs_f64() * 1e3);
}
