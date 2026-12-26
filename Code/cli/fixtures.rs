//! Benchmark messages and evaluation points, reproducible from archived seeds.
use crate::common::{hex_digest, pcs};
use p3_symmetric::CryptographicHasher;
use pcs::TowerLevel;
use pcs::{E, MerkleHash, evaluate};
use rand::{RngExt, SeedableRng};

pub struct Fixture {
    pub message: Vec<E>,
    pub point: Vec<E>,
    pub value: E,
}
impl Fixture {
    pub fn new(variables: usize, trial: usize, seed: [u8; 32]) -> Self {
        let mut random = rand::rngs::StdRng::from_seed(seed);
        let message: Vec<_> = (0..1 << variables)
            .map(|_| E::from_repr(random.random()))
            .collect();
        let point: Vec<_> = (0..variables)
            .map(|_| E::from_repr(random.random()))
            .collect();
        let value = evaluate(&message, &point);
        eprintln!(
            "fixture,{},{},{},{},{}",
            trial,
            hex_digest(&seed),
            fixture_digest(&message),
            fixture_digest(&point),
            fixture_digest(&[value])
        );

        Self {
            message,
            point,
            value,
        }
    }
}

// Each line is one independent, uniformly sampled 256-bit seed. Trial zero warms up.
pub fn shared_seeds(trials: usize) -> Vec<[u8; 32]> {
    let text =
        std::env::var("PCS_SHARED_SEEDS").expect("run via run.py with fresh random messages");
    let seeds: Vec<[u8; 32]> = text
        .lines()
        .map(|line| {
            assert_eq!(line.len(), 64);
            std::array::from_fn(|i| u8::from_str_radix(&line[2 * i..2 * i + 2], 16).unwrap())
        })
        .collect();
    assert_eq!(seeds.len(), trials + 1);
    seeds
}

fn fixture_digest(values: &[E]) -> String {
    hex_digest(&MerkleHash.hash_slice(pcs::wire::field_bytes(values)))
}
