//! Three independent linear codes on the same message. No PCS features.
use pcs_rs::{E, TowerLevel};
use {pcs_elliptic as ars, pcs_projected as prs, pcs_rs as rs};

fn main() -> std::io::Result<()> {
    let (k, n) = (256, 2048);
    let message: Vec<_> = (0..k).map(|i| E::from_repr(i as u128 + 1)).collect();
    let rs = rs::Code::new(
        rs::CodeSpec::new(k, n, rs::CodeConfig::ReedSolomon)?,
        rs::WeightSource::None,
        Default::default(),
    )?;
    let window = ars::CodeConfig::Augmented {
        checks: 128,
        spacing: 14,
        window: 30,
        stride: 2,
        dimension: 17,
    };
    let ars = ars::Code::new(
        ars::CodeSpec::new(k, n, window)?,
        ars::WeightSource::Random { save_to: None },
        Default::default(),
    )?;
    let projection = prs::CodeConfig::Projected { width: 13 };
    let prs = prs::Code::new(
        prs::CodeSpec::new(k, n, projection)?.with_projection_bits(128)?,
        prs::WeightSource::Random { save_to: None },
        Default::default(),
    )?;

    let positions = [0, 127, n - 1];
    let words = [
        rs.encode(&message),
        ars.encode(&message),
        prs.encode(&message),
    ];
    let samples = [
        rs.evaluate(&message, &positions),
        ars.evaluate(&message, &positions),
        prs.evaluate(&message, &positions),
    ];
    for (word, values) in words.iter().zip(samples) {
        assert_eq!(word.len(), n);
        assert_eq!(values, positions.map(|i| word[i]));
    }
    println!("Checked three length-{n} codewords from one length-{k} message.");
    Ok(())
}

#[test]
fn three_families_link_and_run_together() {
    main().unwrap();
}
