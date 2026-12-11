//! Measures the classifier on a CSV of `name,origin` rows (JP, CN, KR, OTHER), such as the
//! held-out names `scripts/train_ngrams.py --holdout-csv` writes.
//!
//!     cargo run --release --example eval -- data/holdout.csv [other_scale]
//!
//! Prints, for each true origin, how its names were classified. An OTHER name is right
//! when it comes back Ambiguous.

use cjk_name_origin::{NameOriginClassifier, Origin};

const TRUTHS: [&str; 4] = ["JP", "CN", "KR", "OTHER"];
const ANSWERS: [Origin; 4] = [
    Origin::Japanese,
    Origin::Chinese,
    Origin::Korean,
    Origin::Ambiguous,
];

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: eval <names.csv> [other_scale]");
    let mut classifier = NameOriginClassifier::new();
    if let Some(scale) = args.next() {
        classifier = classifier.with_other_scale(scale.parse().expect("other_scale is a number"));
    }

    let text = std::fs::read_to_string(&path).expect("reading the CSV");
    let mut table = [[0u32; 4]; 4];
    for line in text.lines().skip(1) {
        // Names hold only letters, spaces, hyphens and apostrophes, so the last comma
        // separates the two columns.
        let Some((name, origin)) = line.rsplit_once(',') else {
            continue;
        };
        let Some(truth) = TRUTHS.iter().position(|t| *t == origin) else {
            continue;
        };
        let (answer, _) = classifier.classify(name);
        let column = ANSWERS.iter().position(|a| *a == answer).unwrap_or(3);
        table[truth][column] += 1;
    }

    println!(
        "{:<6} {:>8} {:>8} {:>8} {:>10} {:>8}",
        "truth", "Japanese", "Chinese", "Korean", "Ambiguous", "right"
    );
    for (truth, row) in TRUTHS.iter().zip(table) {
        let total: u32 = row.iter().sum();
        let right = row[TRUTHS.iter().position(|t| t == truth).unwrap_or(3)];
        println!(
            "{:<6} {:>8} {:>8} {:>8} {:>10} {:>7.1}%",
            truth,
            row[0],
            row[1],
            row[2],
            row[3],
            100.0 * f64::from(right) / f64::from(total.max(1))
        );
    }
}
