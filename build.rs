use std::env;
use std::fs;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-changed=data/ngram_weights.rs");
    println!("cargo:rerun-if-env-changed=CJK_NGRAM_WEIGHTS");

    let out_dir = env::var("OUT_DIR").expect("OUT_DIR not set");
    let dest_path = Path::new(&out_dir).join("generated_ngram_weights.rs");

    let custom_path = env::var("CJK_NGRAM_WEIGHTS")
        .ok()
        .filter(|p| Path::new(p).exists());

    let default_path = Path::new("data/ngram_weights.rs");

    if let Some(src) = custom_path.as_deref().map(Path::new).or_else(|| {
        if default_path.exists() {
            Some(default_path)
        } else {
            None
        }
    }) {
        let content = fs::read_to_string(src).expect("Failed to read ngram_weights.rs");
        fs::write(&dest_path, content).expect("Failed to write generated_ngram_weights.rs");
    } else {
        let fallback = "// Default empty n-gram table (run train_ngrams.py to populate data/ngram_weights.rs)
pub static NGRAM_WEIGHTS: &[(&str, [f32; 4])] = &[];
";
        fs::write(&dest_path, fallback).expect("Failed to write fallback generated_ngram_weights.rs");
    }
}
