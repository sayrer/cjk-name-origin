# cjk-name-origin

A Rust crate that infers whether a romanized author name is **Japanese**, **Chinese**
(Pinyin, Cantonese, Wade-Giles, Taiwanese, Hokkien) or **Korean**, and answers
**Ambiguous** when it cannot tell or when the name is not East Asian at all. The crate has
no dependencies. A Python script trains its n-gram weights from names in Wikidata.

```rust
use cjk_name_origin::{NameOriginClassifier, Origin};

let clf = NameOriginClassifier::new();
let (origin, margin) = clf.classify("Kazuho Oku");
assert_eq!(origin, Origin::Japanese);
assert_eq!(clf.classify("Yann LeCun").0, Origin::Ambiguous);
```

## Layout

```text
cjk-name-origin/
├── Cargo.toml
├── build.rs                 # Embeds data/ngram_weights.rs at compile time
├── src/
│   └── lib.rs               # Phonotactic rules + n-gram classifier, and its tests
├── examples/
│   └── eval.rs              # Scores the classifier on a CSV of labelled names
├── data/
│   ├── names.csv            # Every training name: name,origin (JP, CN, KR, OTHER)
│   ├── holdout.csv          # The tenth of names.csv that is kept out of training
│   └── ngram_weights.rs     # Trained weights: sorted slice of (&str, [f32; 4])
└── scripts/
    └── train_ngrams.py      # Fetches names from Wikidata and trains the weights
```

## How it decides

Each word of the name is scored for the three origins in two ways, and the scores are
added up:

- **Phonotactic rules** in `src/lib.rs`: spelling patterns such as Hepburn `tsu`/`shi`,
  Pinyin `zh-`/`x-`, Korean `eo`/`eu`, and lists of common surnames.
- **Character n-grams** of 2 to 4 letters, with weights learned from the names in
  `data/names.csv`. Each n-gram has four weights: Japanese, Chinese, Korean, and not East
  Asian.

The answer is the origin with the highest score, or `Ambiguous` when:

- the lead over the second origin is under the margin (1.5 by default,
  `with_min_margin`), or
- the "not East Asian" weights, times a scale (2.0 by default, `with_other_scale`), beat
  the best origin. A scale of `0.0` turns this check off.

`classify` returns the origin and the margin it won by.

## Tests

```bash
cargo test
```

Four tests, which pass with the weights checked in. One is a benchmark of 40 names chosen
to be hard (Korean `Ryu`, Hokkien `Lim Boon Keng`, names valid in more than one language).

## Accuracy

On the 13,346 names in `data/holdout.csv`, which the checked-in weights were not trained
on:

```bash
cargo run --release --example eval -- data/holdout.csv
```

```text
truth  Japanese  Chinese   Korean  Ambiguous    right
JP         3322        7        9         58    97.8%
CN           39     2945       99        255    88.2%
KR           11       76     2859         80    94.5%
OTHER       116       67       72       3331    92.9%
```

Each row is a true origin and how its names were classified; an `OTHER` name is right when
it comes back `Ambiguous`. Read the figures with these in mind:

- The labels are countries of citizenship, not name origins, so some are wrong: a French
  name held by a citizen of China counts as an error when it is called `Ambiguous`.
- The table size and the scale of 2.0 were chosen by looking at this same table, so the
  figures are a little optimistic.

## Reproducing the weights

`data/ngram_weights.rs` is built from `data/names.csv` alone, with no network. This
command rewrites it, and `data/holdout.csv`, byte for byte:

```bash
python3 scripts/train_ngrams.py --csv data/names.csv --holdout-csv data/holdout.csv
cargo test
```

The script needs Python 3 and nothing else for this step. `--holdout-csv` leaves out of
training the tenth of the names whose hash (CRC-32 of the lowercased name) is divisible by
ten, and writes them to that file. Without it, the weights are trained on every name.

`build.rs` embeds `data/ngram_weights.rs` in the crate at compile time. Set
`CJK_NGRAM_WEIGHTS=/path/to/weights.rs` to build with a different table.

## Reproducing the names

`data/names.csv` holds 133,686 names fetched from the
[Wikidata Query Service](https://query.wikidata.org/): English labels of people, by country
of citizenship. Wikidata's data is in the public domain (CC0). Fetching needs the
`requests` package (`pip install requests`).

| Origin | Names | Countries of citizenship |
|---|---|---|
| `JP` | 33,444 | Japan |
| `CN` | 33,203 | Mainland China, Taiwan, Hong Kong; Singapore and Malaysia (Chinese names only) |
| `KR` | 30,664 | South Korea |
| `OTHER` | 36,375 | United States, United Kingdom, France, Germany, Italy, Spain, Netherlands, Sweden, Poland, Russia, Brazil, India, Turkey, Nigeria, Vietnam |

It was built with the equivalent of these commands, in this order:

```bash
python3 scripts/train_ngrams.py --fetch-wikidata --only JP --only CN --only KR --pages 7 --csv data/names.csv
python3 scripts/train_ngrams.py --fetch-wikidata --only OTHER --pages 2 --csv data/names.csv
python3 scripts/train_ngrams.py --fetch-wikidata --only CN --pages 1 --csv data/names.csv
```

Each run loads the CSV, adds the names it fetched, and rewrites the file with no name
listed twice for one origin (compared without regard to case). `--pages` is the number of
pages fetched per country, `--limit` (default 6,000) the rows per page for Japan and South
Korea; the other countries use a half or a quarter of it.

**A fresh fetch will not give the same file.** The queries have no `ORDER BY`, because
sorting makes them run past Wikidata's 60-second limit, so each run returns a somewhat
different sample; and Wikidata itself changes. The checked-in CSV is the record of what was
fetched, which is why it is in the repository. To grow it, run the fetch again with
`--start-page` set past the pages already taken.

Two things about the sources:

- Singapore and Malaysia were added for Hokkien, Teochew and Hakka romanizations, which
  the other three Chinese sources hardly have and which otherwise look Korean (`Lim`,
  `Boon`). A person from those two countries is kept only if their Chinese-language label
  is two or three Han characters, the shape of a Chinese name. About one in ten of the
  names that pass are still not Chinese.
- 136 names are listed under more than one origin ("Andy Lee"). They are kept, as
  different rows.

## Training from your own names

```bash
python3 scripts/train_ngrams.py --input authors.csv --out-rs data/ngram_weights.rs
```

`authors.csv` has the columns `name,origin`, with origins `JP`, `CN`, `KR` and `OTHER`, and
needs at least one name of each. `--input` can be combined with `--csv`.

## License

Apache License 2.0; see `LICENSE`. The names in `data/` come from Wikidata, which is in
the public domain (CC0).
