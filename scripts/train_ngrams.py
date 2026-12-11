#!/usr/bin/env python3
"""
Train character n-gram log-odds weights for romanized author names in four classes:
Japanese (JP), Chinese (CN), Korean (KR), and everything else (OTHER). The OTHER class is
what lets the classifier say that a name such as "Yann LeCun" is not East Asian at all.
Emits a compile-time Rust slice:
    pub static NGRAM_WEIGHTS: &[(&str, [f32; 4])] = &[ ... ];

Usage:
  1) Fetch training names from Wikidata SPARQL (Japan, China, Taiwan, Hong Kong, South
     Korea, and a spread of other countries):
       python3 scripts/train_ngrams.py --fetch-wikidata --out-rs data/ngram_weights.rs

  2) Or train from a local CSV file with columns `name,origin` (`JP`, `CN`, `KR`, `OTHER`):
       python3 scripts/train_ngrams.py --input authors.csv --out-rs data/ngram_weights.rs

  3) Build up a large CSV over several runs, with no duplicate rows, and train from all of it:
       python3 scripts/train_ngrams.py --fetch-wikidata --pages 5 --csv data/names.csv
       python3 scripts/train_ngrams.py --fetch-wikidata --pages 5 --start-page 5 --csv data/names.csv
     Each run adds the names it fetched to the CSV; `--csv` alone trains from it offline.
     `--only OTHER` fetches just one class.

  4) Keep a tenth of the names out of training, to measure the classifier on names it has
     not seen (`cargo run --release --example eval -- data/holdout.csv`):
       python3 scripts/train_ngrams.py --csv data/names.csv --holdout-csv data/holdout.csv
"""

import argparse
import csv
import math
import os
import re
import time
import zlib
from collections import Counter
from typing import Dict, Iterable, List, Tuple

try:
    import requests  # only needed to fetch from Wikidata
except ImportError:
    requests = None

WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"

CLASSES = ("JP", "CN", "KR", "OTHER")

# Countries of citizenship fetched for each class: (label, Wikidata id, share of --limit).
SOURCES: Dict[str, List[Tuple[str, str, float]]] = {
    "JP": [("Japan", "Q17", 1.0)],
    "CN": [
        ("Mainland China", "Q148", 0.5),
        ("Taiwan", "Q865", 0.5),
        ("Hong Kong", "Q8646", 0.5),
        # Hokkien, Teochew and Hakka romanizations ("Lim Boon Keng"), which the three
        # above hardly have and which otherwise look Korean. See HAN_NAME_FILTER.
        ("Singapore (Chinese names)", "Q334", 0.5),
        ("Malaysia (Chinese names)", "Q833", 0.5),
    ],
    "KR": [("South Korea", "Q884", 1.0)],
    # Not East Asian. A spread of languages, so that no one of them stands for "other".
    "OTHER": [
        ("United States", "Q30", 0.25),
        ("United Kingdom", "Q145", 0.25),
        ("France", "Q142", 0.25),
        ("Germany", "Q183", 0.25),
        ("Italy", "Q38", 0.25),
        ("Spain", "Q29", 0.25),
        ("Netherlands", "Q55", 0.25),
        ("Sweden", "Q34", 0.25),
        ("Poland", "Q36", 0.25),
        ("Russia", "Q159", 0.25),
        ("Brazil", "Q155", 0.25),
        ("India", "Q668", 0.25),
        ("Turkey", "Q43", 0.25),
        ("Nigeria", "Q1033", 0.25),
        ("Vietnam", "Q881", 0.25),
    ],
}

ALIASES = {"JAPANESE": "JP", "CHINESE": "CN", "KOREAN": "KR"}

# Countries where only some citizens have Chinese names: keep a person only if their
# Chinese label is two or three Han characters, the shape of a Chinese name. Names of
# other origins are written out longer in Chinese. A few still slip through.
HAN_NAME_COUNTRIES = {"Q334", "Q833"}
HAN_NAME_FILTER = """
  ?person rdfs:label ?zh .
  FILTER(LANG(?zh) = "zh")
  FILTER(REGEX(?zh, "^[\\\\u4E00-\\\\u9FFF]{2,3}$"))"""

SPARQL_TEMPLATE = """
SELECT ?label WHERE {{
  ?person wdt:P31 wd:Q5 ;
          wdt:P27 wd:{qid} ;
          rdfs:label ?label .{extra}
  FILTER(LANG(?label) = "en")
  FILTER(REGEX(?label, "^[A-Za-z\\\\s\\\\-']+$"))
}}
LIMIT {limit}
OFFSET {offset}
"""


def fetch_wikidata_names(qid: str, limit: int = 8000, offset: int = 0) -> List[str]:
    extra = HAN_NAME_FILTER if qid in HAN_NAME_COUNTRIES else ""
    query = SPARQL_TEMPLATE.format(qid=qid, limit=limit, offset=offset, extra=extra)
    resp = requests.get(
        WIKIDATA_SPARQL_URL,
        params={"format": "json", "query": query},
        headers={
            "User-Agent": "CjkNameOriginTrainer/2.0 (https://github.com/example/cjk-name-origin)",
            "Accept": "application/sparql-results+json",
        },
        timeout=90,
    )
    resp.raise_for_status()
    data = resp.json()

    names = []
    for row in data.get("results", {}).get("bindings", []):
        val = normalize_name(row.get("label", {}).get("value", ""))
        if val and " " in val:
            names.append(val)
    return names


def fetch_wikidata_pages(
    label: str, qid: str, limit: int, pages: int, start_page: int = 0
) -> List[str]:
    """
    Fetch up to `pages` consecutive pages of `limit` rows, from `start_page`. Wikidata ends a query after 60
    seconds, which deep pages sometimes hit: a page that fails is retried once and then
    skipped, so one bad page does not lose the others.
    """
    names: List[str] = []
    for page in range(start_page, start_page + pages):
        offset = page * limit
        print(f"Fetching {label} names ({qid}), rows {offset}-{offset + limit - 1}...")
        for attempt in (1, 2):
            try:
                rows = fetch_wikidata_names(qid, limit=limit, offset=offset)
            except requests.RequestException as error:
                print(f"  attempt {attempt} failed: {error}")
                time.sleep(5)
                continue
            names.extend(rows)
            if not rows:
                return names  # past the last row
            break
    return names


def normalize_name(name: str) -> str:
    """Trim and collapse whitespace, so the same name is always written the same way."""
    return " ".join(name.split())


def dedupe(names: Iterable[str]) -> List[str]:
    """Distinct names, compared without regard to case, in their first-seen spelling."""
    seen = set()
    out = []
    for name in names:
        name = normalize_name(name)
        key = name.casefold()
        if name and key not in seen:
            seen.add(key)
            out.append(name)
    return out


def write_csv(path: str, names: Dict[str, List[str]]) -> None:
    """Write `name,origin` rows sorted by origin then name. Replaces the file atomically."""
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["name", "origin"])
        for origin in sorted(names):
            for name in sorted(names[origin], key=lambda n: (n.casefold(), n)):
                writer.writerow([name, origin])
    os.replace(tmp, path)


def is_holdout(name: str) -> bool:
    """A fixed tenth of all names, chosen by a hash of the name so it never changes."""
    return zlib.crc32(name.casefold().encode("utf-8")) % 10 == 0


def tokenize(full_name: str) -> List[str]:
    raw_tokens = re.split(r"[\s\-]+", full_name.strip())
    out = []
    for tok in raw_tokens:
        clean = re.sub(r"[^A-Za-z]", "", tok).lower()
        if len(clean) >= 2:
            out.append(clean)
    return out


def extract_ngrams(token: str, min_n: int = 2, max_n: int = 4) -> List[str]:
    padded = f"^{token}$"
    grams = []
    for n in range(min_n, max_n + 1):
        if len(padded) >= n:
            for i in range(len(padded) - n + 1):
                grams.append(padded[i : i + n])
    return grams


def train_weights(
    names: Dict[str, List[str]],
    alpha: float = 1.0,
    min_count: int = 5,
    top_k: int = 8000,
    scale: float = 0.45,
) -> List[Tuple[str, Tuple[float, ...]]]:
    """
    Computes one-vs-rest smoothed log-odds for each class:
      w_c = max(0, ln(P(ng | c) / geometric mean of P(ng | each other class))) * scale
    Positive-only clamping ensures each n-gram boosts only the class(es) where
    it is genuinely over-represented, avoiding double-penalizing neutral tokens.
    """
    counts: Dict[str, Counter] = {c: Counter() for c in CLASSES}
    for label in CLASSES:
        for name in names[label]:
            for tok in tokenize(name):
                counts[label].update(extract_ngrams(tok))

    all_grams = set().union(*(counts[c] for c in CLASSES))
    vocab = {ng for ng in all_grams if sum(counts[c][ng] for c in CLASSES) >= min_count}

    totals = {
        c: sum(counts[c][ng] for ng in vocab) + alpha * len(vocab) for c in CLASSES
    }

    scored: List[Tuple[str, Tuple[float, ...], float]] = []
    for ng in sorted(vocab):  # a fixed order, so that equal weights always rank the same
        logp = {c: math.log((counts[c][ng] + alpha) / totals[c]) for c in CLASSES}
        weights = tuple(
            max(0.0, logp[c] - sum(logp[o] for o in CLASSES if o != c) / (len(CLASSES) - 1))
            * scale
            for c in CLASSES
        )
        peak = max(weights)
        if peak > 0.05:
            scored.append((ng, weights, peak))

    # Keep the top_k most informative n-grams for each class by its own weight, so that no
    # class is crowded out of the table, then sort by key.
    keep = set()
    for index in range(len(CLASSES)):
        ranked = sorted(scored, key=lambda item: (-item[1][index], item[0]))
        keep.update(ng for ng, weights, _ in ranked[: top_k // len(CLASSES)] if weights[index] > 0.05)
    top_ngrams = [(ng, weights) for ng, weights, _ in scored if ng in keep]
    top_ngrams.sort(key=lambda item: item[0])
    return top_ngrams


def write_rust_table(weights: List[Tuple[str, Tuple[float, ...]]], out_path: str) -> None:
    lines = [
        "// Auto-generated by scripts/train_ngrams.py — do not edit manually.",
        "// Format: (ngram, [jp_boost, cn_boost, kr_boost, other_boost]) sorted by ngram for binary search.",
        f"pub static NGRAM_WEIGHTS: &[(&str, [f32; {len(CLASSES)}])] = &[",
    ]
    for ng, values in weights:
        lines.append(f'    ("{ng}", [{", ".join(f"{v:.4f}" for v in values)}]),')
    lines.append("];")
    lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def load_csv(path: str) -> Dict[str, List[str]]:
    names: Dict[str, List[str]] = {c: [] for c in CLASSES}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            origin = row["origin"].strip().upper()
            origin = ALIASES.get(origin, origin)
            if origin in names:
                names[origin].append(normalize_name(row["name"]))
    return names


def summary(names: Dict[str, List[str]]) -> str:
    return ", ".join(f"{len(names[c])} {c}" for c in CLASSES)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train JP / CN / KR / OTHER name character n-gram weights."
    )
    parser.add_argument(
        "--fetch-wikidata",
        action="store_true",
        help="Fetch labeled names from Wikidata SPARQL (see SOURCES)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=6000,
        help="Max records per Wikidata country query",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to CSV with columns: name,origin (JP, CN, KR, or OTHER)",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=1,
        help="Pages of --limit rows to fetch per Wikidata country query",
    )
    parser.add_argument(
        "--start-page",
        type=int,
        default=0,
        help="First page to fetch; a later run can continue where an earlier one stopped",
    )
    parser.add_argument(
        "--only",
        action="append",
        choices=CLASSES,
        help="Fetch only this class from Wikidata (repeatable); default all",
    )
    parser.add_argument(
        "--holdout-csv",
        type=str,
        help="Leave a fixed tenth of the names out of training and write them here",
    )
    parser.add_argument(
        "--csv",
        type=str,
        help="CSV (name,origin) to build up: its names are loaded, the fetched names "
        "are added, and it is rewritten with no duplicate rows",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8000,
        help="Number of top n-grams to export",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=0.45,
        help="Weight multiplier relative to phonotactic rules",
    )
    parser.add_argument(
        "--out-rs",
        type=str,
        default="data/ngram_weights.rs",
        help="Output Rust file path",
    )
    args = parser.parse_args()

    names: Dict[str, List[str]] = {c: [] for c in CLASSES}

    if args.csv and os.path.exists(args.csv):
        loaded = load_csv(args.csv)
        print(f"{args.csv} has {summary(loaded)} names.")
        for c in CLASSES:
            names[c].extend(loaded[c])

    if args.fetch_wikidata:
        if requests is None:
            raise SystemExit("--fetch-wikidata needs the requests package: pip install requests")
        for c in args.only or CLASSES:
            for label, qid, share in SOURCES[c]:
                limit = max(1500, int(args.limit * share))
                names[c].extend(
                    fetch_wikidata_pages(label, qid, limit, args.pages, args.start_page)
                )

    if args.input:
        loaded = load_csv(args.input)
        for c in CLASSES:
            names[c].extend(loaded[c])

    names = {c: dedupe(names[c]) for c in CLASSES}

    if args.csv and any(names.values()):
        write_csv(args.csv, names)
        print(f"Wrote {sum(len(v) for v in names.values())} rows to {args.csv}.")

    missing = [c for c in CLASSES if not names[c]]
    if missing:
        raise SystemExit(
            "Provide --fetch-wikidata, --csv and/or --input <csv> with examples of every "
            f"class; none for {', '.join(missing)}."
        )

    print(f"Loaded {summary(names)} names.")
    if args.holdout_csv:
        held = {c: [n for n in names[c] if is_holdout(n)] for c in CLASSES}
        names = {c: [n for n in names[c] if not is_holdout(n)] for c in CLASSES}
        write_csv(args.holdout_csv, held)
        print(f"Held out {summary(held)} names in {args.holdout_csv}; training on the rest.")

    weights = train_weights(names, top_k=args.top_k, scale=args.scale)
    write_rust_table(weights, args.out_rs)
    print(f"Wrote {len(weights)} n-gram weights to {args.out_rs}.")


if __name__ == "__main__":
    main()
