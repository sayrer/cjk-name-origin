//! Zero-dependency classifier for inferring whether a romanized East Asian author name
//! is Japanese, Chinese (Mainland Pinyin, Cantonese, Wade-Giles, Taiwanese, Hokkien),
//! Korean, or Ambiguous. A name that looks like none of the three ("Yann LeCun") is
//! Ambiguous too: the n-gram table carries a fourth weight for names that are not East
//! Asian, and when that weight wins, no origin is claimed.

include!(concat!(env!("OUT_DIR"), "/generated_ngram_weights.rs"));

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    Japanese,
    Chinese,
    Korean,
    Ambiguous,
}

fn phonotactic_score(raw_token: &str) -> (i32, i32, i32) {
    let mut jp_score = 0;
    let mut cn_score = 0;
    let mut kr_score = 0;

    if raw_token.contains('\'') || raw_token.contains('’') {
        cn_score += 5;
    }

    let token: String = raw_token
        .chars()
        .filter(|c| c.is_ascii_alphabetic())
        .map(|c| c.to_ascii_lowercase())
        .collect();

    if token.is_empty() {
        return (0, 0, 0);
    }

    let jp_markers = [
        "tsu", "shi", "chi", "fu", "zu", "ryo", "ryu", "rya", "kyo", "kyu", "kya",
        "gyo", "gyu", "gya", "sho", "shu", "sha", "cho", "chu", "cha", "hyo", "hyu",
        "hya", "myo", "myu", "mya", "nyo", "nyu", "nya", "byo", "byu", "bya", "pyo",
        "pyu", "pya", "kk", "tt", "pp", "ss", "aa", "ii", "uu", "ee", "oo",
    ];
    for m in jp_markers {
        if token.contains(m) {
            jp_score += 3;
        }
    }

    let wade_giles_ch = ["chou", "chiang", "chien", "chiu", "chiao", "chuan", "chueh", "chung"];
    for wg in wade_giles_ch {
        if token == wg {
            jp_score -= 3;
            cn_score += 4;
        }
    }

    if matches!(token.as_str(), "cho" | "choi" | "ryu") {
        jp_score -= 3;
        kr_score += 4;
    }

    let kr_vowels = ["eo", "eu", "ae", "oe", "ui", "oo"];
    for kv in kr_vowels {
        if token.contains(kv) {
            if kv == "oo"
                && !matches!(
                    token.as_str(),
                    "yoon" | "joon" | "hoon" | "soon" | "moon" | "woon" | "soo" | "woo"
                )
            {
                continue;
            }
            if kv == "oo" {
                jp_score -= 3;
            }
            kr_score += 4;
        }
    }

    let kr_tokens = [
        "park", "kim", "choi", "jung", "jeong", "kang", "yoon", "yun", "jang",
        "seo", "kwon", "hwang", "ahn", "ryu", "jeon", "gwak", "baek", "heo",
        "byun", "noh", "shim", "ha", "nam", "ko", "koo", "kown", "sung", "seok",
        "hyun", "hyeon", "joon", "jun", "hoon", "min", "ji", "soo", "seung",
        "kyung", "gyeong", "young", "yeong", "jin", "wook", "sub", "seop", "sik",
    ];
    if kr_tokens.contains(&token.as_str()) {
        kr_score += 3;
    }

    let cn_prefixes = ["zh", "q", "x", "hs", "kw", "gw", "ng", "ts", "tz"];
    for p in cn_prefixes {
        if token.starts_with(p) {
            if p == "ts" && token.starts_with("tsu") {
                continue;
            }
            cn_score += 3;
        }
    }

    let cn_suffixes = [
        "ng", "ang", "eng", "ing", "ong", "ung", "iao", "uai", "uan", "uang", "iong",
        "ien", "ueh", "ieh", "ou", "iu", "eung", "euk", "oey", "eoi", "au",
        "am", "im", "om", "um", "ap", "ip", "op", "up", "at", "et", "it", "ot", "ut",
        "ak", "ek", "ik", "ok", "uk", "oh", "eh",
    ];
    for s in cn_suffixes {
        if token.ends_with(s) && token.len() > s.len() {
            cn_score += 3;
        }
    }

    let cn_surnames = [
        "wong", "chan", "cheung", "leung", "kwok", "yip", "ip", "lam", "tam",
        "tsang", "fok", "mok", "lau", "chow", "poon", "tang", "fung", "so", "lo",
        "tsai", "hsu", "hsiao", "hsieh", "chou", "chiang", "kuo", "lin", "chen",
        "chang", "huang", "wu", "liu", "yang", "chao", "chu", "sun", "ma", "hu",
        "lim", "tan", "ong", "goh", "koh", "teo", "neo", "chua", "sim", "wee", "yeo",
        "wang", "zhang", "li", "zhao", "zhou", "xu", "zhu", "guo", "he", "gao",
    ];
    if cn_surnames.contains(&token.as_str()) {
        cn_score += 3;
    }

    if is_valid_japanese_mora_sequence(&token) {
        jp_score += 2;
    } else {
        cn_score += 1;
        kr_score += 1;
    }

    (jp_score, cn_score, kr_score)
}

fn is_valid_japanese_mora_sequence(s: &str) -> bool {
    let vowels = ['a', 'i', 'u', 'e', 'o'];
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        if vowels.contains(&c) {
            i += 1;
            continue;
        }
        if c == 'n'
            && (i + 1 == chars.len() || (!vowels.contains(&chars[i + 1]) && chars[i + 1] != 'y'))
        {
            i += 1;
            continue;
        }
        if i + 1 < chars.len() && (chars[i + 1] == c || (c == 't' && chars[i + 1] == 'c')) {
            i += 1;
            continue;
        }
        i += 1;
        if i < chars.len() && matches!(chars[i], 'h' | 's' | 'y') {
            i += 1;
        }
        if i < chars.len() && vowels.contains(&chars[i]) {
            i += 1;
        } else {
            return false;
        }
    }
    true
}

/// One n-gram's weights: Japanese, Chinese, Korean, and not East Asian.
pub type NgramWeights = [f32; 4];

/// How much the "not East Asian" n-gram weights count against the three origins, whose
/// scores also include the phonotactic rules. Chosen on held-out names (`examples/eval.rs`):
/// higher catches more names that are not East Asian, and turns more that are into
/// Ambiguous.
const DEFAULT_OTHER_SCALE: f32 = 2.0;

/// Zero-allocation classifier backed by a compile-time sorted slice of
/// `(ngram, [jp_weight, cn_weight, kr_weight, other_weight])`.
#[derive(Debug, Clone, Copy)]
pub struct NameOriginClassifier<'a> {
    ngram_weights: &'a [(&'a str, NgramWeights)],
    min_margin: f32,
    other_scale: f32,
}

impl Default for NameOriginClassifier<'static> {
    fn default() -> Self {
        Self::new()
    }
}

impl NameOriginClassifier<'static> {
    /// Creates a classifier using the compile-time embedded `NGRAM_WEIGHTS`.
    pub const fn new() -> Self {
        Self {
            ngram_weights: NGRAM_WEIGHTS,
            min_margin: 1.5,
            other_scale: DEFAULT_OTHER_SCALE,
        }
    }
}

impl<'a> NameOriginClassifier<'a> {
    /// Creates a classifier with a custom sorted n-gram weight table.
    pub const fn with_weights(ngram_weights: &'a [(&'a str, NgramWeights)]) -> Self {
        Self {
            ngram_weights,
            min_margin: 1.5,
            other_scale: DEFAULT_OTHER_SCALE,
        }
    }

    /// Scales the "not East Asian" weights. `0.0` turns that check off, so every name is
    /// judged only as Japanese, Chinese or Korean.
    pub const fn with_other_scale(mut self, other_scale: f32) -> Self {
        self.other_scale = other_scale;
        self
    }

    pub const fn with_min_margin(mut self, min_margin: f32) -> Self {
        self.min_margin = min_margin;
        self
    }

    #[inline]
    fn lookup_ngram(&self, ng: &str) -> Option<NgramWeights> {
        self.ngram_weights
            .binary_search_by_key(&ng, |&(k, _)| k)
            .ok()
            .map(|idx| self.ngram_weights[idx].1)
    }

    pub fn classify(&self, full_name: &str) -> (Origin, f32) {
        let tokens: Vec<&str> = full_name
            .split(|c: char| c.is_whitespace() || c == '-')
            .filter(|t| t.chars().any(|c| c.is_ascii_alphabetic()))
            .collect();

        if tokens.is_empty() {
            return (Origin::Ambiguous, 0.0);
        }

        let mut jp = 0.0f32;
        let mut cn = 0.0f32;
        let mut kr = 0.0f32;
        let mut other = 0.0f32;

        for token in &tokens {
            let (j, c, k) = phonotactic_score(token);
            jp += j as f32;
            cn += c as f32;
            kr += k as f32;

            if !self.ngram_weights.is_empty() {
                let clean: String = token
                    .chars()
                    .filter(|ch| ch.is_ascii_alphabetic())
                    .map(|ch| ch.to_ascii_lowercase())
                    .collect();
                let padded = format!("^{}$", clean);
                let chars: Vec<char> = padded.chars().collect();
                for n in 2..=4 {
                    if chars.len() >= n {
                        for win in chars.windows(n) {
                            let ng: String = win.iter().collect();
                            if let Some([wj, wc, wk, wo]) = self.lookup_ngram(&ng) {
                                jp += wj;
                                cn += wc;
                                kr += wk;
                                other += wo;
                            }
                        }
                    }
                }
            }
        }

        let mut scores = [
            (Origin::Japanese, jp),
            (Origin::Chinese, cn),
            (Origin::Korean, kr),
        ];
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        // Not East Asian: the name's n-grams point away from all three origins more
        // strongly than everything pointing at the best of them.
        let other = other * self.other_scale;
        if other > scores[0].1 {
            return (Origin::Ambiguous, other - scores[0].1);
        }

        let margin = scores[0].1 - scores[1].1;
        if margin >= self.min_margin {
            (scores[0].0, margin)
        } else {
            (Origin::Ambiguous, margin)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_edge_cases() {
        let clf = NameOriginClassifier::new();

        let cases: &[(&str, Origin, &str)] = &[
            ("Kazuho Oku", Origin::Japanese, "Classic 3+2 mora Hepburn"),
            ("Tatsuhiro Tsujikawa", Origin::Japanese, "Geminate/tsu morae"),
            ("Yukihiro Matsumoto", Origin::Japanese, "Long CV name"),
            ("Kenichi Koyama", Origin::Japanese, "Moraic 'n' before vowel/y"),
            ("Ryoji Noyori", Origin::Japanese, "Palatalized 'ryo' + 'yo'"),
            ("Satoshi Nakamoto", Origin::Japanese, "'shi' + 4-mora surname"),
            ("Shunichi Amari", Origin::Japanese, "'shu' + 'chi'"),
            ("Hattori Hanzo", Origin::Japanese, "Geminate 'tt' + 'zo'"),
            ("Wei Zhang", Origin::Chinese, "Standard Pinyin 'zh' + '-ng'"),
            ("Xiaoming Wang", Origin::Chinese, "Initial 'x-' + '-ng'"),
            ("Qian Xue-Sen", Origin::Chinese, "Initial 'q-' + 'x-'"),
            ("Zhi-Hao Zhou", Origin::Chinese, "Hyphenated Pinyin"),
            ("Fei-Fei Li", Origin::Chinese, "Reduplicated given name"),
            ("Yann LeCun", Origin::Ambiguous, "Non-CJK control check"),
            ("Wing-Yee Wong", Origin::Chinese, "Cantonese '-ng' + 'Wong'"),
            ("Ka-Shing Li", Origin::Chinese, "Cantonese hyphenated given name"),
            ("Ho-Ming Kwok", Origin::Chinese, "Cantonese 'kw-' + '-ok' stop"),
            ("Cheuk-Yin Cheung", Origin::Chinese, "Cantonese '-euk' + '-eung'"),
            ("Yip Man", Origin::Chinese, "Cantonese '-ip' stop"),
            ("Tsz-Kit Chan", Origin::Chinese, "Cantonese 'ts-' + '-it' stop"),
            ("Ing-wen Tsai", Origin::Chinese, "Taiwanese '-ng' + 'Tsai'"),
            ("Ch'ien-Shiung Wu", Origin::Chinese, "Wade-Giles apostrophe + 'ch-'"),
            ("Hsiao-Ching Chou", Origin::Chinese, "Wade-Giles 'hs-' + 'Chou'"),
            ("Kuo-Hua Hsieh", Origin::Chinese, "Taiwanese 'Kuo' + 'Hsieh'"),
            ("Tzong-Hsiang Lin", Origin::Chinese, "Wade-Giles 'tz-' + 'hs-'"),
            ("Kuan-Yew Lee", Origin::Chinese, "Hokkien 'Kuan' + shared 'Lee'"),
            ("Goh Chok Tong", Origin::Chinese, "Hokkien '-oh' + '-ok' + '-ong'"),
            ("Lim Boon Keng", Origin::Chinese, "Hokkien '-im' + '-eng'"),
            ("Jisoo Park", Origin::Korean, "Korean 'oo' + 'Park'"),
            ("Seung-Hoon Lee", Origin::Korean, "Korean 'eu'/'oo' + shared 'Lee'"),
            ("Hyun-Jin Ryu", Origin::Korean, "Korean 'Ryu' trap (not Japanese)"),
            ("Sung-Min Kim", Origin::Korean, "Korean 'Kim' + 'Min'"),
            ("Jae-Won Choi", Origin::Korean, "Korean 'ae' + 'Choi'"),
            ("Yeon-Seo Jung", Origin::Korean, "Korean 'eo' + 'Jung'"),
            ("Kyung-Soo Yoon", Origin::Korean, "Korean 'oo' + 'Yoon'"),
            ("Byung-Chul Han", Origin::Korean, "Korean 'Byung' + 'Han'"),
            ("Jun Li", Origin::Ambiguous, "Valid in both CN ('Li Jun') and JP/KR"),
            ("Ren Lin", Origin::Chinese, "Short Pinyin syllables + surname 'Lin'"),
            ("Mei Jin", Origin::Ambiguous, "Shared across JP/CN/KR"),
            ("Kenji Lee", Origin::Ambiguous, "Mixed JP given + KR/CN surname"),
        ];

        let mut passed = 0;
        let mut failures = Vec::new();

        for (name, expected, note) in cases {
            let (got, margin) = clf.classify(name);
            if got == *expected {
                passed += 1;
            } else {
                failures.push(format!(
                    "FAIL: {name:<22} expected {expected:?}, got {got:?} (margin: {margin:.2}) [{note}]"
                ));
            }
        }

        for f in &failures {
            eprintln!("{f}");
        }
        println!("Passed {passed}/{} cases", cases.len());
        assert!(failures.is_empty(), "{} edge cases failed", failures.len());
    }

    #[test]
    fn names_that_are_not_east_asian_are_ambiguous() {
        let clf = NameOriginClassifier::new();
        for name in [
            "Yann LeCun",
            "Geoffrey Hinton",
            "Martin Thomson",
            "Julian Reschke",
            "Paul Hoffman",
            "Maria Garcia",
        ] {
            let (origin, _) = clf.classify(name);
            assert_eq!(origin, Origin::Ambiguous, "{name}");
        }
    }

    #[test]
    fn other_weight_overrides_an_origin() {
        static CUSTOM: &[(&str, NgramWeights)] = &[("^kaz", [0.0, 0.0, 0.0, 20.0])];
        let (origin, _) = NameOriginClassifier::with_weights(CUSTOM).classify("Kazuho Oku");
        assert_eq!(origin, Origin::Ambiguous);
        // Scaled to nothing, the check is off and the phonotactic rules decide.
        let (origin, _) = NameOriginClassifier::with_weights(CUSTOM)
            .with_other_scale(0.0)
            .classify("Kazuho Oku");
        assert_eq!(origin, Origin::Japanese);
    }

    #[test]
    fn custom_weights_work() {
        // Sorted lexicographically for binary search
        static CUSTOM: &[(&str, NgramWeights)] = &[
            ("^jun$", [0.0, 2.5, 0.0, 0.0]),
            ("^li$", [0.0, 2.5, 0.0, 0.0]),
        ];
        let clf = NameOriginClassifier::with_weights(CUSTOM);
        let (origin, _) = clf.classify("Jun Li");
        assert_eq!(origin, Origin::Chinese);
    }
}
