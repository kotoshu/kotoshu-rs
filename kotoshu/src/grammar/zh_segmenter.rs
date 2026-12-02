//! Chinese word segmentation for the CJK grammar lane — the Rust twin
//! of the gem's `Kotoshu::Grammar::ZhSegmenter`, a port of jieba's
//! DAG + max-prob-path cut (HMM=False path), fixture-frozen against
//! jieba 0.42.1 output. GECToR labels are word-semantics, so
//! segmentation precedes tagging.

use std::collections::HashMap;

use super::byte_bpe::is_ascii_space;

pub struct ZhSegmenter {
    freq: HashMap<String, i64>,
    log_total: f64,
}

fn is_han(c: char) -> bool {
    ('\u{4E00}'..='\u{9FD5}').contains(&c)
}

#[derive(Debug)]
pub struct ZhSegmenterError(pub String);

impl std::fmt::Display for ZhSegmenterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ZhSegmenterError {}

impl ZhSegmenter {
    /// `dict_path`: "word freq" lines (jieba dict.txt, POS-stripped).
    pub fn from_path(dict_path: &str) -> Result<Self, ZhSegmenterError> {
        let bytes = std::fs::read(dict_path)
            .map_err(|e| ZhSegmenterError(format!("read {dict_path}: {e}")))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ZhSegmenterError> {
        let text = std::str::from_utf8(bytes)
            .map_err(|e| ZhSegmenterError(format!("dict not utf-8: {e}")))?;
        let mut freq: HashMap<String, i64> = HashMap::new();
        let mut total: i64 = 0;
        for line in text.lines() {
            let mut parts = line.split(' ').filter(|p| !p.is_empty());
            let (Some(word), Some(f)) = (parts.next(), parts.next()) else {
                continue;
            };
            let Ok(f) = f.parse::<i64>() else {
                continue;
            };
            if f <= 0 {
                continue;
            }
            freq.insert(word.to_owned(), f);
            total += f;
        }
        // prefix marks with freq 0 — jieba's trie containment check
        let keys: Vec<String> = freq.keys().cloned().collect();
        for w in keys {
            let chars: Vec<char> = w.chars().collect();
            for l in 1..chars.len() {
                let pre: String = chars[..l].iter().collect();
                freq.entry(pre).or_insert(0);
            }
        }
        if total <= 0 {
            return Err(ZhSegmenterError("empty or invalid dictionary".to_owned()));
        }
        Ok(Self {
            freq,
            log_total: (total as f64).ln(),
        })
    }

    /// Han segments plus per-character punctuation; whitespace runs are
    /// dropped.
    pub fn segment(&self, text: &str) -> Vec<String> {
        let mut tokens = Vec::new();
        for run in runs(text) {
            let first = run.chars().next().expect("non-empty run");
            if is_han(first) {
                tokens.extend(self.cut_han(&run));
            } else if !is_ascii_space(first) {
                tokens.extend(run.chars().map(String::from));
            }
        }
        tokens
    }

    fn cut_han(&self, run: &str) -> Vec<String> {
        let chars: Vec<char> = run.chars().collect();
        let dag = self.build_dag(&chars);
        let route = self.calc_route(&chars, &dag);
        let mut out = Vec::new();
        let mut buf = String::new();
        let n = chars.len();
        let mut x = 0usize;
        while x < n {
            let y = route[x].1 + 1;
            let word: String = chars[x..y].iter().collect();
            if y - x == 1 {
                buf.push_str(&word);
                x = y;
            } else {
                self.flush_buf(&buf, &mut out);
                buf.clear();
                out.push(word);
                x = y;
            }
        }
        self.flush_buf(&buf, &mut out);
        out
    }

    /// Single-char buffers and known multi-char buffers stay whole;
    /// unknown multi-char buffers yield per-character (jieba's finalseg
    /// HMM path is pending — never fires on the frozen fixtures).
    fn flush_buf(&self, buf: &str, out: &mut Vec<String>) {
        if buf.is_empty() {
            return;
        }
        let char_count = buf.chars().count();
        if char_count == 1 || self.freq.contains_key(buf) {
            out.push(buf.to_owned());
        } else {
            out.extend(buf.chars().map(String::from));
        }
    }

    fn build_dag(&self, s: &[char]) -> HashMap<usize, Vec<usize>> {
        let mut dag = HashMap::new();
        let n = s.len();
        for k in 0..n {
            let mut list = Vec::new();
            let mut i = k;
            // fragments extend one char at a time while the trie
            // contains them (Ruby's inclusive s[k..i] semantics)
            let mut frag = String::new();
            while i < n {
                frag.push(s[i]);
                if !self.freq.contains_key(&frag) {
                    break;
                }
                if self.freq[&frag] > 0 {
                    list.push(i);
                }
                i += 1;
            }
            if list.is_empty() {
                list.push(k);
            }
            dag.insert(k, list);
        }
        dag
    }

    fn calc_route(&self, s: &[char], dag: &HashMap<usize, Vec<usize>>) -> Vec<(f64, usize)> {
        let n = s.len();
        let mut route = vec![(0.0, 0usize); n + 1];
        for x in (0..n).rev() {
            let mut best: Option<(f64, usize)> = None;
            for &y in &dag[&x] {
                let word: String = s[x..=y].iter().collect();
                let f = self.freq.get(&word).copied().unwrap_or(1);
                let score = (f.max(1) as f64).ln() - self.log_total + route[y + 1].0;
                if best.is_none() || score > best.expect("checked above").0 {
                    best = Some((score, y));
                }
            }
            route[x] = best.expect("dag[x] is never empty");
        }
        route
    }
}

/// jieba's scan split: Han runs, non-space non-Han runs, whitespace runs
/// (Ruby regex `\s` — ASCII whitespace only).
fn runs(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    #[derive(Clone, Copy, PartialEq)]
    enum Class {
        Han,
        Space,
        Other,
    }
    let class = |c: char| {
        if is_han(c) {
            Class::Han
        } else if is_ascii_space(c) {
            Class::Space
        } else {
            Class::Other
        }
    };
    let mut current: Option<(Class, String)> = None;
    for c in text.chars() {
        let cc = class(c);
        match &mut current {
            Some((cls, buf)) if *cls == cc => buf.push(c),
            Some((_, buf)) => {
                out.push(std::mem::take(buf));
                current = Some((cc, String::from(c)));
            }
            None => current = Some((cc, String::from(c))),
        }
    }
    if let Some((_, buf)) = current {
        out.push(buf);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_dict() -> ZhSegmenter {
        // 今天天气 很 好 我们 一起 去 公园 散步 (with compound prefixes)
        let dict = "今天 100\n天气 90\n今天天气 80\n很 200\n好 300\n我们 150\n一起 120\n去 400\n公园 110\n散步 100\n";
        ZhSegmenter::from_bytes(dict.as_bytes()).unwrap()
    }

    #[test]
    fn splits_known_compounds_and_keeps_punctuation() {
        let seg = tiny_dict();
        assert_eq!(
            seg.segment("今天天气很好。"),
            vec!["今天天气", "很", "好", "。"]
        );
    }

    #[test]
    fn segmentation_precedes_the_model_path() {
        let seg = tiny_dict();
        assert_eq!(
            seg.segment("我们一起去公园散步。"),
            vec!["我们", "一起", "去", "公园", "散步", "。"]
        );
    }

    #[test]
    fn whitespace_is_dropped_and_latin_is_per_char() {
        let seg = tiny_dict();
        assert_eq!(seg.segment("好 ABC 好"), vec!["好", "A", "B", "C", "好"]);
    }

    #[test]
    fn unknown_multi_char_buffers_yield_per_char() {
        let seg = tiny_dict();
        // "天很" as a buffer: no entry, not single-char → per-char
        assert_eq!(seg.segment("天很"), vec!["天", "很"]);
    }
}
