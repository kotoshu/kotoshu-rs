//! The sentence-level checker: segment text, tokenize with offsets,
//! tag, run every rule, emit character-span errors — then, in the
//! hybrid configuration, the neural tagger's detections as the
//! residual pass behind the rules. Rust twin of
//! Kotoshu::Grammar::Checker.

use std::collections::HashSet;

use super::pattern_rule::{MatcherKind, PatternRule};
use super::pos_tagger::{Pos, tag, tokenize_with_offsets};

/// The neural residual surface the hybrid checker consumes. Detection
/// failures surface as no findings (the crate's rerank precedent) —
/// the rules' verdict still stands.
pub trait NeuralDetector {
    fn detect(&self, words: &[&str]) -> Vec<(usize, String)>;
    fn message_for(&self, label: &str) -> String;
    fn fix_for(&self, label: &str, word: &str) -> Vec<String>;
}

#[derive(Debug, Clone, PartialEq)]
pub struct TokenView {
    pub word: String,
    pub pos: Pos,
    pub start_offset: usize,
    pub end_offset: usize,
    pub index: usize,
}

/// The `kind` default for deserialization (serde references it by
/// path once a Deserialize derive exists).
#[allow(dead_code)]
fn default_kind() -> String {
    "rule".to_owned()
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct GrammarError {
    pub rule_id: String,
    #[serde(default = "default_kind")]
    pub kind: String,
    pub start_offset: usize,
    pub end_offset: usize,
    pub message: String,
    pub suggestions: Vec<String>,
}

pub struct Checker {
    pub rules: Vec<PatternRule>,
    /// The neural closed-class detector — the residual pass behind the
    /// rules (the hybrid architecture).
    pub tagger: Option<Box<dyn NeuralDetector>>,
    /// A token the dictionary does not know is likely a name or a
    /// typo — L1's job, not grammar's. Gracefully permissive: without
    /// a dictionary nothing is masked.
    pub mask_unknown: bool,
    pub dictionary: Option<crate::dict::Dictionary>,
}

fn sentence_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let bytes = text.as_bytes();
    let mut start = 0;
    for (i, b) in bytes.iter().enumerate() {
        if *b == b'.' || *b == b'!' || *b == b'?' {
            spans.push((start, i + 1));
            start = i + 1;
        }
    }
    if start < text.len() {
        spans.push((start, text.len()));
    }
    spans
}

impl Checker {
    pub fn new(rules: Vec<PatternRule>) -> Checker {
        Checker {
            rules,
            tagger: None,
            mask_unknown: true,
            dictionary: None,
        }
    }

    /// The hybrid configuration: rules + the neural residual.
    pub fn with_tagger(
        rules: Vec<PatternRule>,
        tagger: Box<dyn NeuralDetector>,
        dictionary: Option<crate::dict::Dictionary>,
    ) -> Checker {
        Checker {
            rules,
            tagger: Some(tagger),
            mask_unknown: true,
            dictionary,
        }
    }

    /// True when the dictionary knows the word; permissive without one.
    pub fn known_word(&self, word: &str) -> bool {
        match &self.dictionary {
            None => true,
            Some(dict) => dict.correct(word),
        }
    }

    pub fn check(&self, text: &str) -> Vec<GrammarError> {
        let mut errors = Vec::new();
        for (s, e) in sentence_spans(text) {
            let sentence = &text[s..e];
            let words = tokenize_with_offsets(sentence, s);
            if words.is_empty() {
                continue;
            }
            let mut tokens: Vec<TokenView> = Vec::with_capacity(words.len());
            let poses = tag(&words.iter().map(|(w, _, _)| w.clone()).collect::<Vec<_>>());
            for (i, ((word, start, end), pos)) in words.iter().zip(poses).enumerate() {
                tokens.push(TokenView {
                    word: word.clone(),
                    pos,
                    start_offset: *start,
                    end_offset: *end,
                    index: i,
                });
            }
            let mut covered: HashSet<usize> = HashSet::new();
            for rule in &self.rules {
                if !rule.enabled {
                    continue;
                }
                if let MatcherKind::PosSequence = rule.matcher {
                    for (start_index, end_index) in seq_match_spans(rule, &tokens) {
                        let window = &tokens[start_index..=end_index];
                        (start_index..=end_index).for_each(|i| {
                            covered.insert(i);
                        });
                        errors.push(GrammarError {
                            rule_id: rule.id.clone(),
                            kind: "rule".to_owned(),
                            start_offset: window.first().map(|t| t.start_offset).unwrap_or(s),
                            end_offset: window.last().map(|t| t.end_offset).unwrap_or(e),
                            message: rule.message.clone(),
                            suggestions: rule.render_suggestions(window),
                        });
                    }
                } else {
                    let hits = rule.word_list_hits(&tokens);
                    for (start_index, end_index) in hits {
                        let window = &tokens[start_index..=end_index];
                        (start_index..=end_index).for_each(|i| {
                            covered.insert(i);
                        });
                        errors.push(GrammarError {
                            rule_id: rule.id.clone(),
                            kind: "rule".to_owned(),
                            start_offset: window.first().map(|t| t.start_offset).unwrap_or(s),
                            end_offset: window.last().map(|t| t.end_offset).unwrap_or(e),
                            message: rule.message.clone(),
                            suggestions: rule.render_suggestions(window),
                        });
                    }
                }
            }
            let Some(tagger) = &self.tagger else {
                continue;
            };
            // The hybrid residual: the tagger catches what the rules
            // missed; fixes come from the class deterministically.
            let words: Vec<&str> = tokens.iter().map(|t| t.word.as_str()).collect();
            for (index, label) in tagger.detect(&words) {
                if covered.contains(&index) {
                    continue;
                }
                let Some(token) = tokens.get(index) else {
                    continue;
                };
                if self.mask_unknown && !self.known_word(&token.word) {
                    continue;
                }
                errors.push(GrammarError {
                    rule_id: label.clone(),
                    kind: "neural".to_owned(),
                    start_offset: token.start_offset,
                    end_offset: token.end_offset,
                    message: tagger.message_for(&label),
                    suggestions: tagger.fix_for(&label, &token.word),
                });
            }
        }
        errors
    }
}

/// WordList hits exposed for the checker (the rule method is private
/// to the matcher path).
impl PatternRule {
    pub fn word_list_hits(&self, tokens: &[TokenView]) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for parts in &self.words {
            if parts.is_empty() || tokens.len() < parts.len() {
                continue;
            }
            for start in 0..=(tokens.len() - parts.len()) {
                let window = &tokens[start..start + parts.len()];
                let hit = window.iter().zip(parts).all(|(t, p)| {
                    if self.case_sensitive_words {
                        t.word == *p
                    } else {
                        t.word.eq_ignore_ascii_case(p)
                    }
                });
                if hit {
                    out.push((start, start + parts.len() - 1));
                }
            }
        }
        out
    }
}

/// Find every match; returns (first_token_index, last_token_index).
pub fn seq_match_spans(rule: &PatternRule, tokens: &[TokenView]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if rule.pattern.is_empty() || rule.pattern.len() > 12 || tokens.is_empty() {
        return out;
    }
    for start in 0..tokens.len() {
        if let Some(consumed) = seq_match(rule, &rule.pattern, 0, start, tokens, &[])
            && !consumed.is_empty()
        {
            out.push((*consumed.first().unwrap(), *consumed.last().unwrap()));
        }
    }
    out
}

/// Entry used by PatternRule's pos_sequence path (the Ruby side calls
/// the same matcher through PatternRule#check).
pub fn seq_match_all(rule: &PatternRule, tokens: &[TokenView]) -> Vec<String> {
    seq_match_spans(rule, tokens)
        .into_iter()
        .map(|(f, l)| {
            tokens[f..=l]
                .iter()
                .map(|t| t.word.clone())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .collect()
}

fn token_matches(constraint: &super::pattern_rule::Constraint, token: &TokenView) -> bool {
    if let Some(words) = &constraint.exception
        && words.iter().any(|w| w.eq_ignore_ascii_case(&token.word))
    {
        return false;
    }
    if let Some(pos) = &constraint.exception_pos
        && pos.iter().any(|p| token.pos.matches(p))
    {
        return false;
    }

    let mut matched = true;
    if let Some(pos_values) = &constraint.pos
        && !pos_values.iter().any(|p| token.pos.matches(p))
    {
        matched = false;
    }
    if matched && let Some(words) = &constraint.word {
        let hit = words.iter().any(|w| {
            if constraint.case_sensitive {
                *w == token.word
            } else {
                w.eq_ignore_ascii_case(&token.word)
            }
        });
        if !hit {
            matched = false;
        }
    }
    if matched
        && let Some(regex) = &constraint.regex
        && !regex_token_match(regex, &token.word, constraint.case_sensitive)
    {
        matched = false;
    }
    if constraint.negated {
        !matched
    } else {
        matched
    }
}

/// Whole-token regex with support for the constructs the rule files
/// actually use: literals, `[class]` with `*`/`?`, and `.*`.
fn regex_token_match(pattern: &str, word: &str, case_sensitive: bool) -> bool {
    let w = if case_sensitive {
        word.to_string()
    } else {
        word.to_lowercase()
    };
    let chars: Vec<char> = w.chars().collect();
    for alt in pattern.split('|') {
        let trimmed = alt.trim().trim_start_matches("(?i)");
        let trimmed = trimmed
            .trim_start_matches("\\A(?:")
            .trim_start_matches("\\A");
        let trimmed = trimmed.trim_end_matches(")\\z").trim_end_matches("\\z");
        if regex_seq(trimmed.trim(), &chars, 0, 0) {
            return true;
        }
    }
    false
}

fn regex_seq(pat: &str, word: &[char], pi: usize, wi: usize) -> bool {
    let pchars: Vec<char> = pat.chars().collect();
    if pi >= pchars.len() {
        return wi == word.len();
    }
    if pi + 1 < pchars.len() && pchars[pi] == '.' && pchars[pi + 1] == '*' {
        return (wi..=word.len()).any(|next| regex_seq(pat, word, pi + 2, next));
    }
    if pchars[pi] == '['
        && let Some(close) = pat[pi..].find(']')
    {
        let class = &pat[pi + 1..pi + close];
        let rest = &pat[pi + close + 1..];
        let (quant, rest) = if let Some(r) = rest.strip_prefix('*') {
            ("*", r)
        } else if let Some(r) = rest.strip_prefix('?') {
            ("?", r)
        } else {
            ("", rest)
        };
        let (min, max) = match quant {
            "*" => (0usize, usize::MAX),
            "?" => (0, 1),
            _ => (1, 1),
        };
        for count in (min..=max.min(word.len() - wi)).rev() {
            let slice: Vec<char> = word[wi..wi + count].to_vec();
            if slice.iter().all(|c| class_matches(class, *c))
                && regex_seq(rest, word, 0, wi + count)
            {
                return true;
            }
        }
        return false;
    }
    if wi < word.len() && pchars[pi] == word[wi] {
        return regex_seq(pat, word, pi + 1, wi + 1);
    }
    false
}

fn seq_match(
    rule: &PatternRule,
    pattern: &[super::pattern_rule::Constraint],
    p_i: usize,
    t_i: usize,
    tokens: &[TokenView],
    consumed: &[usize],
) -> Option<Vec<usize>> {
    if p_i == pattern.len() {
        return if consumed.is_empty() {
            None
        } else {
            Some(consumed.to_vec())
        };
    }
    let constraint = &pattern[p_i];

    if let Some(pos_values) = &constraint.pos
        && pos_values.contains(&Pos::SentStart)
    {
        if t_i != 0 {
            return None;
        }
        return seq_match(rule, pattern, p_i + 1, t_i, tokens, consumed);
    }

    if constraint.optional {
        if let Some(hit) = try_take(rule, pattern, p_i, t_i, tokens, consumed) {
            return Some(hit);
        }
        return seq_match(rule, pattern, p_i + 1, t_i, tokens, consumed);
    }

    try_take(rule, pattern, p_i, t_i, tokens, consumed)
}

fn try_take(
    rule: &PatternRule,
    pattern: &[super::pattern_rule::Constraint],
    p_i: usize,
    t_i: usize,
    tokens: &[TokenView],
    consumed: &[usize],
) -> Option<Vec<usize>> {
    let constraint = &pattern[p_i];
    if t_i >= tokens.len() {
        return None;
    }
    let token = &tokens[t_i];
    if !token_matches(constraint, token) {
        return None;
    }
    let mut taken = consumed.to_vec();
    taken.push(t_i);
    for gap in 0..=constraint.skip {
        if let Some(result) = seq_match(rule, pattern, p_i + 1, t_i + 1 + gap, tokens, &taken) {
            return Some(result);
        }
    }
    None
}

/// Class membership with range support ("a-z", "aeiouAEIOU").
fn class_matches(class: &str, c: char) -> bool {
    let chars: Vec<char> = class.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if i + 2 < chars.len() && chars[i + 1] == '-' {
            if c >= chars[i] && c <= chars[i + 2] {
                return true;
            }
            i += 3;
        } else {
            if chars[i] == c {
                return true;
            }
            i += 1;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar::pattern_rule::RuleDef;

    struct MockDetector {
        findings: Vec<(usize, String)>,
    }

    impl NeuralDetector for MockDetector {
        fn detect(&self, _words: &[&str]) -> Vec<(usize, String)> {
            self.findings.clone()
        }

        fn message_for(&self, _label: &str) -> String {
            "Mock message".to_owned()
        }

        fn fix_for(&self, _label: &str, _word: &str) -> Vec<String> {
            vec!["fixed".to_owned()]
        }
    }

    fn word_rule() -> PatternRule {
        let yaml = r#"
- id: TEST_SAY
  category: test
  severity: error
  language: en
  matcher: word_list
  pattern:
    words: ["sayed"]
  message: "'sayed' is not a word"
  suggestions:
    - replace: { word: sayed, with: said }
"#;
        let defs: Vec<RuleDef> = serde_yaml::from_str(yaml).expect("parse rule");
        PatternRule::from_def(&defs[0])
    }

    fn hybrid(findings: Vec<(usize, &str)>) -> Checker {
        Checker::with_tagger(
            vec![word_rule()],
            Box::new(MockDetector {
                findings: findings
                    .into_iter()
                    .map(|(i, l)| (i, l.to_owned()))
                    .collect(),
            }),
            None,
        )
    }

    #[test]
    fn hybrid_emits_residual_findings() {
        let checker = hybrid(vec![(1, "$AGREEMENT_WAS_WERE")]);
        let errors = checker.check("They was late.");
        let neural: Vec<_> = errors.iter().filter(|e| e.kind == "neural").collect();
        assert_eq!(neural.len(), 1);
        assert_eq!(neural[0].rule_id, "$AGREEMENT_WAS_WERE");
        assert_eq!(neural[0].message, "Mock message");
        assert_eq!(neural[0].suggestions, vec!["fixed"]);
    }

    #[test]
    fn hybrid_suppresses_rule_covered_indices() {
        let checker = hybrid(vec![(0, "$SPELLING"), (1, "$SPELLING")]);
        // "sayed" hits the rule at index 0; index 1 is free
        let errors = checker.check("He sayed hello.");
        let neural: Vec<_> = errors
            .iter()
            .filter(|e| e.kind == "neural")
            .map(|e| e.rule_id.clone())
            .collect();
        assert_eq!(neural, vec!["$SPELLING"]);
    }

    #[test]
    fn hybrid_masks_unknown_words_with_dictionary() {
        let dict = crate::dict::Dictionary::load_from_sources(
            "SET UTF-8\nTRY abcdefghijklmnopqrstuvwxyz\n",
            "3\nhello\nsayed\nworld\n",
        )
        .expect("load dict");
        let mut checker = Checker::with_tagger(
            vec![],
            Box::new(MockDetector {
                findings: vec![(0, "$SPELLING".to_owned()), (1, "$SPELLING".to_owned())],
            }),
            Some(dict),
        );
        checker.mask_unknown = true;
        let errors = checker.check("zzz hello.");
        let neural: Vec<_> = errors
            .iter()
            .filter(|e| e.kind == "neural")
            .map(|e| e.start_offset)
            .collect();
        // "zzz" is not in the dictionary → masked; "hello" survives
        assert_eq!(neural.len(), 1);
    }

    #[test]
    fn permissive_without_dictionary() {
        let checker = hybrid(vec![(0, "$SPELLING")]);
        let errors = checker.check("zzz hello.");
        let neural: Vec<_> = errors.iter().filter(|e| e.kind == "neural").collect();
        assert_eq!(neural.len(), 1);
    }

    #[test]
    fn out_of_range_index_is_ignored() {
        let checker = hybrid(vec![(99, "$SPELLING")]);
        let errors = checker.check("They was late.");
        assert!(errors.iter().all(|e| e.kind == "rule"));
    }

    #[test]
    fn rule_errors_carry_the_rule_kind_by_default() {
        let checker = Checker::new(vec![word_rule()]);
        let errors = checker.check("He sayed hello.");
        assert!(errors.iter().all(|e| e.kind == "rule"));
    }
}
