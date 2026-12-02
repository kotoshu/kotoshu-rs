//! English morphology shared by the pattern suggestions and the neural
//! decoder's deterministic fix generation — the Rust twin of the gem's
//! `Kotoshu::Grammar::Morphology`, built on the same irregular-verb
//! table as [`crate::grammar::pos_tagger`].

use crate::grammar::pos_tagger::IRREGULAR_VERBS;

/// base → simple past for the irregular table.
pub fn past_of(base: &str) -> Option<&'static str> {
    IRREGULAR_VERBS
        .iter()
        .find(|(stem, _, _, _)| *stem == base)
        .map(|(_, _, past, _)| *past)
}

/// Third-person singular inflection: irregular table first, then the
/// s/sh/ch/x/z → es, consonant+y → ies, else +s rules.
pub fn inflect_3sg(word: &str) -> String {
    let base = word.to_lowercase();
    if let Some((_, three_sg, _, _)) = IRREGULAR_VERBS.iter().find(|(stem, _, _, _)| *stem == base)
    {
        return (*three_sg).to_owned();
    }
    if ends_with_any(&base, &["s", "sh", "ch", "x", "z"]) {
        return format!("{base}es");
    }
    if ends_consonant_y(&base) {
        return format!("{}ies", drop_last(&base, 1));
    }
    format!("{base}s")
}

/// Inverse of [`inflect_3sg`] for the words it can invert safely.
/// Returns the input unchanged when no rule matches.
pub fn uninflect_3sg(word: &str) -> String {
    let base = word.to_lowercase();
    for (stem, three_sg, _, _) in IRREGULAR_VERBS {
        if *three_sg == base {
            return (*stem).to_owned();
        }
    }
    let chars: Vec<char> = base.chars().collect();
    // /[^aeiou]ies\z/ → strip "ies", restore y
    if chars.len() >= 4
        && chars[chars.len() - 3..] == ['i', 'e', 's']
        && !"aeiou".contains(chars[chars.len() - 4])
    {
        let stem: String = chars[..chars.len() - 3].iter().collect();
        return format!("{stem}y");
    }
    // /(?:ch|sh|x|z|o)es\z/ → strip "es"
    if ends_with_any(&base, &["ches", "shes", "xes", "zes", "oes"]) {
        return drop_last(&base, 2);
    }
    // /[^s]s\z/ && length >= 4 → strip "s"
    if chars.len() >= 4 && chars[chars.len() - 1] == 's' && chars[chars.len() - 2] != 's' {
        return drop_last(&base, 1);
    }
    word.to_owned()
}

/// `inflect_past` from the gem's decoder: irregular table consulted
/// only when the base already ends in d/ed, then e→+d, consonant+y→ied,
/// else +ed.
pub fn inflect_past(word: &str) -> String {
    let base = word.to_lowercase();
    let irregular_guard = (base.ends_with('d') && base.chars().count() > 1)
        || (base.ends_with("ed") && base.chars().count() > 2);
    if irregular_guard && let Some(irregular) = past_of(&base) {
        return irregular.to_owned();
    }
    if base.ends_with('e') {
        format!("{base}d")
    } else if ends_consonant_y(&base) {
        format!("{}ied", drop_last(&base, 1))
    } else {
        format!("{base}ed")
    }
}

/// `inflect_ing` from the gem's decoder: silent-e drop (except ee),
/// short-base CVC doubling, else +ing.
pub fn inflect_ing(word: &str) -> String {
    let base = word.to_lowercase();
    if base.ends_with('e') && !base.ends_with("ee") {
        return format!("{}ing", drop_last(&base, 1));
    }
    if base.chars().count() <= 4 && ends_with_cvc(&base) {
        let last = base.chars().last().expect("non-empty base");
        return format!("{base}{last}ing");
    }
    format!("{base}ing")
}

/// Ruby's `String#capitalize`: first char upcased, the rest downcased.
pub fn capitalize(word: &str) -> String {
    let lower = word.to_lowercase();
    let mut chars = lower.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
        None => String::new(),
    }
}

fn ends_with_any(base: &str, suffixes: &[&str]) -> bool {
    suffixes.iter().any(|s| base.ends_with(s))
}

/// `/[^aeiou]y\z/` — final y preceded by a non-vowel (non-ASCII chars
/// count as non-vowels, matching the regex class).
fn ends_consonant_y(base: &str) -> bool {
    let mut chars = base.chars().rev();
    if chars.next() != Some('y') {
        return false;
    }
    match chars.next() {
        None => false,
        Some(prev) => !"aeiou".contains(prev),
    }
}

/// `/[aeiou][bcdfgklmnprstvz]\z/` — vowel then a doubling consonant.
fn ends_with_cvc(base: &str) -> bool {
    let mut chars = base.chars().rev();
    let last = chars.next();
    let second = chars.next();
    matches!(last, Some(c) if "bcdfgklmnprstvz".contains(c))
        && matches!(second, Some(c) if "aeiou".contains(c))
}

fn drop_last(base: &str, n: usize) -> String {
    base.chars().take(base.chars().count() - n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflect_3sg_regular_and_irregular() {
        assert_eq!(inflect_3sg("walk"), "walks");
        assert_eq!(inflect_3sg("catch"), "catches");
        assert_eq!(inflect_3sg("study"), "studies");
        assert_eq!(inflect_3sg("be"), "is");
        assert_eq!(inflect_3sg("go"), "goes");
    }

    #[test]
    fn uninflect_3sg_inverts_its_own_rules() {
        assert_eq!(uninflect_3sg("walks"), "walk");
        assert_eq!(uninflect_3sg("catches"), "catch");
        assert_eq!(uninflect_3sg("studies"), "study");
        assert_eq!(uninflect_3sg("goes"), "go");
        assert_eq!(uninflect_3sg("is"), "be");
        assert_eq!(uninflect_3sg("cat"), "cat");
        assert_eq!(uninflect_3sg("cass"), "cass");
    }

    #[test]
    fn past_forms_follow_the_gem_decoder() {
        assert_eq!(inflect_past("walk"), "walked");
        assert_eq!(inflect_past("cause"), "caused");
        assert_eq!(inflect_past("study"), "studied");
        // Faithful to the gem: the irregular table is consulted only
        // for d/ed bases, so a bare base gets the regular rule.
        assert_eq!(inflect_past("go"), "goed");
        // Faithful to the gem: an already-past form double-suffixed
        // here is kept.
        assert_eq!(inflect_past("played"), "playeded");
    }

    #[test]
    fn ing_forms_follow_the_gem_decoder() {
        assert_eq!(inflect_ing("cause"), "causing");
        assert_eq!(inflect_ing("see"), "seeing");
        assert_eq!(inflect_ing("stop"), "stopping");
        assert_eq!(inflect_ing("walk"), "walking");
    }

    #[test]
    fn capitalize_downcases_the_rest() {
        assert_eq!(capitalize("hello"), "Hello");
        assert_eq!(capitalize("HELLO"), "Hello");
        assert_eq!(capitalize(""), "");
    }
}
