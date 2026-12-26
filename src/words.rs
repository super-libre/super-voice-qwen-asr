// SPDX-License-Identifier: GPL-3.0-only
//! Per-word confidence, as the contract has it: each word of the transcript
//! with how sure the decoder was of it, and the other whole words it might
//! have meant.
//!
//! - **Confidence**, the model's own number, which nothing here converts:
//!   the probability of the word's least likely token, under the model's
//!   softmax as it decoded greedily. Tokens that are only punctuation or
//!   whitespace are left out, unless every token of the word is. The
//!   probabilities come from the decoder
//!   ([`crate::qwen3::model::score_logits`]), computed on the device: only a
//!   few numbers a token are read back.
//! - **Alternatives**, at most three, and only for a word below
//!   [`ALTERNATIVES_BELOW`]: the other likeliest tokens where the word's first
//!   token was chosen, each kept only when the decoder showed it is a whole
//!   word. Fed in place of the chosen token, at its position, the model's
//!   next choice must start a new word, end the text, or only close the word
//!   with punctuation ([`ends_word`]). A guess not shown whole may be the
//!   start of a longer word, and the contract sends whole words only; a word
//!   with none shown whole has no alternatives. [`Scored::checks`] says which
//!   guesses are worth that one decoder step.
//!
//! The words must line up with the text the response carries, which is not
//! the decoded text: [`crate::prompt::parse_answer`] trims it and, when the
//! model named the language, keeps what follows `<asr_text>`, and the pieces
//! of a long recording are joined. So every character of the text carries the
//! tokens it came from ([`Scored`]), through the slice and the join, and a
//! word takes the tokens of its characters. An answer whose repetitions
//! [`crate::prompt::fix_repetitions`] cut back has characters no token can
//! claim: its transcript goes without words.
//!
//! Taken from the Voxtral backend's port (`super-voice-voxtral`,
//! `src/words.rs`), which builds words the same way.

use std::ops::Range;

use serde::Serialize;

use crate::qwen3::model::TokenScore;

/// Whether a request's `options.words` asks for words: only `true` does.
/// Anything else asks for none, as a backend that did not know the field
/// would read it; it never fails the request.
pub fn wanted(value: Option<&serde_json::Value>) -> bool {
    matches!(value, Some(serde_json::Value::Bool(true)))
}

/// One word of a response.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Word {
    /// The word as it appears in the transcript, punctuation attached.
    pub text: String,
    /// From 0 to 1; higher is surer. The decoder's `f32` as the shortest
    /// decimal that reads back as it, so that the JSON says `0.3`, not the
    /// `0.30000001192092896` a widened `f32` would.
    pub confidence: f64,
    /// Other whole words the model might have meant, likeliest first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub alternatives: Vec<String>,
}

/// The most alternatives a word carries.
const MAX_ALTERNATIVES: usize = 3;

/// Only a word below this gets alternatives: a sure word's other guesses are
/// noise, and each costs a decoder step to check.
pub const ALTERNATIVES_BELOW: f32 = 0.9;

/// The least probability an alternative is given at.
const ALTERNATIVE_FLOOR: f32 = 0.02;

/// One of the other likeliest tokens at a choice.
#[derive(Clone, Debug, PartialEq)]
pub struct Guess {
    pub id: u32,
    /// Its text, as the tokenizer decodes it alone.
    pub text: String,
    /// Its probability.
    pub prob: f32,
    /// Whether the decoder showed it is a whole word (see [`ends_word`]).
    pub complete: bool,
}

/// A decoded token, as words are built from it.
#[derive(Clone, Debug)]
pub struct ScoredToken {
    /// Its probability.
    pub prob: f32,
    /// Whether its text is only punctuation or whitespace.
    pub punctuation: bool,
    /// Whether its text begins with whitespace.
    pub spaced: bool,
    /// The likeliest tokens at its position other than itself, likeliest
    /// first.
    pub alternatives: Vec<Guess>,
}

/// A text whose every character knows the tokens it came from.
#[derive(Clone, Debug)]
pub struct Scored {
    pub text: String,
    /// One entry a character of `text`: the indices of its tokens.
    origins: Vec<Vec<usize>>,
    tokens: Vec<ScoredToken>,
}

/// A word of a [`Scored`] text: its characters' range, and its tokens.
struct Span {
    chars: Range<usize>,
    tokens: Vec<usize>,
}

impl Scored {
    /// The text of `pieces`, each token's own text in decode order (see
    /// [`token_texts`]), with each token's scores.
    pub fn from_pieces(pieces: &[String], tokens: Vec<ScoredToken>) -> Self {
        let mut text = String::new();
        let mut origins = Vec::new();
        for (index, piece) in pieces.iter().enumerate() {
            for c in piece.chars() {
                text.push(c);
                origins.push(vec![index]);
            }
        }
        Self {
            text,
            origins,
            tokens,
        }
    }

    /// The characters at bytes `range` of the text, with their tokens.
    pub fn slice(&self, range: Range<usize>) -> Self {
        let start = self.text[..range.start].chars().count();
        let text = self.text[range].to_string();
        let count = text.chars().count();
        Self {
            origins: self.origins[start..start + count].to_vec(),
            text,
            tokens: self.tokens.clone(),
        }
    }

    /// `parts`' texts one after the other, with nothing between them, each
    /// character keeping its tokens.
    pub fn concat(parts: Vec<Self>) -> Self {
        let mut joined = Self {
            text: String::new(),
            origins: Vec::new(),
            tokens: Vec::new(),
        };
        for part in parts {
            let offset = joined.tokens.len();
            joined.text.push_str(&part.text);
            joined.origins.extend(
                part.origins
                    .into_iter()
                    .map(|o| o.into_iter().map(|t| t + offset).collect()),
            );
            joined.tokens.extend(part.tokens);
        }
        joined
    }

    /// The words of the text, split at whitespace as the contract lines them
    /// up, each with the sorted indices of its tokens.
    fn spans(&self) -> Vec<Span> {
        let chars: Vec<char> = self.text.chars().collect();
        let mut spans = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            if chars[i].is_whitespace() {
                i += 1;
                continue;
            }
            let start = i;
            while i < chars.len() && !chars[i].is_whitespace() {
                i += 1;
            }
            let mut tokens: Vec<usize> = self.origins[start..i].iter().flatten().copied().collect();
            tokens.sort_unstable();
            tokens.dedup();
            spans.push(Span {
                chars: start..i,
                tokens,
            });
        }
        spans
    }

    /// The words of the text, split at whitespace as the contract lines them
    /// up, with their confidence and the alternatives the decoder showed
    /// whole. `None` when a word cannot be traced to a token.
    pub fn words(&self) -> Option<Vec<Word>> {
        let chars: Vec<char> = self.text.chars().collect();
        self.spans()
            .into_iter()
            .map(|span| {
                let text: String = chars[span.chars].iter().collect();
                let (confidence, first) = self.score(&span.tokens)?;
                let alternatives = if confidence < ALTERNATIVES_BELOW {
                    candidates(&text, &self.tokens[first], true)
                        .map(|(_, g)| bare(&g.text).to_string())
                        .take(MAX_ALTERNATIVES)
                        .collect()
                } else {
                    Vec::new()
                };
                Some(Word {
                    text,
                    confidence: shortest(confidence.clamp(0.0, 1.0)),
                    alternatives,
                })
            })
            .collect()
    }

    /// The guesses worth the decoder's check that they are whole words, as
    /// (token, guess) indices into this text's tokens and their
    /// [`ScoredToken::alternatives`], with the guess's id: those
    /// [`Self::words`] could send. They
    /// are guesses at the first token of a word below
    /// [`ALTERNATIVES_BELOW`], likely enough, holding a letter or a digit,
    /// other than the word, and beginning a word as the chosen token does,
    /// after whitespace or not. A sure word costs nothing.
    pub fn checks(&self) -> Vec<(usize, usize, u32)> {
        let chars: Vec<char> = self.text.chars().collect();
        let mut checks: Vec<(usize, usize, u32)> = Vec::new();
        for span in self.spans() {
            let Some((confidence, first)) = self.score(&span.tokens) else {
                continue;
            };
            if confidence >= ALTERNATIVES_BELOW || checks.iter().any(|&(t, _, _)| t == first) {
                continue;
            }
            let text: String = chars[span.chars].iter().collect();
            let token = &self.tokens[first];
            checks.extend(
                candidates(&text, token, false)
                    .filter(|(_, g)| g.text.starts_with(char::is_whitespace) == token.spaced)
                    .map(|(g, guess)| (first, g, guess.id)),
            );
        }
        checks
    }

    /// Records what the decoder showed of guess `guess` at token `token`.
    pub fn mark(&mut self, token: usize, guess: usize, complete: bool) {
        if let Some(g) = self
            .tokens
            .get_mut(token)
            .and_then(|t| t.alternatives.get_mut(guess))
        {
            g.complete = complete;
        }
    }

    /// The confidence of a word of `tokens`, and the index of the first of
    /// them that is not punctuation (or the first, when all are), where its
    /// alternatives were guessed. `None` when it has no token.
    fn score(&self, tokens: &[usize]) -> Option<(f32, usize)> {
        let known: Vec<usize> = tokens
            .iter()
            .copied()
            .filter(|&t| t < self.tokens.len())
            .collect();
        let worded: Vec<usize> = known
            .iter()
            .copied()
            .filter(|&t| !self.tokens[t].punctuation)
            .collect();
        let counted = if worded.is_empty() { &known } else { &worded };
        let first = *counted.first()?;
        let least = counted
            .iter()
            .map(|&t| self.tokens[t].prob)
            .fold(f32::INFINITY, f32::min);
        Some((least, first))
    }
}

/// `text` without the whitespace and punctuation around it.
fn bare(text: &str) -> &str {
    text.trim().trim_matches(|c: char| !c.is_alphanumeric())
}

/// The guesses at `first` that could stand for the word `text`, with their
/// indices, likeliest first: likely enough, holding a letter or a digit,
/// other than the word in any case, each spelled once, and when
/// `only_complete`, shown whole by the decoder.
fn candidates<'a>(
    text: &str,
    first: &'a ScoredToken,
    only_complete: bool,
) -> impl Iterator<Item = (usize, &'a Guess)> + use<'a> {
    let core = bare(text).to_lowercase();
    let mut seen: Vec<String> = Vec::new();
    first.alternatives.iter().enumerate().filter(move |(_, g)| {
        let guess = bare(&g.text);
        let lower = guess.to_lowercase();
        let keep = (g.complete || !only_complete)
            && g.prob >= ALTERNATIVE_FLOOR
            && guess.chars().any(char::is_alphanumeric)
            && lower != core
            && !seen.contains(&lower);
        if keep {
            seen.push(lower);
        }
        keep
    })
}

/// Whether `next`, the model's choice after a guess as the tokenizer decodes
/// it alone, shows the guess ended a word: empty (a special token, the end of
/// the text among them), beginning with whitespace, or only punctuation that
/// closes a word. A letter, a digit, an apostrophe or a hyphen would continue
/// it, and bytes that are not a whole character (U+FFFD) may.
#[must_use]
pub fn ends_word(next: &str) -> bool {
    next.is_empty()
        || next.starts_with(char::is_whitespace)
        || next.chars().all(|c| {
            c.is_whitespace()
                || matches!(
                    c,
                    '.' | ',' | '!' | '?' | ';' | ':' | ')' | ']' | '}' | '"' | '”' | '»' | '…'
                )
        })
}

/// `x` as the `f64` of its shortest decimal form.
fn shortest(x: f32) -> f64 {
    x.to_string().parse().unwrap_or_else(|_| f64::from(x))
}

/// How many tokens before each one [`token_texts`] decodes with it: enough
/// for any character byte-level BPE splits, which takes at most four.
const LOOKBACK: usize = 8;

/// Each token's own text, in order: the characters its decode added to the
/// text before it. A character split over several tokens belongs to the one
/// that completed it; `decode` turns ids into text.
///
/// Each token is decoded with the [`LOOKBACK`] before it, not with the whole
/// answer, so a long piece costs a few decodes a token rather than one of
/// everything so far. `None` when the pieces do not add up to the decode of
/// every token at once: then the answer goes without words.
pub fn token_texts<E>(
    tokens: &[u32],
    decode: impl Fn(&[u32]) -> Result<String, E>,
) -> Result<Option<Vec<String>>, E> {
    let mut pieces: Vec<String> = Vec::with_capacity(tokens.len());
    for end in 1..=tokens.len() {
        let from = end.saturating_sub(LOOKBACK + 1);
        // A partial character decodes as U+FFFD until its last byte comes.
        let previous = decode(&tokens[from..end - 1])?;
        let previous = previous.trim_end_matches('\u{FFFD}');
        let text = decode(&tokens[from..end])?;
        let settled = text.trim_end_matches('\u{FFFD}');
        let common = previous
            .char_indices()
            .zip(settled.chars())
            .find(|((_, a), b)| a != b)
            .map_or(previous.len().min(settled.len()), |((at, _), _)| at);
        // Characters the earlier pieces held that this decode changed move to
        // this token.
        let mut lost = previous[common..].chars().count();
        while lost > 0 {
            let Some(piece) = pieces.iter_mut().rev().find(|p| !p.is_empty()) else {
                break;
            };
            let count = piece.chars().count();
            let keep = count.saturating_sub(lost);
            lost -= count - keep;
            *piece = piece.chars().take(keep).collect();
        }
        pieces.push(settled[common..].to_string());
    }
    let whole = decode(tokens)?;
    let whole = whole.trim_end_matches('\u{FFFD}');
    Ok((pieces.concat() == whole).then_some(pieces))
}

/// Whether `text` is written in a script without spaces between words
/// (Chinese, Japanese, Thai and their neighbours), whose whitespace-split
/// "words" would be whole clauses: the contract sends no words for it.
pub fn spaceless(text: &str) -> bool {
    text.chars().any(|c| {
        matches!(u32::from(c),
            0x0E00..=0x0EFF // Thai, Lao
            | 0x1000..=0x109F // Myanmar
            | 0x1780..=0x17FF // Khmer
            | 0x3040..=0x30FF // Hiragana, Katakana
            | 0x3400..=0x4DBF // CJK extension A
            | 0x4E00..=0x9FFF // CJK unified ideographs
            | 0xF900..=0xFAFF // CJK compatibility ideographs
            | 0x20000..=0x2FFFF // CJK extensions
        )
    })
}

/// Whether a token's text is only punctuation or whitespace.
pub fn is_punctuation(text: &str) -> bool {
    text.chars().all(|c| {
        c.is_whitespace()
            || c.is_ascii_punctuation()
            || matches!(c, '…' | '“' | '”' | '‘' | '’' | '«' | '»' | '¿' | '¡')
    })
}

/// Builds each token's scores: its probability, whether it is punctuation or
/// begins with whitespace, and its alternatives with their text, none of them
/// yet shown whole.
pub fn scored_tokens(
    pieces: &[String],
    scores: &[TokenScore],
    tokens: &[u32],
    piece_of: impl Fn(u32) -> Option<String>,
) -> Vec<ScoredToken> {
    pieces
        .iter()
        .zip(scores)
        .zip(tokens)
        .map(|((piece, score), &token)| ScoredToken {
            prob: score.prob,
            punctuation: is_punctuation(piece),
            spaced: piece.starts_with(char::is_whitespace),
            alternatives: score
                .top
                .iter()
                .filter(|(id, _)| *id != token)
                .filter_map(|&(id, prob)| {
                    piece_of(id).map(|text| Guess {
                        id,
                        text,
                        prob,
                        complete: false,
                    })
                })
                .collect(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn token(prob: f32, punctuation: bool) -> ScoredToken {
        ScoredToken {
            prob,
            punctuation,
            spaced: true,
            alternatives: Vec::new(),
        }
    }

    /// Guesses with their texts and probabilities, shown whole or not.
    fn guesses(guesses: &[(&str, f32)], complete: bool) -> Vec<Guess> {
        guesses
            .iter()
            .zip(100..)
            .map(|(&(text, prob), id)| Guess {
                id,
                text: text.to_string(),
                prob,
                complete,
            })
            .collect()
    }

    fn scored(pieces: &[&str], probs: &[f32]) -> Scored {
        let pieces: Vec<String> = pieces.iter().map(ToString::to_string).collect();
        let tokens = pieces
            .iter()
            .zip(probs)
            .map(|(p, &prob)| token(prob, is_punctuation(p)))
            .collect();
        Scored::from_pieces(&pieces, tokens)
    }

    #[test]
    fn a_word_scores_its_least_likely_token_but_punctuation() {
        let s = scored(&[" Ship", " Ko", "koro", "."], &[0.99, 0.4, 0.8, 0.1]);
        let words = s.words().unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Ship", "Kokoro."]);
        // As the shortest decimals of the decoder's numbers.
        assert_eq!(words[0].confidence, 0.99);
        // The full stop's 0.1 is left out.
        assert_eq!(words[1].confidence, 0.4);
    }

    #[test]
    fn a_word_of_punctuation_alone_scores_its_own_tokens() {
        let s = scored(&[" Yes", " -", " no"], &[0.9, 0.3, 0.8]);
        let words = s.words().unwrap();
        assert_eq!(words[1].text, "-");
        assert_eq!(words[1].confidence, 0.3);
    }

    #[test]
    fn the_words_line_up_with_the_text() {
        let s = scored(&[" a", "b", " c", ", ", "d"], &[0.9; 5]);
        let words = s.words().unwrap();
        assert!(
            words
                .iter()
                .map(|w| w.text.as_str())
                .eq(s.text.split_whitespace())
        );
    }

    #[test]
    fn alternatives_are_other_whole_guesses_at_the_first_token() {
        let mut tokens = vec![token(0.4, false), token(0.9, false), token(0.95, false)];
        tokens[0].alternatives = guesses(
            &[
                (" cocoa", 0.2),
                (" Ko", 0.1),
                (" ko", 0.05),
                (",", 0.03),
                (" Corolla", 0.03),
                (" corona", 0.025),
                (" cacao", 0.01),
            ],
            true,
        );
        tokens[2].alternatives = guesses(&[(" unsure", 0.04)], true);
        let s = Scored::from_pieces(&[" Ko".into(), "koro".into(), " sure".into()], tokens);
        let words = s.words().unwrap();
        // "Ko" differs from "Kokoro"; its lowercase repeat, the comma, the
        // fourth and the guess under the floor go.
        assert_eq!(words[0].alternatives, ["cocoa", "Ko", "Corolla"]);
        // A sure word gets none, and sends none.
        assert_eq!(words[1].alternatives, Vec::<String>::new());
        assert_eq!(
            serde_json::to_value(&words[1]).unwrap(),
            serde_json::json!({ "text": "sure", "confidence": 0.95 })
        );
    }

    /// A guess the decoder did not show to be a whole word may be the start
    /// of a longer one, so it is never sent; with none shown whole, the word
    /// has no alternatives.
    #[test]
    fn only_guesses_shown_whole_are_sent() {
        let mut tokens = vec![token(0.3, false), token(0.9, false)];
        tokens[0].alternatives = guesses(&[(" co", 0.2), (" Corolla", 0.15), (" car", 0.1)], false);
        let pieces = [" Ko".to_string(), "koro".to_string()];
        let mut s = Scored::from_pieces(&pieces, tokens.clone());
        s.mark(0, 1, true);
        assert_eq!(s.words().unwrap()[0].alternatives, ["Corolla"]);

        let bare = Scored::from_pieces(&pieces, tokens);
        let words = bare.words().unwrap();
        assert_eq!(
            serde_json::to_value(&words[0]).unwrap(),
            serde_json::json!({ "text": "Kokoro", "confidence": 0.3 })
        );
    }

    /// Only the likely guesses at the first token of an unsure word that
    /// begin a word as the chosen token does are worth the decoder's check.
    #[test]
    fn checks_are_the_guesses_a_word_could_send() {
        let mut tokens = vec![
            token(0.99, false),
            token(0.3, false),
            token(0.9, false),
            token(0.5, false),
        ];
        // A sure word: nothing to check.
        tokens[0].alternatives = guesses(&[(" ship", 0.005), (" Sip", 0.003)], false);
        tokens[1].alternatives = guesses(
            &[
                (" cocoa", 0.2),
                ("co", 0.1),
                (" Kokoro", 0.08),
                (" -", 0.05),
                (" corona", 0.01),
                (" Corolla", 0.03),
            ],
            false,
        );
        // As the first word of an answer is, after `<asr_text>`: its token
        // begins with no space, and so must a guess.
        tokens[3].spaced = false;
        tokens[3].alternatives = guesses(&[("Hello", 0.3), (" Hey", 0.1)], false);
        let s = Scored::from_pieces(
            &[" Ship".into(), " Ko".into(), "koro".into(), " Hi".into()],
            tokens,
        );
        // The guesses' ids count from 100 (see `guesses`).
        assert_eq!(s.checks(), [(1, 0, 100), (1, 5, 105), (3, 0, 100)]);
    }

    /// The model's next choice after a guess ends it as a word when it starts
    /// a new word, ends the text, or only closes the word with punctuation.
    #[test]
    fn a_guess_ends_a_word_when_the_next_choice_does() {
        for (next, ends) in [
            (" the", true),
            (".", true),
            (",\"", true),
            ("", true), // a special token: the end of the text
            ("\n", true),
            (" ", true),
            ("nut", false), // "cocoanut"
            ("'s", false),
            ("-", false),        // "co-op"
            ("\u{FFFD}", false), // half a character
            (".com", false),
            ("42", false),
        ] {
            assert_eq!(ends_word(next), ends, "{next:?}");
        }
    }

    #[test]
    fn words_are_asked_for_with_true() {
        use serde_json::json;
        assert!(wanted(Some(&json!(true))));
        for no in [
            json!(false),
            json!("raw"),
            json!("calibrated"),
            json!("scores"),
            json!("alternatives"),
            json!(1),
            json!(null),
            json!({ "kind": "raw" }),
        ] {
            assert!(!wanted(Some(&no)), "{no}");
        }
        assert!(!wanted(None));
    }

    #[test]
    fn token_texts_give_a_split_character_to_the_token_that_completes_it() {
        // "é" is two bytes, here two tokens: 1 and 2.
        let decode = |ids: &[u32]| -> Result<String, ()> {
            let mut bytes = Vec::new();
            for id in ids {
                match id {
                    0 => bytes.extend_from_slice(b" caf"),
                    1 => bytes.push(0xC3),
                    2 => bytes.push(0xA9),
                    _ => bytes.extend_from_slice(b" ok"),
                }
            }
            Ok(String::from_utf8_lossy(&bytes).into_owned())
        };
        let pieces = token_texts(&[0, 1, 2, 3], decode).unwrap().unwrap();
        assert_eq!(pieces, [" caf", "", "é", " ok"]);
    }

    #[test]
    fn a_slice_and_a_join_keep_each_characters_tokens() {
        let a = scored(
            &["language", " English", "<asr_text>", "Hi", " there"],
            &[0.9, 0.9, 0.9, 0.5, 0.7],
        );
        let at = a.text.find("Hi").unwrap();
        let a = a.slice(at..a.text.len());
        let b = scored(&[" again", "."], &[0.6, 0.1]);
        let joined = Scored::concat(vec![a, b]);
        assert_eq!(joined.text, "Hi there again.");
        let words = joined.words().unwrap();
        let confidences: Vec<f64> = words.iter().map(|w| w.confidence).collect();
        assert_eq!(confidences, [0.5, 0.7, 0.6]);
    }

    #[test]
    fn token_texts_refuse_pieces_that_do_not_add_up() {
        // A decode that is not local: the last token rewrites the first.
        let decode = |ids: &[u32]| -> Result<String, ()> {
            Ok(if ids.len() > 9 {
                "X".repeat(ids.len())
            } else {
                "a".repeat(ids.len())
            })
        };
        let tokens: Vec<u32> = (0..12).collect();
        assert_eq!(token_texts(&tokens, decode).unwrap(), None);
    }

    #[test]
    fn scripts_without_spaces_are_told_apart() {
        assert!(spaceless("你好世界"));
        assert!(spaceless("こんにちは"));
        assert!(spaceless("สวัสดี"));
        assert!(!spaceless("Ship the Kokoro build, señor."));
    }
}
