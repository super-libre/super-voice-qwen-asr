// SPDX-License-Identifier: GPL-3.0-only
//! Per-word confidence: what a transcript's words score, by the contract's
//! `token_min` recipe (`stack-patches/confidence-design/contract-draft.md`).
//!
//! A word's score is the probability of its least likely token, under the
//! model's softmax as it decoded greedily. Tokens that are only punctuation
//! or whitespace are left out, unless every token of the word is. The
//! probabilities come from the decoder ([`crate::qwen3::model::score_logits`]),
//! computed on the device: only a few numbers a token are read back.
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
//! `src/words.rs`), which builds words the same way; a crate both could share
//! is the design's `super-voice-words` (D10).

use std::ops::Range;

use serde::Serialize;

use crate::qwen3::model::TokenScore;

/// What a request asks for, its `options.words`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WordsMode {
    /// No words: the default, and what previews get.
    #[default]
    None,
    /// Words with their scores.
    Scores,
    /// Words with their scores and the model's other guesses.
    Alternatives,
}

impl WordsMode {
    /// `options.words`; anything unknown asks for nothing, as an old backend
    /// would treat it.
    pub fn parse(value: Option<&str>) -> Self {
        match value {
            Some("scores") => Self::Scores,
            Some("alternatives") => Self::Alternatives,
            _ => Self::None,
        }
    }
}

/// One word of a response.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Word {
    pub text: String,
    pub score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alternatives: Option<Vec<Alternative>>,
}

/// Another guess for a word.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Alternative {
    pub text: String,
    pub score: f32,
}

/// The most alternatives a word carries.
const MAX_ALTERNATIVES: usize = 5;

/// Only a word scored below this gets alternatives, as the lab's
/// `ALT_BELOW`: a sure word's other guesses are noise, and words.
const ALTERNATIVES_BELOW: f32 = 0.9;

/// The least probability an alternative is given at: the lab's floor.
const ALTERNATIVE_FLOOR: f32 = 0.02;

/// A decoded token, as words are built from it.
#[derive(Clone, Debug)]
pub struct ScoredToken {
    /// Its probability.
    pub prob: f32,
    /// Whether its text is only punctuation or whitespace.
    pub punctuation: bool,
    /// The likeliest tokens at its position other than itself, as text, with
    /// their probabilities, likeliest first.
    pub alternatives: Vec<(String, f32)>,
}

/// A text whose every character knows the tokens it came from.
#[derive(Clone, Debug)]
pub struct Scored {
    pub text: String,
    /// One entry a character of `text`: the indices of its tokens.
    origins: Vec<Vec<usize>>,
    tokens: Vec<ScoredToken>,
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
    /// up, with their scores, and their alternatives when `alternatives`.
    /// `None` when a word cannot be traced to a token.
    pub fn words(&self, alternatives: bool) -> Option<Vec<Word>> {
        let chars: Vec<char> = self.text.chars().collect();
        let mut words = Vec::new();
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
            let text: String = chars[start..i].iter().collect();
            words.push(self.word(text, &tokens, alternatives)?);
        }
        Some(words)
    }

    fn word(&self, text: String, tokens: &[usize], alternatives: bool) -> Option<Word> {
        let all: Vec<&ScoredToken> = tokens.iter().filter_map(|&t| self.tokens.get(t)).collect();
        if all.is_empty() {
            return None;
        }
        let worded: Vec<&&ScoredToken> = all.iter().filter(|t| !t.punctuation).collect();
        let score = if worded.is_empty() {
            all.iter().map(|t| t.prob).fold(f32::INFINITY, f32::min)
        } else {
            worded.iter().map(|t| t.prob).fold(f32::INFINITY, f32::min)
        };
        let alternatives = (alternatives && score < ALTERNATIVES_BELOW).then(|| {
            let first = worded.first().copied().copied().unwrap_or(all[0]);
            let core = text.trim_matches(|c: char| !c.is_alphanumeric());
            let mut seen: Vec<String> = Vec::new();
            first
                .alternatives
                .iter()
                .filter(|(_, prob)| *prob >= ALTERNATIVE_FLOOR)
                .filter_map(|(guess, prob)| {
                    let guess = guess.trim().trim_matches(|c: char| !c.is_alphanumeric());
                    let lower = guess.to_lowercase();
                    (!guess.is_empty() && lower != core.to_lowercase() && !seen.contains(&lower))
                        .then(|| {
                            seen.push(lower);
                            Alternative {
                                text: guess.to_string(),
                                score: *prob,
                            }
                        })
                })
                .take(MAX_ALTERNATIVES)
                .collect::<Vec<_>>()
        });
        Some(Word {
            text,
            score: score.clamp(0.0, 1.0),
            alternatives: alternatives.filter(|a| !a.is_empty()),
        })
    }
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

/// Builds each token's scores: its probability, whether it is punctuation,
/// and its alternatives as text.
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
            alternatives: score
                .top
                .iter()
                .filter(|(id, _)| *id != token)
                .filter_map(|&(id, prob)| piece_of(id).map(|text| (text, prob)))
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
            alternatives: Vec::new(),
        }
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
        let words = s.words(false).unwrap();
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["Ship", "Kokoro."]);
        assert!((words[0].score - 0.99).abs() < 1e-6);
        // The full stop's 0.1 is left out.
        assert!((words[1].score - 0.4).abs() < 1e-6);
    }

    #[test]
    fn a_word_of_punctuation_alone_scores_its_own_tokens() {
        let s = scored(&[" Yes", " -", " no"], &[0.9, 0.3, 0.8]);
        let words = s.words(false).unwrap();
        assert_eq!(words[1].text, "-");
        assert!((words[1].score - 0.3).abs() < 1e-6);
    }

    #[test]
    fn the_words_line_up_with_the_text() {
        let s = scored(&[" a", "b", " c", ", ", "d"], &[0.9; 5]);
        let words = s.words(false).unwrap();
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
        tokens[0].alternatives = vec![
            (" cocoa".into(), 0.2),
            (" Ko".into(), 0.1),
            (" ko".into(), 0.05),
            (",".into(), 0.03),
            (" cacao".into(), 0.01),
        ];
        tokens[2].alternatives = vec![(" unsure".into(), 0.04)];
        let s = Scored::from_pieces(&[" Ko".into(), "koro".into(), " sure".into()], tokens);
        let words = s.words(true).unwrap();
        let alts: Vec<&str> = words[0]
            .alternatives
            .as_ref()
            .unwrap()
            .iter()
            .map(|a| a.text.as_str())
            .collect();
        // "Ko" differs from "Kokoro"; its lowercase repeat, the comma and the
        // guess under the floor go.
        assert_eq!(alts, ["cocoa", "Ko"]);
        // A sure word gets none.
        assert!(words[1].alternatives.is_none());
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
    fn the_mode_is_read_from_the_option() {
        assert_eq!(WordsMode::parse(None), WordsMode::None);
        assert_eq!(WordsMode::parse(Some("none")), WordsMode::None);
        assert_eq!(WordsMode::parse(Some("scores")), WordsMode::Scores);
        assert_eq!(
            WordsMode::parse(Some("alternatives")),
            WordsMode::Alternatives
        );
        assert_eq!(WordsMode::parse(Some("everything")), WordsMode::None);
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
        let words = joined.words(false).unwrap();
        let scores: Vec<f32> = words.iter().map(|w| w.score).collect();
        assert_eq!(scores, [0.5, 0.7, 0.6]);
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
