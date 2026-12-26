//! Statement boundaries are lexical. Paths use the same unquoted words as
//! element symbols, so punctuation is parsed only inside expressions.
use super::At;
use crate::{Error, Result, invalid};

#[derive(Debug)]
pub(super) struct Word {
    pub text: String,
    pub quoted: bool,
}

#[derive(Debug)]
pub(super) struct Line {
    pub at: At,
    pub words: Vec<Word>,
}

impl Line {
    pub fn keyword(&self) -> &str {
        if self.words[0].quoted {
            ""
        } else {
            &self.words[0].text
        }
    }
}

pub(super) fn lines(source: &str) -> Result<Vec<Line>> {
    let mut result = Vec::new();
    for (row, line) in source.lines().enumerate() {
        let mut rest = line.trim_start();
        let loc = |rest: &str| At {
            line: row + 1,
            column: line[..line.len() - rest.len()].chars().count() + 1,
        };
        let mut at = loc(rest);
        let mut words = Vec::new();
        while !rest.is_empty() && !rest.starts_with('#') {
            if rest.starts_with(['{', '}']) {
                if !words.is_empty() {
                    result.push(Line {
                        at,
                        words: std::mem::take(&mut words),
                    });
                }
                result.push(Line {
                    at: loc(rest),
                    words: vec![Word {
                        text: rest[..1].into(),
                        quoted: false,
                    }],
                });
                rest = rest[1..].trim_start();
                at = loc(rest);
                continue;
            }
            if rest.starts_with('"') {
                let start = loc(rest);
                let mut value = String::new();
                let mut chars = rest[1..].chars();
                loop {
                    match chars.next() {
                        Some('"') => break,
                        Some('\\') => match chars.next() {
                            Some(c @ ('"' | '\\')) => value.push(c),
                            _ => return Err(start.error("expected escaped quote or backslash")),
                        },
                        Some(c) => value.push(c),
                        None => return Err(start.error("unterminated quoted argument")),
                    }
                }
                rest = chars.as_str();
                if !rest.is_empty()
                    && !rest.starts_with(char::is_whitespace)
                    && !rest.starts_with(['{', '}', '#'])
                {
                    return Err(start.error("expected whitespace after quoted argument"));
                }
                words.push(Word {
                    text: value,
                    quoted: true,
                });
            } else {
                let n = rest
                    .find(|c: char| c.is_whitespace() || matches!(c, '#' | '{' | '}' | '"'))
                    .unwrap_or(rest.len());
                if rest[n..].starts_with('"') {
                    return Err(loc(rest).error("expected whitespace before quoted argument"));
                }
                words.push(Word {
                    text: rest[..n].into(),
                    quoted: false,
                });
                rest = &rest[n..];
            }
            rest = rest.trim_start();
        }
        if !words.is_empty() {
            result.push(Line { at, words });
        }
    }
    Ok(result)
}

/// Cursor for a single statement. Command arguments use whitespace, except
/// that a parenthesized expression may include internal whitespace.
pub(super) struct Args<'a>(pub &'a [Word]);

impl<'a> Args<'a> {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn peek(&self) -> Option<&'a str> {
        self.0
            .first()
            .filter(|x| !x.quoted)
            .map(|w| w.text.as_str())
    }
    pub fn eat(&mut self, word: &str) -> bool {
        if self.peek() == Some(word) {
            self.0 = &self.0[1..];
            true
        } else {
            false
        }
    }
    pub fn require(&mut self, word: &str) -> Result<()> {
        if self.eat(word) {
            Ok(())
        } else {
            invalid(format!("expected {word:?}"))
        }
    }
    pub fn take(&mut self, what: &str) -> Result<&'a str> {
        let (w, tail) = self
            .0
            .split_first()
            .ok_or_else(|| Error(format!("expected {what}")))?;
        self.0 = tail;
        if w.text.is_empty() {
            return invalid(format!("empty {what}"));
        }
        Ok(&w.text)
    }
    pub fn finish(&self) -> Result<()> {
        if let Some(w) = self.0.first() {
            invalid(format!("unexpected argument {:?}", w.text))
        } else {
            Ok(())
        }
    }
    pub fn expression(&mut self) -> Result<String> {
        let mut depth = 0i32;
        let mut source = String::new();
        loop {
            let item = self.take("expression")?;
            if !source.is_empty() {
                source.push(' ');
            }
            source.push_str(item);
            for c in item.chars() {
                match c {
                    '(' | '[' => depth += 1,
                    ')' | ']' => depth -= 1,
                    _ => {}
                }
            }
            if depth <= 0 {
                return Ok(source);
            }
        }
    }
    pub fn rest(&mut self) -> String {
        let words = std::mem::take(&mut self.0);
        words
            .iter()
            .map(|w| w.text.as_str())
            .collect::<Vec<_>>()
            .join(" ")
    }
}
