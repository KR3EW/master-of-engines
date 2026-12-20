//! Parses lines of the form `key = value` into a typed configuration.
//!
//! Blank lines and lines starting with `#` are ignored. Unknown keys are errors, so a typo
//! in a configuration file does not pass silently.

use std::collections::HashSet;
use std::fmt;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub name: String,
    pub workers: u16,
    pub timeout: Duration,
    pub verbose: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            name: String::from("default"),
            workers: 4,
            timeout: Duration::from_secs(30),
            verbose: false,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum ParseError {
    MissingEquals { line: usize },
    UnknownKey { line: usize, key: String },
    DuplicateKey { line: usize, key: String },
    InvalidValue { line: usize, key: String, value: String },
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ParseError::MissingEquals { line } => write!(f, "line {line}: expected `key = value`"),
            ParseError::UnknownKey { line, key } => write!(f, "line {line}: unknown key `{key}`"),
            ParseError::DuplicateKey { line, key } => {
                write!(f, "line {line}: key `{key}` appears twice")
            }
            ParseError::InvalidValue { line, key, value } => {
                write!(f, "line {line}: `{value}` is not a valid value for `{key}`")
            }
        }
    }
}

impl std::error::Error for ParseError {}

fn parse_bool(text: &str) -> Option<bool> {
    match text {
        "true" | "yes" | "on" => Some(true),
        "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Parses a duration such as `250ms`, `30s` or `5m`.
fn parse_duration(text: &str) -> Option<Duration> {
    let split = text.find(|c: char| !c.is_ascii_digit())?;
    let (digits, unit) = text.split_at(split);
    let amount: u64 = digits.parse().ok()?;
    match unit {
        "ms" => Some(Duration::from_millis(amount)),
        "s" => Some(Duration::from_secs(amount)),
        "m" => Some(Duration::from_secs(amount.checked_mul(60)?)),
        _ => None,
    }
}

pub fn parse(input: &str) -> Result<Config, ParseError> {
    let mut config = Config::default();
    let mut seen: HashSet<&str> = HashSet::new();

    for (index, raw) in input.lines().enumerate() {
        let line = index + 1;
        let text = raw.trim();
        if text.is_empty() || text.starts_with('#') {
            continue;
        }
        let (key, value) = text
            .split_once('=')
            .map(|(k, v)| (k.trim(), v.trim()))
            .ok_or(ParseError::MissingEquals { line })?;
        if !seen.insert(key) {
            return Err(ParseError::DuplicateKey {
                line,
                key: key.to_string(),
            });
        }
        let invalid = || ParseError::InvalidValue {
            line,
            key: key.to_string(),
            value: value.to_string(),
        };
        match key {
            "name" => config.name = value.to_string(),
            "workers" => {
                config.workers = value.parse().ok().filter(|&n| n > 0).ok_or_else(invalid)?
            }
            "timeout" => config.timeout = parse_duration(value).ok_or_else(invalid)?,
            "verbose" => config.verbose = parse_bool(value).ok_or_else(invalid)?,
            _ => {
                return Err(ParseError::UnknownKey {
                    line,
                    key: key.to_string(),
                });
            }
        }
    }
    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_a_complete_file() {
        let config = parse("# service\nname = ingest\nworkers = 12\ntimeout = 250ms\nverbose = yes\n");
        assert_eq!(
            config,
            Ok(Config {
                name: "ingest".into(),
                workers: 12,
                timeout: Duration::from_millis(250),
                verbose: true,
            })
        );
    }

    #[test]
    fn reports_the_line_of_an_error() {
        assert_eq!(
            parse("name = a\n\nworkrs = 3\n"),
            Err(ParseError::UnknownKey { line: 3, key: "workrs".into() })
        );
        assert_eq!(parse("workers = 0"), Err(ParseError::InvalidValue {
            line: 1,
            key: "workers".into(),
            value: "0".into(),
        }));
    }
}
