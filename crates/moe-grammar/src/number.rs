//! Numbers, byte by byte.
//!
//! Without bounds a number is any JSON number of limited length. With bounds
//! it is written without an exponent, and a digit is only accepted if some
//! continuation lies within the bounds, so generation never gets stuck.

/// Digits before the decimal point.
const WHOLE_DIGITS: u8 = 20;
/// Digits after the decimal point, without bounds.
const FREE_FRACTION_DIGITS: u8 = 30;
/// Digits of the exponent.
const EXPONENT_DIGITS: u8 = 2;
/// Digits after the decimal point, with bounds.
const FRACTION_DIGITS: u8 = 15;

/// What has been read of a number without bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Free {
    Minus,
    Zero,
    Whole(u8),
    Point,
    Fraction(u8),
    E,
    ESign,
    Exponent(u8),
}

impl Free {
    pub fn start(byte: u8) -> Option<Self> {
        match byte {
            b'-' => Some(Self::Minus),
            b'0' => Some(Self::Zero),
            b'1'..=b'9' => Some(Self::Whole(1)),
            _ => None,
        }
    }

    pub fn step(self, byte: u8, integer: bool) -> Option<Self> {
        Some(match (self, byte) {
            (Self::Minus, b'0') if !integer => Self::Zero,
            (Self::Minus, b'1'..=b'9') => Self::Whole(1),
            (Self::Whole(n), b'0'..=b'9') if n < WHOLE_DIGITS => Self::Whole(n + 1),
            (Self::Zero | Self::Whole(_), b'.') if !integer => Self::Point,
            (Self::Zero | Self::Whole(_) | Self::Fraction(_), b'e' | b'E') if !integer => Self::E,
            (Self::Point, b'0'..=b'9') => Self::Fraction(1),
            (Self::Fraction(n), b'0'..=b'9') if n < FREE_FRACTION_DIGITS => Self::Fraction(n + 1),
            (Self::E, b'+' | b'-') => Self::ESign,
            (Self::E | Self::ESign, b'0'..=b'9') => Self::Exponent(1),
            (Self::Exponent(n), b'0'..=b'9') if n < EXPONENT_DIGITS => Self::Exponent(n + 1),
            _ => return None,
        })
    }

    pub fn complete(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::Whole(_) | Self::Fraction(_) | Self::Exponent(_)
        )
    }
}

/// The numbers between two bounds, both included, in units of the last digit
/// after the decimal point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Bounds {
    integer: bool,
    low: i128,
    high: i128,
}

/// What has been read of a number with bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct Bounded {
    negative: bool,
    /// Value of the digits read so far, without the sign.
    value: i128,
    /// Digits read before the decimal point.
    whole: u8,
    /// Digits read after the decimal point, once that was read.
    fraction: Option<u8>,
}

/// A limit from a schema, as written there.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limit<'a> {
    pub text: &'a str,
    /// The limit itself is not allowed.
    pub exclusive: bool,
}

impl Bounds {
    /// `None` if no number lies within the limits.
    pub fn new(integer: bool, low: &[Limit<'_>], high: &[Limit<'_>]) -> Option<Self> {
        let digits = if integer { 0 } else { FRACTION_DIGITS };
        let largest = 10i128.pow(u32::from(WHOLE_DIGITS + digits)) - 1;
        let mut bounds = Self {
            integer,
            low: -largest,
            high: largest,
        };
        for limit in low {
            let mut at = limit.text;
            let next;
            // Readers round a number to a double, which must not reach an
            // excluded limit. Integers are compared exactly.
            if limit.exclusive && !integer {
                next = format!("{:.1074}", limit.text.parse::<f64>().ok()?.next_up());
                at = &next;
            }
            let (floor, exact) = scaled(at, digits);
            let step = !exact || (limit.exclusive && integer);
            bounds.low = bounds.low.max(floor + i128::from(step));
        }
        for limit in high {
            let mut at = limit.text;
            let next;
            if limit.exclusive && !integer {
                next = format!("{:.1074}", limit.text.parse::<f64>().ok()?.next_down());
                at = &next;
            }
            let (floor, exact) = scaled(at, digits);
            let step = exact && limit.exclusive && integer;
            bounds.high = bounds.high.min(floor - i128::from(step));
        }
        (bounds.low <= bounds.high).then_some(bounds)
    }

    /// The absolute values allowed after a sign; empty if the first is larger.
    fn sizes(&self, negative: bool) -> (i128, i128) {
        if negative {
            // An integer is never written as "-0".
            let smallest = i128::from(self.integer);
            ((-self.high).max(smallest), -self.low)
        } else {
            (self.low.max(0), self.high)
        }
    }

    fn unit(&self) -> i128 {
        if self.integer {
            1
        } else {
            10i128.pow(u32::from(FRACTION_DIGITS))
        }
    }

    pub fn start(&self, byte: u8) -> Option<Bounded> {
        let state = Bounded {
            negative: byte == b'-',
            value: 0,
            whole: 0,
            fraction: None,
        };
        if byte == b'-' {
            let (low, high) = self.sizes(true);
            (low <= high).then_some(state)
        } else {
            self.step(state, byte)
        }
    }

    pub fn step(&self, state: Bounded, byte: u8) -> Option<Bounded> {
        let (low, high) = self.sizes(state.negative);
        let meets = |first: i128, count: i128| first <= high && first + count > low;
        let unit = self.unit();
        match (byte, state.fraction) {
            (b'.', None) if !self.integer && state.whole > 0 => {
                meets(state.value, unit).then_some(Bounded {
                    fraction: Some(0),
                    ..state
                })
            }
            (b'0'..=b'9', None) => {
                // No digit may follow a leading zero.
                if state.whole == WHOLE_DIGITS || (state.whole > 0 && state.value == 0) {
                    return None;
                }
                let next = Bounded {
                    value: state.value * 10 + i128::from(byte - b'0') * unit,
                    whole: state.whole + 1,
                    ..state
                };
                let more = if next.value == 0 {
                    0
                } else {
                    WHOLE_DIGITS - next.whole
                };
                let mut span = 1;
                for _ in 0..=more {
                    if meets(next.value * span, unit * span) {
                        return Some(next);
                    }
                    span *= 10;
                }
                None
            }
            (b'0'..=b'9', Some(n)) if n < FRACTION_DIGITS => {
                let span = 10i128.pow(u32::from(FRACTION_DIGITS - n - 1));
                let value = state.value + i128::from(byte - b'0') * span;
                meets(value, span).then_some(Bounded {
                    value,
                    fraction: Some(n + 1),
                    ..state
                })
            }
            _ => None,
        }
    }

    pub fn complete(&self, state: Bounded) -> bool {
        let (low, high) = self.sizes(state.negative);
        state.whole > 0 && state.fraction != Some(0) && (low..=high).contains(&state.value)
    }
}

/// `text * 10^digits` rounded down, and whether that is exact. Far beyond the
/// range of [`Bounds`] the result is only large. `text` is a JSON number.
fn scaled(text: &str, digits: u8) -> (i128, bool) {
    const HUGE: i128 = 10i128.pow(37);
    let (negative, text) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let (mantissa, exponent) = text.split_once(['e', 'E']).unwrap_or((text, "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all: Vec<u8> = whole
        .bytes()
        .chain(fraction.bytes())
        .skip_while(|&b| b == b'0')
        .collect();
    if all.is_empty() {
        return (0, true);
    }
    let exponent = exponent
        .parse::<i64>()
        .unwrap_or(if exponent.starts_with('-') {
            i64::MIN / 2
        } else {
            i64::MAX / 2
        });
    // Digits of the result.
    let kept = (exponent.clamp(i64::MIN / 2, i64::MAX / 2) + i64::from(digits))
        .saturating_add(all.len() as i64 - fraction.len() as i64);
    let (size, exact) = if kept > 37 {
        (HUGE, true)
    } else {
        let kept = usize::try_from(kept).unwrap_or(0);
        let digit = |i: usize| i128::from(all.get(i).map_or(0, |b| b - b'0'));
        let size = (0..kept).fold(0, |sum, i| sum * 10 + digit(i));
        (size, all.iter().skip(kept).all(|&b| b == b'0'))
    };
    if negative {
        (-size - i128::from(!exact), exact)
    } else {
        (size, exact)
    }
}

/// Whether a JSON number is a whole number.
pub(crate) fn is_whole(text: &str) -> bool {
    scaled(text, 0).1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scales_and_rounds_down() {
        for (text, digits, expected) in [
            ("0", 0, (0, true)),
            ("-0.0e9", 3, (0, true)),
            ("12", 2, (1200, true)),
            ("1.25", 1, (12, false)),
            ("-1.25", 1, (-13, false)),
            ("-1.20", 1, (-12, true)),
            ("125e-2", 2, (125, true)),
            ("0.001e3", 0, (1, true)),
            ("1e-999999999999999999999", 9, (0, false)),
            ("-1e-30", 9, (-1, false)),
        ] {
            assert_eq!(scaled(text, digits), expected, "{text}");
        }
        assert!(scaled("1e999999999999999999999", 0).0 > 10i128.pow(36));
        assert!(scaled("-1e40", 0).0 < -(10i128.pow(36)));
    }

    /// Every text over the alphabet up to a length, against the plain rule:
    /// accepted exactly if a longer text of the enumeration is complete, and
    /// complete exactly if the value lies within the bounds.
    fn check(integer: bool, low: Option<Limit<'_>>, high: Option<Limit<'_>>) {
        let bounds = Bounds::new(integer, low.as_slice(), high.as_slice()).unwrap();
        let fits = |text: &str| {
            let digits = text.strip_prefix('-').unwrap_or(text);
            let shape = serde_json::from_str::<serde_json::Value>(text).is_ok()
                && !(integer && (text.contains('.') || text == "-0"))
                && !digits.is_empty();
            shape && {
                let value: f64 = text.parse().unwrap();
                let limit = |l: Limit<'_>| l.text.parse::<f64>().unwrap();
                low.is_none_or(|l| value > limit(l) || (!l.exclusive && value == limit(l)))
                    && high.is_none_or(|l| value < limit(l) || (!l.exclusive && value == limit(l)))
            }
        };
        const DEPTH: usize = 5;
        let mut level: Vec<(String, Option<Bounded>)> = vec![(String::new(), None)];
        let mut seen: Vec<(String, Option<Bounded>)> = Vec::new();
        for depth in 0..DEPTH {
            let mut next = Vec::new();
            for (text, state) in &level {
                for byte in *b"-.0123456789" {
                    let state = match state {
                        None if text.is_empty() => bounds.start(byte),
                        None => None,
                        Some(state) => bounds.step(*state, byte),
                    };
                    let mut text = text.clone();
                    text.push(char::from(byte));
                    seen.push((text.clone(), state));
                    // Refused texts are followed two more levels, to see that
                    // nothing that fits begins with them.
                    if state.is_some() || depth < 3 {
                        next.push((text, state));
                    }
                }
            }
            level = next;
        }
        let mut good: Vec<&str> = Vec::new();
        for (text, state) in &seen {
            let complete = state.is_some_and(|s| bounds.complete(s));
            assert_eq!(complete, fits(text), "{text} {bounds:?}");
            if complete {
                good.push(text);
            }
        }
        good.sort_unstable();
        for (text, state) in seen.iter().filter(|(text, _)| text.len() <= 3) {
            let at = good.partition_point(|g| *g < text.as_str());
            let expected = good.get(at).is_some_and(|g| g.starts_with(text.as_str()));
            assert_eq!(state.is_some(), expected, "{text} {bounds:?}");
        }
    }

    #[test]
    fn bounded_numbers_match_enumeration() {
        let limit = |text, exclusive| Some(Limit { text, exclusive });
        check(true, limit("0", false), limit("0", false));
        check(true, limit("-5", false), limit("17", false));
        check(true, limit("-5", true), limit("17", true));
        check(true, limit("95", false), limit("105", false));
        check(true, limit("-120", false), limit("-7", false));
        check(true, limit("0.5", true), limit("9.99", true));
        check(true, limit("1", false), None);
        check(true, None, limit("-1", true));
        check(false, limit("0", false), limit("1", false));
        check(false, limit("0", true), limit("1", true));
        check(false, limit("-0.5", false), limit("12.25", false));
        check(false, limit("-1.5e1", false), limit("-2", true));
        check(false, limit("0.05", false), limit("0.07", false));
        check(false, None, limit("3.5", false));
    }

    #[test]
    fn excluded_limits_survive_rounding() {
        let one = Limit {
            text: "1",
            exclusive: true,
        };
        let bounds = Bounds::new(false, &[], &[one]).unwrap();
        // The largest text the bounds admit, greedily.
        let mut text = "0.".to_owned();
        let mut state = bounds.step(bounds.start(b'0').unwrap(), b'.').unwrap();
        while let Some((byte, next)) = (b'0'..=b'9')
            .rev()
            .find_map(|b| Some((b, bounds.step(state, b)?)))
        {
            state = next;
            text.push(char::from(byte));
        }
        assert!(
            text.len() > 15 && text.parse::<f64>().unwrap() < 1.0,
            "{text}"
        );
    }

    #[test]
    fn empty_ranges_are_refused() {
        let limit = |text| Limit {
            text,
            exclusive: false,
        };
        assert!(Bounds::new(true, &[limit("0.1")], &[limit("0.9")]).is_none());
        assert!(Bounds::new(false, &[limit("2")], &[limit("1")]).is_none());
        assert!(Bounds::new(true, &[limit("1e30")], &[]).is_none());
        assert!(Bounds::new(true, &[limit("-1e400")], &[limit("1e400")]).is_some());
    }

    #[test]
    fn free_numbers_are_json_numbers() {
        let mut level = vec![(String::new(), None)];
        for _ in 0..5 {
            let mut next = Vec::new();
            for (text, state) in &level {
                for byte in *b"-+.eE019" {
                    let text = format!("{text}{}", char::from(byte));
                    let state: Option<Free> = match state {
                        None if text.len() == 1 => Free::start(byte),
                        None => None,
                        Some(state) => Free::step(*state, byte, false),
                    };
                    let exponent = text.split(['e', 'E']).nth(1).unwrap_or("");
                    let digits = exponent.trim_start_matches(['+', '-']).len();
                    let valid = serde_json::from_str::<serde_json::Value>(&text).is_ok()
                        && digits <= usize::from(EXPONENT_DIGITS);
                    assert_eq!(state.is_some_and(Free::complete), valid, "{text}");
                    next.push((text, state));
                }
            }
            level = next;
        }
    }
}
