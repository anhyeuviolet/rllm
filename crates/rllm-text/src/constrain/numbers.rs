//! Numbers as an answer may write them, free or in a range.
//!
//! A range is checked digit by digit against its bounds as decimals. A reader that takes the
//! number for a double sees the same order: rounding never turns two decimals around, and it can
//! only make them equal, which matters where a bound itself is left out. There the digits are so
//! few that two different decimals are two different doubles.
use super::{
    dfa::{Dfa, NoDfa},
    meter::Meter,
};
use serde_json::Number;
use std::cmp::Ordering::{self, Equal, Greater, Less};

/// Digits before the point. Any such number is one of `i64`, `u64` or a double for every reader.
const WHOLE: u8 = 19;
/// Digits after it.
const PLACES: u8 = 18;
/// Digits in all, where every one of them counts in a double.
const EXACT: u8 = 15;

/// A bound, and whether it belongs to the range.
#[derive(Debug, Clone)]
pub(super) struct Bound {
    negative: bool,
    /// The digits before the point, none for zero.
    whole: Vec<u8>,
    /// Those after it, without zeros at the end.
    places: Vec<u8>,
    pub inside: bool,
}

impl Bound {
    pub fn new(number: &Number, inside: bool) -> Self {
        // `Display` of a double never writes an exponent, and reads back as the same double.
        let text = match (number.as_i64(), number.as_u64(), number.as_f64()) {
            (Some(n), ..) => n.to_string(),
            (_, Some(n), _) => n.to_string(),
            (.., x) => format!("{}", x.unwrap_or_default()),
        };
        let (negative, text) = match text.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, text.as_str()),
        };
        let (whole, places) = text.split_once('.').unwrap_or((text, ""));
        let digits = |text: &str| text.bytes().map(|b| b - b'0').collect::<Vec<u8>>();
        let (whole, places) = (
            digits(whole.trim_start_matches('0')),
            digits(places.trim_end_matches('0')),
        );
        let zero = whole.is_empty() && places.is_empty();
        Self {
            negative: negative && !zero,
            whole,
            places,
            inside,
        }
    }

    fn zero(&self) -> bool {
        self.whole.is_empty() && self.places.is_empty()
    }
}

/// The digits of a number so far, and how they compare with those of the two bounds.
#[derive(Clone, PartialEq, Eq, Hash)]
struct So {
    negative: bool,
    whole: u8,
    /// The first digit was a zero: no other may follow before the point.
    zero: bool,
    /// None before the point.
    places: Option<u8>,
    orders: [Ordering; 2],
    /// The exponent: 0 none, 1 after its `e`, 2 after its sign, then its digits.
    exponent: u8,
}

/// How a number that ends here compares with `bound`, both without their signs.
fn order(so: &So, seen: Ordering, bound: &Bound) -> Ordering {
    let whole = if so.zero { 0 } else { so.whole as usize };
    match so.places {
        None if whole != bound.whole.len() => whole.cmp(&bound.whole.len()),
        None if seen != Equal => seen,
        None if bound.places.is_empty() => Equal,
        None => Less,
        Some(n) if seen == Equal && bound.places.len() > n as usize => Less,
        Some(_) => seen,
    }
}

/// `seen` after one more digit.
fn next_order(so: &So, seen: Ordering, bound: &Bound, digit: u8) -> Ordering {
    let other = match so.places {
        // A whole part that is longer is greater, whatever its digits are: `order` sees to that.
        None => match bound.whole.get(so.whole as usize) {
            Some(&d) => d,
            None if bound.whole.is_empty() && digit == 0 => 0,
            None => return seen,
        },
        Some(n) => bound.places.get(n as usize).copied().unwrap_or(0),
    };
    seen.then(digit.cmp(&other))
}

/// The numbers from `least` to `most`, whole ones if `whole`. Without a bound also with an
/// exponent. Refused with the words of the error.
pub(super) fn range(
    whole: bool,
    least: Option<&Bound>,
    most: Option<&Bound>,
    limit: usize,
    meter: &Meter,
) -> Result<Dfa, String> {
    let free = !whole && least.is_none() && most.is_none();
    // A bound out of reach either holds for every number, or for none.
    let far = |b: &&Bound| b.whole.len() > WHOLE as usize;
    let (least, least_far) = (least.filter(|b| !far(b)), least.filter(far));
    let (most, most_far) = (most.filter(|b| !far(b)), most.filter(far));
    if least_far.is_some_and(|b| !b.negative) || most_far.is_some_and(|b| b.negative) {
        return Err(format!("a bound with more than {WHOLE} digits"));
    }
    let digits = |b: &Bound| b.whole.len() + b.places.len();
    let mut open = [least, most].into_iter().flatten();
    if open.clone().any(|b| b.places.len() > PLACES as usize) {
        return Err(format!(
            "a bound with more than {PLACES} digits after the point"
        ));
    }
    // Only where a bound is left out must no two decimals be the same double.
    let exact = !whole && open.clone().any(|b| !b.inside && !b.zero());
    if exact && open.any(|b| !b.inside && digits(b) > EXACT as usize) {
        return Err(format!("an exclusive bound with more than {EXACT} digits"));
    }
    // For a sign, the bounds of the digits without it: at least the first, at most the second.
    // None where no number of that sign is in the range.
    let sides = |negative: bool| -> Option<[Option<&Bound>; 2]> {
        let (near, far) = match negative {
            false => (least, most),
            true => (most, least),
        };
        match far {
            Some(b) if b.negative != negative && !b.zero() => return None,
            Some(b) if b.zero() && !b.inside => return None,
            _ => {}
        }
        // One of the other sign holds for all of these.
        let near = near.filter(|b| b.negative == negative || b.zero());
        Some([near, far])
    };
    let bounds = [sides(false), sides(true)];
    let start: Option<So> = None;
    Dfa::explore(
        start,
        limit,
        meter,
        |_| 0,
        |so, out| {
            let fresh = |negative| So {
                negative,
                whole: 0,
                zero: false,
                places: None,
                orders: [Equal; 2],
                exponent: 0,
            };
            let so = match so {
                Some(so) => so.clone(),
                None => {
                    if bounds[1].is_some() {
                        out.push((b'-', b'-', Some(fresh(true))));
                    }
                    if bounds[0].is_none() {
                        return Ok(false);
                    }
                    fresh(false)
                }
            };
            let [near, far] = bounds[so.negative as usize].expect("only signs in the range");
            let mut to = |low: u8, high: u8, so: So| out.push((low, high, Some(so)));
            if so.exponent > 0 {
                if so.exponent == 1 {
                    for sign in *b"+-" {
                        to(
                            sign,
                            sign,
                            So {
                                exponent: 2,
                                ..so.clone()
                            },
                        );
                    }
                }
                // Two digits at most, so that the number is finite.
                if so.exponent < 4 {
                    let exponent = so.exponent.max(2) + 1;
                    to(
                        b'0',
                        b'9',
                        So {
                            exponent,
                            ..so.clone()
                        },
                    );
                }
                return Ok(so.exponent > 2);
            }
            let used = so.whole + so.places.unwrap_or(0);
            let more = match so.places {
                None => !so.zero && so.whole < WHOLE,
                Some(n) => n < PLACES,
            } && (!exact || used < EXACT);
            for digit in (0..=9u8).filter(|_| more) {
                let mut next = so.clone();
                for (seen, bound) in next.orders.iter_mut().zip([near, far]) {
                    if let Some(bound) = bound {
                        *seen = next_order(&so, *seen, bound, digit);
                    }
                }
                match &mut next.places {
                    Some(n) => *n += 1,
                    None => {
                        next.zero = so.whole == 0 && digit == 0;
                        next.whole += 1;
                    }
                }
                to(b'0' + digit, b'0' + digit, next);
            }
            if so.places.is_none() && so.whole > 0 && !whole {
                // The whole parts are compared once and for all.
                let mut next = so.clone();
                for (seen, bound) in next.orders.iter_mut().zip([near, far]) {
                    if let Some(bound) = bound {
                        let len = if so.zero { 0 } else { so.whole as usize };
                        *seen = len.cmp(&bound.whole.len()).then(*seen);
                    }
                }
                next.places = Some(0);
                to(b'.', b'.', next);
            }
            let ends = so.whole > 0 && so.places != Some(0);
            if ends && free {
                for e in *b"Ee" {
                    to(
                        e,
                        e,
                        So {
                            exponent: 1,
                            ..so.clone()
                        },
                    );
                }
            }
            let fits = |bound: Option<&Bound>, seen: Ordering, wanted: Ordering| {
                bound.is_none_or(|bound| match order(&so, seen, bound) {
                    Equal => bound.inside,
                    other => other == wanted,
                })
            };
            Ok(ends && fits(near, so.orders[0], Greater) && fits(far, so.orders[1], Less))
        },
    )
    .map_err(|e| match e {
        NoDfa::Empty => "no number is in the range".into(),
        NoDfa::TooLarge => "a range that takes too many states".into(),
        NoDfa::Spent(why) => why.why().into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn accepts(dfa: &Dfa, text: &str) -> bool {
        let end = text.bytes().try_fold(0, |s, b| dfa.step(s, b));
        end.is_some_and(|s| dfa.accepts(s))
    }
    fn bound(value: &Value, inside: bool) -> Option<Bound> {
        match value {
            Value::Number(n) => Some(Bound::new(n, inside)),
            _ => None,
        }
    }

    #[test]
    fn a_range_holds_its_numbers_and_no_others() {
        let numbers = [
            "0",
            "-0",
            "1",
            "-1",
            "5",
            "-5",
            "9",
            "10",
            "-10",
            "11",
            "99",
            "100",
            "101",
            "-99",
            "250",
            "0.0",
            "-0.0",
            "0.1",
            "0.5",
            "0.50",
            "0.49",
            "0.499999",
            "0.500001",
            "-0.5",
            "-0.51",
            "1.0",
            "0.999",
            "1.01",
            "10.5",
            "123.456",
            "-7.25",
            "9223372036854775807",
            "4.999",
            "5.0",
            "5.1",
        ];
        let ends = [
            json!(null),
            json!(0),
            json!(1),
            json!(-1),
            json!(5),
            json!(10),
            json!(-10),
            json!(100),
            json!(0.5),
            json!(-0.5),
            json!(1.0),
            json!(123.456),
            json!(-7.25),
            json!(1e300),
            json!(-1e300),
        ];
        for whole in [false, true] {
            for low in &ends {
                for high in &ends {
                    for inside in [(true, true), (true, false), (false, true)] {
                        let (least, most) = (bound(low, inside.0), bound(high, inside.1));
                        let dfa =
                            range(whole, least.as_ref(), most.as_ref(), 10_000, &Meter::new());
                        for text in numbers {
                            let x: f64 = text.parse().unwrap();
                            let above = low.as_f64().is_none_or(|b| x > b || inside.0 && x == b);
                            let below = high.as_f64().is_none_or(|b| x < b || inside.1 && x == b);
                            let wanted = above && below && !(whole && text.contains('.'));
                            // One out of reach is refused, not empty.
                            let found = dfa.as_ref().is_ok_and(|dfa| accepts(dfa, text));
                            if text.len() > 15 && !whole && wanted {
                                // Beside an exclusive bound such a number is not written.
                                continue;
                            }
                            assert_eq!(
                                found, wanted,
                                "{text} in {low}..{high} {inside:?} whole {whole}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn free_numbers_are_those_of_json_that_are_finite() {
        let free = range(false, None, None, 10_000, &Meter::new()).unwrap();
        let whole = range(true, None, None, 10_000, &Meter::new()).unwrap();
        for (text, number, integer) in [
            ("0", true, true),
            ("-12", true, true),
            ("1234567890123456789", true, true),
            ("12345678901234567890", false, false),
            ("01", false, false),
            ("-", false, false),
            ("1.", false, false),
            (".5", false, false),
            ("1.50", true, false),
            ("1e5", true, false),
            ("1E-07", true, false),
            ("1e+", false, false),
            ("1e999", false, false),
            ("+1", false, false),
        ] {
            assert_eq!(accepts(&free, text), number, "{text}");
            assert_eq!(accepts(&whole, text), integer, "{text}");
        }
    }

    #[test]
    fn what_a_double_cannot_tell_apart_is_refused_or_not_written() {
        let below = bound(&json!(0.1), false);
        let dfa = range(false, None, below.as_ref(), 10_000, &Meter::new()).unwrap();
        assert!(accepts(&dfa, "0.0999999999999"));
        // This one reads back as 0.1.
        assert!(!accepts(&dfa, "0.09999999999999999999"));
        let error = range(
            false,
            bound(&json!(0.123_456_789_012_345_68), false).as_ref(),
            None,
            10_000,
            &Meter::new(),
        );
        assert!(error.unwrap_err().contains("exclusive"));
        let none = range(
            true,
            bound(&json!(5), false).as_ref(),
            bound(&json!(6), false).as_ref(),
            10_000,
            &Meter::new(),
        );
        assert!(none.unwrap_err().contains("no number"));
        let huge = range(
            true,
            bound(&json!(1e30), true).as_ref(),
            None,
            10_000,
            &Meter::new(),
        );
        assert!(huge.unwrap_err().contains("more than 19 digits"));
    }
}
