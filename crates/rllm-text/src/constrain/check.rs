//! Whether a value fits a JSON Schema, for tests alone. It shares no code with the compiler: it
//! reads the schema as the specification says it, `oneOf` as exactly one and `additionalProperties`
//! as any where it is not there. A keyword that it does not know is a mistake of the test.
use serde_json::Value;

/// What does not fit, or nothing. `matches`: whether a text matches a pattern.
pub fn misfit(
    root: &Value,
    schema: &Value,
    value: &Value,
    matches: &dyn Fn(&str, &str) -> bool,
) -> Option<String> {
    let again = |schema: &Value, value: &Value| misfit(root, schema, value, matches);
    let wrong = |what: &str| Some(format!("{value} against {what} of {schema}"));
    let rules = match schema {
        Value::Bool(true) => return None,
        Value::Bool(false) => return wrong("false"),
        Value::Object(rules) => rules,
        _ => panic!("no schema: {schema}"),
    };
    let same =
        |a: &Value, b: &Value| a == b || a.is_number() && b.is_number() && a.as_f64() == b.as_f64();
    let is = |name: &str| match name {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "integer" => value.as_f64().is_some_and(|x| x.fract() == 0.),
        "number" => value.is_number(),
        "string" => value.is_string(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => panic!("no type: {name}"),
    };
    for (key, rule) in rules {
        let number = |fits: fn(f64, f64) -> bool| {
            value
                .as_f64()
                .is_none_or(|x| fits(x, rule.as_f64().unwrap()))
        };
        let length = |n: Option<usize>, fits: fn(usize, usize) -> bool| {
            n.is_none_or(|n| fits(n, rule.as_f64().unwrap() as usize))
        };
        let chars = value.as_str().map(|s| s.chars().count());
        let items = value.as_array();
        let fits = match key.as_str() {
            "title" | "description" | "default" | "examples" | "$schema" | "$defs"
            | "definitions" | "$comment" | "$id" | "format" => true,
            "type" => match rule {
                Value::Array(all) => all.iter().any(|name| is(name.as_str().unwrap())),
                one => is(one.as_str().unwrap()),
            },
            "enum" => rule.as_array().unwrap().iter().any(|one| same(one, value)),
            "const" => same(rule, value),
            "minimum" => number(|x, y| x >= y),
            "maximum" => number(|x, y| x <= y),
            "exclusiveMinimum" => number(|x, y| x > y),
            "exclusiveMaximum" => number(|x, y| x < y),
            "minLength" => length(chars, |n, m| n >= m),
            "maxLength" => length(chars, |n, m| n <= m),
            "minItems" => length(items.map(Vec::len), |n, m| n >= m),
            "maxItems" => length(items.map(Vec::len), |n, m| n <= m),
            "pattern" => value
                .as_str()
                .is_none_or(|s| matches(rule.as_str().unwrap(), s)),
            "required" => value.as_object().is_none_or(|o| {
                let names = rule.as_array().unwrap();
                names
                    .iter()
                    .all(|name| o.contains_key(name.as_str().unwrap()))
            }),
            "propertyNames" => value.as_object().is_none_or(|o| {
                o.keys()
                    .all(|name| again(rule, &name.as_str().into()).is_none())
            }),
            "properties" => {
                for (name, schema) in rule.as_object().unwrap() {
                    if let Some(why) = value.get(name).and_then(|value| again(schema, value)) {
                        return Some(why);
                    }
                }
                true
            }
            "additionalProperties" => {
                let listed = rules.get("properties").and_then(Value::as_object);
                for (name, value) in value.as_object().into_iter().flatten() {
                    if !listed.is_some_and(|l| l.contains_key(name))
                        && let Some(why) = again(rule, value)
                    {
                        return Some(why);
                    }
                }
                true
            }
            "prefixItems" => {
                let pairs = rule
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(items.into_iter().flatten());
                if let Some(why) = pairs
                    .into_iter()
                    .find_map(|(schema, value)| again(schema, value))
                {
                    return Some(why);
                }
                true
            }
            "items" => {
                let first = rules
                    .get("prefixItems")
                    .and_then(Value::as_array)
                    .map_or(0, Vec::len);
                let mut rest = items.into_iter().flatten().skip(first);
                if let Some(why) = rest.find_map(|value| again(rule, value)) {
                    return Some(why);
                }
                true
            }
            "anyOf" => rule
                .as_array()
                .unwrap()
                .iter()
                .any(|one| again(one, value).is_none()),
            "oneOf" => {
                let all = rule.as_array().unwrap().iter();
                all.filter(|one| again(one, value).is_none()).count() == 1
            }
            "allOf" => rule
                .as_array()
                .unwrap()
                .iter()
                .all(|one| again(one, value).is_none()),
            "$ref" => {
                let to = root
                    .pointer(rule.as_str().unwrap().trim_start_matches('#'))
                    .unwrap();
                if let Some(why) = again(to, value) {
                    return Some(why);
                }
                true
            }
            other => panic!("the check does not know {other}"),
        };
        if !fits {
            return wrong(key);
        }
    }
    None
}
