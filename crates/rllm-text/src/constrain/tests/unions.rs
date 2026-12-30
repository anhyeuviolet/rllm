//! Unions whose members begin alike, against the check that takes or refuses them (`crowds.rs`):
//! every member of one that is taken can be written to its end, by the bytes and by the tokens
//! that the model writes, and no way is lost.
use super::*;

fn byte_id(b: u8) -> u32 {
    static IDS: OnceLock<Vec<u32>> = OnceLock::new();
    IDS.get_or_init(|| {
        let at = |b: u8| tokenizer().ordinary().position(|t| t == [b]);
        (0..=255u8)
            .map(|b| at(b).map_or(u32::MAX, |at| at as u32))
            .collect()
    })[b as usize]
}

/// Follows a text to its end by the bytes, and as the engine does: by the tokens of the model, with
/// a mask before each. What went wrong, if anything did.
fn follow(start: &Matcher, text: &str) -> Result<(), String> {
    let mut m = start.clone();
    for (i, b) in text.bytes().enumerate() {
        m.push(byte_id(b), &[b])
            .map_err(|e| format!("{:?}: {}", &text[..=i], e.0))?;
    }
    if !m.complete() || m.lost() > 0 {
        return Err(format!("complete={} lost={}", m.complete(), m.lost()));
    }
    let mut m = start.clone();
    for id in tokenizer().encode(text, false).unwrap() {
        let allowed = m.mask(&mut MAX_WORK.clone()).allows(id);
        let bytes = tokenizer().token_bytes(id).unwrap();
        m.push(id, bytes).map_err(|e| {
            let token = String::from_utf8_lossy(bytes);
            format!("token {token:?} allowed={allowed}: {}", e.0)
        })?;
    }
    match m.complete() && m.lost() == 0 {
        true => Ok(()),
        false => Err(format!(
            "by tokens complete={} lost={}",
            m.complete(),
            m.lost()
        )),
    }
}

/// The largest number of members up to `top` that is taken, and why the next is not.
fn largest(top: usize, of: &dyn Fn(usize) -> Value) -> (usize, String) {
    let (mut low, mut high, mut why) = (1, top + 1, String::new());
    while low + 1 < high {
        let middle = (low + high) / 2;
        match Grammar::json_schema(&of(middle)) {
            Ok(_) => low = middle,
            Err(e) => (high, why) = (middle, e.why),
        }
    }
    (low, why)
}

fn union(of: impl Fn(usize) -> Value, n: usize) -> Value {
    json!({"anyOf": (0..n).map(of).collect::<Vec<_>>()})
}

/// An object that says what it is after two fields that all have.
fn last(i: usize) -> Value {
    json!({"type": "object", "required": ["a", "b", format!("k{i}")], "properties": {
        "a": {"type": "string"}, "b": {"type": "integer"}, (format!("k{i}")): {"type": "boolean"}}})
}
fn last_text(i: usize) -> String {
    format!("{{\"a\": \"some text\", \"b\": 12, \"k{i}\": true}}")
}
/// One that says it first.
fn first(i: usize) -> Value {
    json!({"type": "object", "required": ["type", "value"], "properties": {
        "type": {"const": format!("kind_{i}")}, "value": {"type": "integer"}}})
}
fn first_text(i: usize) -> String {
    format!("{{\"type\": \"kind_{i}\", \"value\": 12}}")
}

/// Members behind `$ref`, as items of an array, as a field, in a union of unions, in a tool.
#[test]
fn a_union_keeps_its_members_wherever_it_is() {
    type Shape = (
        &'static str,
        fn(usize) -> Value,
        fn(String) -> String,
        fn(usize) -> String,
    );
    let shapes: [Shape; 9] = [
        ("alone", |n| union(last, n), |t| t, last_text),
        (
            "behind $ref",
            |n| {
                let defs = (0..n).map(|i| (format!("m{i}"), last(i)));
                let mut all = union(|i| json!({"$ref": format!("#/$defs/m{i}")}), n);
                all["$defs"] = Value::Object(defs.collect());
                all
            },
            |t| t,
            last_text,
        ),
        (
            "items",
            |n| json!({"type": "array", "items": union(last, n)}),
            |t| format!("[{t}, {t}, {t}]"),
            last_text,
        ),
        (
            "items, the kind first",
            |n| json!({"type": "array", "items": union(first, n)}),
            |t| format!("[{t}, {t}]"),
            first_text,
        ),
        (
            "items on lines, the kind first",
            |n| json!({"type": "array", "items": union(first, n)}),
            |t| {
                let t = t.replace("{", "{\n    ").replace(", ", ",\n    ");
                let t = t.replace("}", "\n  }");
                format!("[\n  {t},\n  {t}\n]")
            },
            first_text,
        ),
        (
            "items without blanks, the kind first",
            |n| json!({"type": "array", "items": union(first, n)}),
            |t| {
                let t = t.replace(' ', "");
                format!("[{t},{t}]")
            },
            first_text,
        ),
        (
            "a field",
            |n| {
                json!({"type": "object", "properties": {"x": {"type": "integer"},
                "u": union(first, n), "z": {"type": "string"}}})
            },
            |t| format!("{{\"u\": {t}, \"z\": \"\"}}"),
            first_text,
        ),
        (
            "the values of a map",
            |n| json!({"type": "object", "additionalProperties": union(last, n)}),
            |t| format!("{{\"u\": {t}, \"z\": {t}}}"),
            last_text,
        ),
        (
            "a union of unions",
            |n| {
                let all: Vec<_> = (0..n).map(last).collect();
                json!({"anyOf": all.chunks(10).map(|c| json!({"anyOf": c})).collect::<Vec<_>>()})
            },
            |t| t,
            last_text,
        ),
    ];
    for (name, of, wrap, text) in shapes {
        let (most, why) = largest(512, &of);
        println!("UNION {name}: at most {most}, then {why}");
        assert!(most >= 250, "{name}: {most}");
        // The largest that are taken, where a step has the most to do.
        for n in (most - 8..=most).chain([most / 2]) {
            let start = matcher(Grammar::json_schema(&of(n)).unwrap());
            for i in [0, n / 2, n - 1] {
                let fate = follow(&start, &wrap(text(i)));
                assert_eq!(fate, Ok(()), "{name}: {i} of {n}");
            }
        }
    }
    // As the parameter of a tool.
    let of = |n: usize| {
        let parameters =
            json!({"type": "object", "required": ["u"], "properties": {"u": union(last, n)}});
        [json!({"type": "function", "function": {"name": "f", "parameters": parameters}})]
    };
    let taken = |n: &usize| calls(&of(*n), None, true).grammar(None).is_ok();
    let most = (1..=512).rev().find(taken).unwrap();
    println!("UNION in a tool: at most {most}");
    for i in [0, most / 2, most - 1] {
        let tools = of(most);
        let form = calls(&tools, None, true);
        let mut m = matcher(form.grammar(None).unwrap().0);
        m.push(form.tokens.open, b"").unwrap();
        let text = last_text(i);
        let text = format!("\n<function=f>\n<parameter=u>\n{text}\n</parameter>\n</function>\n");
        for b in text.bytes() {
            m.push(byte_id(b), &[b]).unwrap();
        }
        assert_eq!(m.lost(), 0, "{i} of {most}");
    }
}

/// `ways` members at each of `depth` levels, told apart after the first field, which is the level
/// below. Nothing refers to itself and every level is small, but a text may be in as many ways as
/// all levels have together: `ways` to the power of `depth`.
fn levels(ways: usize, depth: usize, written_out: bool) -> (Value, String) {
    let mut defs = serde_json::Map::new();
    let mut level = json!({"type": "integer"});
    let mut text = "1".to_string();
    for d in 1..=depth {
        let below = match written_out {
            true => level,
            false => {
                defs.insert(format!("l{d}"), level);
                json!({"$ref": format!("#/$defs/l{d}")})
            }
        };
        let member = |i: usize| {
            json!({"type": "object", "required": ["left", format!("op{i}")], "properties": {
                "left": below, (format!("op{i}")): {"type": "integer"}}})
        };
        level = union(member, ways);
        text = format!("{{\"left\": {text}, \"op{}\": 2}}", ways - 1);
    }
    level["$defs"] = Value::Object(defs);
    (level, text)
}

#[test]
fn unions_in_unions_keep_their_members_or_are_refused() {
    let (mut taken, mut refused) = (0, 0);
    for (ways, depth) in [
        (12usize, 2),
        (18, 2),
        (20, 2),
        (22, 2),
        (24, 2),
        (30, 2),
        (31, 2),
        (6, 3),
        (7, 3),
        (8, 3),
        (9, 3),
        (12, 3),
        (30, 3),
        (4, 4),
        (5, 4),
        (8, 4),
        (3, 5),
        (4, 5),
        (3, 6),
        (3, 7),
        (2, 8),
        (2, 9),
        (2, 10),
        (2, 11),
    ] {
        let mut verdicts = Vec::new();
        for written_out in [false, true] {
            // Written out they are as many as there are ways.
            if written_out && ways.pow(depth as u32) > 1100 {
                continue;
            }
            let (schema, text) = levels(ways, depth, written_out);
            let mut items = json!({"type": "array", "items": schema});
            items["$defs"] = items["items"]["$defs"].take();
            for (schema, text) in [(schema, text.clone()), (items, format!("[{text}, {text}]"))] {
                match Grammar::json_schema(&schema) {
                    Ok(grammar) => {
                        let fate = follow(&matcher(grammar), &text);
                        assert_eq!(fate, Ok(()), "{ways}^{depth} written out: {written_out}");
                        verdicts.push(true);
                    }
                    Err(e) => {
                        assert!(e.why.contains("begin alike"), "{ways}^{depth}: {e}");
                        verdicts.push(false);
                    }
                }
            }
        }
        println!("LEVELS {ways}^{depth}: taken {verdicts:?}");
        assert!(verdicts.windows(2).all(|two| two[0] == two[1]));
        // A member is two or three ways between its fields.
        let all = ways.pow(depth as u32);
        assert!(!verdicts[0] || all <= 512, "{ways}^{depth}");
        assert!(
            verdicts[0] || all > 256,
            "{ways}^{depth} is refused needlessly"
        );
        taken += usize::from(verdicts[0]);
        refused += usize::from(!verdicts[0]);
    }
    assert!(taken > 5 && refused > 5);
    // The most ways that are taken at some depths, and more ways, which are refused.
    for (most, depth) in [(22, 2), (7, 3), (4, 4), (2, 8)] {
        assert!(checked(&levels(most, depth, false).0).0.is_ok());
    }
    for (many, depth) in [(24, 2), (8, 3), (5, 4), (2, 9)] {
        assert!(checked(&levels(many, depth, false).0).0.is_err());
    }
}

/// Two members that begin with the same model, before models that refer to each other. Nothing is
/// in more than a few ways, but the ways through the models are many: 3 to the power of them.
fn models(n: usize, cyclic: bool, nullable: bool) -> Value {
    let mut defs = serde_json::Map::new();
    for m in 0..n {
        let mut fields = serde_json::Map::new();
        for f in 0..6 {
            fields.insert(format!("f{f}"), json!({"type": "string"}));
        }
        for r in 1..=3 {
            let to = if cyclic { (m + r * r) % n } else { m + r };
            if to >= n {
                continue;
            }
            let one = json!({"$ref": format!("#/$defs/m{to}")});
            let one = match nullable {
                true => json!({"anyOf": [one, {"type": "null"}]}),
                false => json!({"type": "array", "items": one}),
            };
            fields.insert(format!("r{r}"), one);
        }
        let model = json!({"type": "object", "properties": fields, "required": ["f0"]});
        defs.insert(format!("m{m}"), model);
    }
    let member = |own: &str| {
        json!({"type": "object", "required": ["data", own], "properties": {
            "data": {"$ref": "#/$defs/m0"}, (own): {"type": "string"}}})
    };
    json!({"$defs": defs, "anyOf": [member("create"), member("update")]})
}

/// `groups` unions in a ring, each of `members` objects that begin with two of the next groups and
/// say last what they are.
fn ring(groups: usize, members: usize) -> Value {
    let group = |g: usize| {
        let next = |f: usize| json!({"$ref": format!("#/$defs/g{}", (g + f) % groups)});
        let member = |m: usize| {
            json!({"type": "object", "required": ["left", "right", "type"], "properties": {
                "left": next(1), "right": next(2), "type": {"const": format!("g{g}m{m}")}}})
        };
        let mut all: Vec<_> = (0..members).map(member).collect();
        all.push(json!({"type": "string"}));
        json!({"anyOf": all})
    };
    let defs = (0..groups).map(|g| (format!("g{g}"), group(g)));
    json!({"$defs": Value::Object(defs.collect()), "$ref": "#/$defs/g0"})
}

/// The verdict, and the steps of the check for each node of the grammar.
fn checked(schema: &Value) -> (Result<(), String>, f64) {
    let meter = std::rc::Rc::new(meter::Meter::new());
    let made = schema::json(schema, meter.clone());
    let steps = meter.checked() as f64;
    match made {
        Ok(grammar) => (Ok(()), steps / grammar.program.nodes.len() as f64),
        Err(e) => (Err(e.why), steps),
    }
}

/// The check costs about as much as the grammar is large, however many ways lead through it.
#[test]
fn the_check_grows_with_the_grammar_only() {
    type Shape = (&'static str, fn(usize) -> Value);
    let shapes: [Shape; 5] = [
        ("models in a ring", |n| models(n, true, false)),
        ("models in a ring, or null", |n| models(n, true, true)),
        ("models", |n| models(n, false, false)),
        ("models, or null", |n| models(n, false, true)),
        ("rings of 10 kinds", |n| ring(n, 10)),
    ];
    for (name, of) in shapes {
        for n in [3, 12, 20, 30, 40, 100, 200] {
            let (verdict, steps) = checked(&of(n));
            println!("CHECK {name}, {n}: {steps:.1} steps for each node");
            assert_eq!(verdict, Ok(()), "{name}: {n}");
            assert!(steps < 25., "{name}: {n} took {steps} steps for each node");
        }
    }
}

/// Unions that lead back to themselves are taken with up to 31 kinds, in a ring of any length, and
/// every kind can be written where they are not inside each other.
#[test]
fn unions_in_a_ring_are_taken_like_one_that_refers_to_itself() {
    for groups in [1, 2, 3, 4, 7, 12] {
        for members in [5, 6, 20, 31] {
            let grammar = Grammar::json_schema(&ring(groups, members));
            let grammar = grammar.unwrap_or_else(|e| panic!("{groups} of {members}: {e}"));
            let last = members - 1;
            let text = format!("{{\"left\": \"a\", \"right\": \"b\", \"type\": \"g0m{last}\"}}");
            let fate = follow(&matcher(grammar), &text);
            assert_eq!(fate, Ok(()), "{groups} of {members}");
        }
        assert!(Grammar::json_schema(&ring(groups, 32)).is_err());
    }
    // Inside each other they are more ways the deeper they are. How far the last kind is never
    // lost: objects of so many levels.
    for (levels, whole) in [(2, 9), (3, 5)] {
        for (members, kept) in [(whole, true), (whole + 1, false)] {
            let one = |left: &str| {
                let last = members - 1;
                format!("{{\"left\": {left}, \"right\": \"b\", \"type\": \"g0m{last}\"}}")
            };
            let text = (0..levels).fold("\"a\"".to_string(), |inner, _| one(&inner));
            let start = matcher(Grammar::json_schema(&ring(1, members)).unwrap());
            assert_eq!(follow(&start, &text).is_ok(), kept, "{levels} of {members}");
        }
    }
    // With the kind first none is lost.
    let node = json!({"$ref": "#/$defs/e"});
    let member = |i: usize| {
        json!({"type": "object", "required": ["type", "left"], "properties": {
            "type": {"const": format!("kind{i}")}, "left": node}})
    };
    let mut all: Vec<_> = (0..200).map(member).collect();
    all.push(json!({"type": "string"}));
    let schema = json!({"$defs": {"e": {"anyOf": all}}, "$ref": "#/$defs/e"});
    let text = (0..10).fold("\"a\"".to_string(), |inner, _| {
        format!("{{\"type\": \"kind199\", \"left\": {inner}}}")
    });
    let start = matcher(Grammar::json_schema(&schema).unwrap());
    assert_eq!(follow(&start, &text), Ok(()));
}

/// A union that loses members is refused behind a ring and before one too: only what leads back to
/// itself is left out.
#[test]
fn a_ring_hides_no_crowd() {
    let (mut crowd, _) = levels(24, 2, true);
    crowd.as_object_mut().unwrap().remove("$defs");
    let mut behind = ring(3, 5);
    behind["$defs"]["g1"]["anyOf"][5] = crowd.clone();
    assert!(checked(&behind).0.is_err());
    // Two dozen members that begin with it, two levels above a ring.
    let mut before = crowd.clone();
    before["$defs"] = ring(3, 5)["$defs"].take();
    for one in before["anyOf"].as_array_mut().unwrap() {
        for two in one["properties"]["left"]["anyOf"].as_array_mut().unwrap() {
            two["properties"]["left"] = json!({"$ref": "#/$defs/g0"});
        }
    }
    assert!(checked(&before).0.is_err());
}

/// Thousands of rules that begin with the same long name: it is read once, and what is read counts.
#[test]
fn a_long_name_before_many_rules_is_read_once() {
    let long = "x".repeat(1_000_000);
    let steps = |unions: usize| {
        let mut defs = serde_json::Map::new();
        defs.insert(
            "big".into(),
            json!({"type": "object", "properties": {(long.clone()): {"type": "integer"}},
                "required": [long]}),
        );
        let mut fields = serde_json::Map::new();
        for u in 0..unions {
            let member = |i: usize| {
                json!({"type": "object", "required": ["b"], "properties": {
                    "b": {"$ref": "#/$defs/big"}, (format!("k{i}")): {"type": "null"}}})
            };
            fields.insert(format!("f{u}"), union(member, 100));
        }
        let required: Vec<_> = fields.keys().cloned().collect();
        let schema =
            json!({"$defs": defs, "type": "object", "properties": fields, "required": required});
        let meter = std::rc::Rc::new(meter::Meter::new());
        schema::json(&schema, meter.clone()).unwrap();
        meter.checked()
    };
    let (few, many) = (steps(1), steps(40));
    println!("NAME {few} steps for 100 rules, {many} for 4000");
    // A megabyte by 16 bytes a step, for the hash and for the part.
    assert!(few >= 1_000_000 / 16);
    assert!(many < 2 * 1_000_000 / 16 + 40 * few, "{many}");
    assert!(many < limits::MAX_CHECK, "{many}");
}

/// The check looks at 200 parts in a row and no further: a known exception. A field is three of
/// them: its name, its value, and what is between it and the next.
#[test]
fn what_differs_after_many_shared_fields_is_not_seen() {
    let of = |shared: usize| {
        let member = |i: usize| {
            let field = |f: usize| (format!("s{f}"), json!({"type": "integer"}));
            let mut fields: serde_json::Map<_, _> = (0..shared).map(field).collect();
            fields.insert("any".into(), json!({}));
            fields.insert(format!("k{i}"), json!({"type": "integer"}));
            let required: Vec<_> = fields.keys().cloned().collect();
            json!({"type": "object", "properties": fields, "required": required})
        };
        let text: String = (0..shared).map(|f| format!("\"s{f}\": 1, ")).collect();
        (
            union(member, 160),
            format!("{{{text}\"any\": {{\"x\": 1}}, \"k159\": 1}}"),
        )
    };
    // 160 members before a value of any kind are too many, and are refused as long as it is seen.
    let seen = |shared: usize| checked(&of(shared).0).0.is_err();
    let most = (1..=120).rev().find(|&shared| seen(shared)).unwrap();
    println!("SHARED seen after {most} fields at most");
    assert!((60..100).contains(&most) && (1..=most).step_by(9).all(seen));
    let (schema, text) = of(most + 1);
    let start = matcher(Grammar::json_schema(&schema).unwrap());
    assert!(follow(&start, &text).is_err());
}

/// Where the steps of the check do not last, the schema is taken and the loss is counted.
#[test]
fn a_check_that_ends_early_refuses_nothing() {
    let (schema, text) = levels(30, 2, false);
    assert!(checked(&schema).0.is_err());
    let meter = std::rc::Rc::new(meter::Meter::new());
    meter.check(limits::MAX_CHECK).unwrap();
    let mut m = matcher(schema::json(&schema, meter).unwrap());
    for b in text.bytes() {
        if m.push(byte_id(b), &[b]).is_err() {
            break;
        }
    }
    assert!(m.lost() > 0);
}

/// Small unions before and behind the level below multiply too: what two levels of 18 and 10 have
/// room for with one way there, they have not with three. The check says so only where an answer
/// does lose something.
#[test]
fn small_unions_beside_a_level_count_too() {
    let small = |n: usize| {
        let member = |i: usize| {
            json!({"type": "object", "required": ["z", format!("k{i}")], "properties": {
                "z": {"type": "integer"}, (format!("k{i}")): {"type": "integer"}}})
        };
        union(member, n)
    };
    let level = |n: usize, beside: usize, below: Value| {
        let member = |i: usize| {
            json!({"type": "object", "required": ["o", "a", "p", format!("k{i}")], "properties": {
                "o": small(beside), "a": below, "p": small(beside),
                (format!("k{i}")): {"type": "integer"}}})
        };
        union(member, n)
    };
    for (beside, taken) in [(1, true), (3, false)] {
        let schema = level(18, beside, level(10, beside, json!({"type": "integer"})));
        assert_eq!(checked(&schema).0.is_ok(), taken, "{beside}");
        let o = format!("{{\"z\": 7, \"k{}\": 1}}", beside - 1);
        let one =
            |a: &str, k: usize| format!("{{\"o\": {o}, \"a\": {a}, \"p\": {o}, \"k{k}\": 1}}");
        // As it goes without the check.
        let meter = std::rc::Rc::new(meter::Meter::new());
        meter.check(limits::MAX_CHECK).unwrap();
        let start = matcher(schema::json(&schema, meter).unwrap());
        let fate = follow(&start, &one(&one("7", 9), 17));
        assert_eq!(fate.is_ok(), taken, "{beside}: {fate:?}");
    }
}

/// A long token in a string that hundreds of members have in common.
#[test]
fn a_long_token_is_followed_through_a_whole_union() {
    let member = |i: usize| {
        json!({"type": "object", "required": ["a", format!("k{i}")], "properties": {
            "a": {"type": "string"}, (format!("k{i}")): {"type": "boolean"}}})
    };
    let plain = |t: &[u8]| {
        let plain = |&b: &u8| (0x20..0x7f).contains(&b) && b != b'"' && b != b'\\';
        t.len() >= 48 && t.iter().all(plain)
    };
    let all = (0u32..).zip(tokenizer().ordinary());
    let long: Vec<_> = all.filter(|(_, t)| plain(t)).collect();
    let Some(longest) = long.iter().max_by_key(|t| t.1.len()) else {
        assert!(!real());
        eprintln!("skipped: the small tokenizer has no long token");
        return;
    };
    for n in [100, 340, 500] {
        let start = matcher(Grammar::json_schema(&union(member, n)).unwrap());
        for (id, bytes) in [longest, &long[0]] {
            let mut m = start.clone();
            for b in "{\"a\": \"".bytes() {
                m.push(byte_id(b), &[b]).unwrap();
            }
            assert!(m.mask(&mut MAX_WORK.clone()).allows(*id));
            let begun = Instant::now();
            m.push(*id, bytes).unwrap();
            let ms = begun.elapsed().as_secs_f64() * 1e3;
            println!("LONG {n} members, {} bytes: {ms:.2} ms", bytes.len());
            for b in format!("\", \"k{}\": true}}", n - 1).bytes() {
                m.push(byte_id(b), &[b]).unwrap();
            }
            assert!(m.complete() && m.lost() == 0, "{n} {}", bytes.len());
        }
    }
}

/// Masks where hundreds of ways are kept in a set are those of a look at every token by itself.
#[test]
fn masks_of_hundreds_of_ways_are_those_of_a_slow_look() {
    let tokens: Vec<&[u8]> = tokenizer().ordinary().collect();
    let member = |i: usize| {
        json!({"type": "object", "properties": {"a": {"type": "string"},
            "b": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            (format!("k{i}")): {"type": "boolean"}}})
    };
    for n in [40, 150] {
        let schema = json!({"type": "array", "items": union(member, n)});
        let start = matcher(Grammar::json_schema(&schema).unwrap());
        for text in ["[{", "[{\"a\": \"x", "[{\"b\": 12"] {
            let mut m = start.clone();
            for b in text.bytes() {
                m.push(byte_id(b), &[b]).unwrap();
            }
            let slow = m.clone().slow_mask(&tokens);
            // Without a limit of the work both are whole.
            assert!(*m.mask(&mut (usize::MAX / 2)) == slow, "{n} {text}");
        }
    }
}

/// Four of each of these in one step of the engine are the worst that is known: the schema, and
/// where the answer is.
fn hostile_places() -> Vec<(&'static str, Value, String)> {
    let own = |n: usize, first: Value| {
        let member = |i: usize| {
            json!({"type": "object", "required": ["a", format!("k{i}")], "properties": {
                "a": first, (format!("k{i}")): {"type": "integer"}}})
        };
        union(member, n)
    };
    let list = |of: Value| json!({"type": "array", "items": of});
    let itself = json!({"$ref": "#/$defs/w"});
    let ring = |first: Value| {
        let mut all = own(31, first);
        let kinds = all["anyOf"].as_array_mut().unwrap();
        kinds.push(json!({"type": "string"}));
        json!({"$defs": {"w": all}, "$ref": "#/$defs/w"})
    };
    let strings = |n: usize, least: usize| {
        let member = |i: usize| {
            json!({"type": "object", "required": ["a", format!("k{i}")], "properties": {
                "a": {"type": "string", "minLength": least * i, "maxLength": 1000 + i},
                (format!("k{i}")): {"type": "integer"}}})
        };
        union(member, n)
    };
    let pattern =
        |i: usize| json!({"type": "string", "pattern": format!("^[a-m {i}]*x.{{{}}}z$", 100 + i)});
    let mut lists = serde_json::Map::new();
    let mut kinds = vec![json!({"type": "null"})];
    for i in 0..30 {
        lists.insert(format!("l{i}"), list(json!({"$ref": "#/$defs/v"})));
        kinds.push(json!({"$ref": format!("#/$defs/l{i}")}));
    }
    lists.insert("v".into(), json!({ "anyOf": kinds }));
    let lists = json!({"$defs": lists, "$ref": "#/$defs/v"});
    let deep = |levels: usize, then: &str| "{\"a\": ".repeat(levels) + then;
    let text = json!({"type": "string"});
    vec![
        ("items of 511", list(own(511, text.clone())), "[\n".into()),
        ("511 kinds, blanks", own(511, text.clone()), "{\n".into()),
        ("511 kinds, a string", own(511, text), "{\"a\": \"x".into()),
        ("511 lengths", strings(511, 0), "{\"a\": \"x".into()),
        ("511 least lengths", strings(511, 1), "{\"a\": \"x".into()),
        ("511 lengths, blanks", strings(511, 0), "{\n".into()),
        ("ring, 1 deep", ring(itself.clone()), deep(1, "{\n")),
        ("ring, 2 deep", ring(itself.clone()), deep(2, "{\n")),
        ("ring, 2 deep, tabs", ring(itself.clone()), deep(2, "{\n\t")),
        ("ring, 3 deep", ring(itself.clone()), deep(3, "{\n")),
        (
            "ring, 2 deep, a string",
            ring(itself.clone()),
            deep(2, "\"x"),
        ),
        ("ring, 2 deep, a value", ring(itself.clone()), deep(2, "")),
        (
            "ring of lists, 2 deep",
            ring(list(itself.clone())),
            "{\"a\": [{\"a\": [\n".into(),
        ),
        (
            "ring of lists, 3 deep",
            ring(list(itself)),
            "{\"a\": [{\"a\": [{\"a\": [\n".into(),
        ),
        ("30 kinds of lists", lists.clone(), "[[[\n".into()),
        ("30 kinds of lists, brackets", lists, "[".into()),
        ("30 patterns", union(pattern, 30), "\"a".into()),
        ("127 of anything", own(127, json!({})), "{\"a\": ".into()),
        (
            "127 of anything, blanks",
            own(127, json!({})),
            "{\"a\": [\n".into(),
        ),
        (
            "127 of anything, a string",
            own(127, json!({})),
            "{\"a\": \"".into(),
        ),
    ]
}

/// Equal bytes that are taken at once lead where each by itself does, with all the calls and what
/// was dropped: every token that has some, and more of them than any token, to beyond every limit.
#[test]
fn equal_bytes_at_once_are_as_one_by_one() {
    let runs = |t: &[u8]| t.windows(3).any(|w| w[0] == w[1] && w[1] == w[2]);
    let tokens: Vec<Vec<u8>> = tokenizer()
        .ordinary()
        .filter(|t| runs(t))
        .map(|t| t.to_vec())
        .chain(
            [
                b' ', b'\t', b'-', b'"', b'\n', b'\\', b'[', b'1', b'u', 0x80,
            ]
            .map(|b| vec![b; 1200]),
        )
        .chain(
            [
                " ".repeat(127) + "\"",
                "a".repeat(998) + "\"",
                "\t".repeat(31) + " ",
            ]
            .map(String::into_bytes),
        )
        .collect();
    let (mut most, mut before) = (0, 0);
    for (name, schema, place) in hostile_places() {
        let mut m = matcher(Grammar::json_schema(&schema).unwrap());
        for b in place.bytes() {
            m.push(byte_id(b), &[b]).unwrap();
        }
        let (mut fast, mut slow) = (0, 0);
        for token in tokens
            .iter()
            .step_by(if name.contains("patterns") { 7 } else { 1 })
        {
            let (with, without, same) = m.walks(token);
            assert!(same, "{name}: {:?}", String::from_utf8_lossy(token));
            if token.len() <= 128 {
                (fast, slow) = (fast.max(with), slow.max(without));
            }
        }
        println!("JUMP {name}: {fast} steps, {slow} one by one");
        (most, before) = (most.max(fast), before.max(slow));
    }
    println!("JUMP at most {most}, {before} one by one");
}

/// A step of the engine as the guides of its answers share it: each
/// follows its token, if it has one, and finds its mask, out of its share and of what those before
/// it left.
fn engine_step(all: &mut [Matcher], tokens: &[Option<u32>]) -> Vec<Arc<TokenMask>> {
    let (mut work, share) = (MAX_WORK, MAX_WORK / all.len());
    let mut behind = all.len();
    let mut masks = Vec::new();
    for (m, token) in all.iter_mut().zip(tokens) {
        behind -= 1;
        let kept = (share * behind).min(work);
        let mut mine = work - kept;
        if let Some(id) = *token {
            m.follow(id, tokenizer().token_bytes(id).unwrap(), &mut mine)
                .unwrap();
        }
        masks.push(m.mask(&mut mine));
        work = kept + mine;
    }
    masks
}

/// Four answers in one step, each at the place and with the token that take the most: no way is
/// lost where a mask allowed the token, and the step takes the shared work and a little for each.
#[test]
fn four_hostile_answers_take_one_share_of_work() {
    // The bytes of a mask without work left, twice, and what each look may be over its end by.
    const MORE: usize = 4 * (limits::MIN_PUSH + 2 * limits::MAX_SINGLES);
    let tokens: Vec<u32> = (0u32..)
        .zip(tokenizer().ordinary())
        .filter(|(_, t)| t.len() >= 24)
        .map(|(id, _)| id)
        .collect();
    let mut worst = (0f64, "");
    for (name, schema, place) in hostile_places() {
        let mut m = matcher(Grammar::json_schema(&schema).unwrap());
        for b in place.bytes() {
            m.push(byte_id(b), &[b]).unwrap();
        }
        let mask = m.mask(&mut (usize::MAX / 2));
        let cost = |&id: &u32| m.walks(tokenizer().token_bytes(id).unwrap()).0;
        let allowed = tokens.iter().copied().filter(|&id| mask.allows(id));
        let Some(dearest) = allowed.max_by_key(cost) else {
            continue;
        };
        // As it gets there, without masks from the look above.
        let mut fresh = matcher(Grammar::json_schema(&schema).unwrap());
        for b in place.bytes() {
            fresh.push(byte_id(b), &[b]).unwrap();
        }
        fresh.owed_no_more();
        let before = fresh.took();
        // Rings lose some where they are deep: what one loses with all the work for itself.
        let mut alone = fresh.clone();
        let bytes = tokenizer().token_bytes(dearest).unwrap();
        alone.follow(dearest, bytes, &mut (usize::MAX / 2)).unwrap();
        let lost = alone.lost();
        assert!(lost == 0 || name.starts_with("ring") || name.starts_with("30 kinds"));
        let mut times = Vec::new();
        for _ in 0..9 {
            let mut four = vec![fresh.clone(); 4];
            let begun = Instant::now();
            engine_step(&mut four, &[Some(dearest); 4]);
            times.push(begun.elapsed().as_secs_f64() * 1e3);
            let steps: usize = four.iter().map(|m| m.took() - before).sum();
            assert!(steps <= MAX_WORK + MORE, "{name}: {steps}");
            assert!(
                four.iter().all(|m| m.lost() == lost),
                "{name} loses more than alone"
            );
            // And the next one, with what the bytes of the first took.
            let took: Vec<usize> = four.iter().map(Matcher::took).collect();
            engine_step(&mut four, &[None; 4]);
            let steps: usize = four.iter().zip(took).map(|(m, was)| m.took() - was).sum();
            assert!(steps <= MAX_WORK + MORE, "{name}, a step later: {steps}");
        }
        times.sort_by(f64::total_cmp);
        let push = m.walks(tokenizer().token_bytes(dearest).unwrap()).0;
        println!(
            "FOUR {name}: a push of {push} steps, median {:.1} ms, most {:.1}",
            times[4], times[8]
        );
        if times[4] > worst.0 {
            worst = (times[4], name);
        }
    }
    println!("FOUR at worst {worst:?}");
}

/// Where a share does not do for the dearest token, which it does up to five such answers, some
/// ways are lost, but the answer goes on.
#[test]
fn a_share_that_does_not_do_keeps_some_ways() {
    let (_, schema, place) = hostile_places().swap_remove(2);
    let mut m = matcher(Grammar::json_schema(&schema).unwrap());
    for b in place.bytes() {
        m.push(byte_id(b), &[b]).unwrap();
    }
    m.mask(&mut MAX_WORK.clone());
    let dashes = "————————————————".as_bytes();
    let Some(id) = tokenizer().ordinary().position(|t| t == dashes) else {
        return;
    };
    for (answers, whole) in [(4, true), (5, true), (6, false), (16, false)] {
        let mut all = vec![m.clone(); answers];
        // None fails: that is in there.
        engine_step(&mut all, &vec![Some(id as u32); answers]);
        let lost = all.iter().filter(|m| m.lost() > 0).count();
        println!("SHARES {answers} answers: {lost} lose some ways");
        assert_eq!(lost == 0, whole, "{answers}");
        for m in &mut all {
            for b in b"\", \"k0\": 1}" {
                m.push(byte_id(*b), &[*b]).unwrap();
            }
            assert!(m.complete());
        }
    }
}

/// Usual answers beside three that take all they may, before them and behind them: no way is lost,
/// every mask is the one that it has alone, and to follow a token takes next to nothing.
#[test]
fn a_usual_answer_beside_hostile_ones_has_all_it_needs() {
    let (_, schema, place) = hostile_places().swap_remove(3);
    let mut hostile = matcher(Grammar::json_schema(&schema).unwrap());
    for b in place.bytes() {
        hostile.push(byte_id(b), &[b]).unwrap();
    }
    let dashes = "————————————————".as_bytes();
    let dear = tokenizer().ordinary().position(|t| t == dashes);
    let dear = dear.map(|id| id as u32);
    let mut most = 0;
    for (name, schema) in schemas() {
        // These need more than a share alone, which the docs say.
        if name == "patterns" {
            continue;
        }
        let start = matcher(Grammar::json_schema(&schema).unwrap());
        for (seed, at) in (0..6).flat_map(|seed| [(seed, 0), (seed, 3)]) {
            let mut alone = start.clone();
            let mut walk = Walk::new(seed);
            let mut last = None;
            for _ in 0..60 {
                if let Some(id) = last {
                    let bytes = tokenizer().token_bytes(id).unwrap();
                    most = most.max(alone.walks(bytes).0);
                }
                let mut four = vec![hostile.clone(); 3];
                four.insert(at, alone);
                let mut tokens = vec![dear; 3];
                tokens.insert(at, last);
                let mask = engine_step(&mut four, &tokens).swap_remove(at);
                alone = four.swap_remove(at);
                let whole = alone.clone().mask(&mut (usize::MAX / 2));
                assert!(*mask == *whole, "{name} {seed}");
                let id = walk.draw(&mask);
                if id == end() {
                    break;
                }
                last = Some(id);
            }
            assert_eq!((alone.lost(), alone.cut()), (0, 0), "{name} {seed}");
        }
    }
    println!("BESIDE a usual token takes {most} steps at most");
    // Of what each of sixteen answers has, the most that a step may draw.
    assert!(most < MAX_WORK / 16 / 4, "{most}");
}

#[test]
#[ignore = "measures"]
fn measure_the_dearest_token_of_all() {
    let tokens: Vec<&[u8]> = tokenizer().ordinary().filter(|t| t.len() >= 8).collect();
    for (name, schema, place) in hostile_places() {
        let mut m = matcher(Grammar::json_schema(&schema).unwrap());
        for b in place.bytes() {
            m.push(byte_id(b), &[b]).unwrap();
        }
        let some = tokens.iter().enumerate();
        let some = some.filter(|(i, t)| t.len() >= 24 || i % 40 == 0);
        let all = some.map(|(_, t)| (m.walks(t).0, t));
        let (steps, token) = all.max_by_key(|one| one.0).unwrap();
        let text = String::from_utf8_lossy(token);
        println!(
            "DEAR {name}: {steps} steps for {} bytes {text:?}",
            token.len()
        );
    }
}

/// Every token of 48 bytes or more that a mask allows can be followed where as many ways are open
/// as there may be, in a string or among blanks, and no way is lost. And what that takes, with the
/// tokens of real answers on the way there.
#[test]
fn the_longest_tokens_lose_no_way() {
    let member = |i: usize| {
        json!({"type": "object", "required": ["a", format!("k{i}")], "properties": {
            "a": {"type": "string"}, (format!("k{i}")): {"type": "boolean"}}})
    };
    let deep = |levels: usize| {
        let open = "{\"left\": ".repeat(levels);
        format!("{open}\"")
    };
    let shapes = [
        ("511 members", union(member, 511), "{\"a\": \"".to_string()),
        (
            "511 members, blanks",
            union(member, 511),
            "{\n  ".to_string(),
        ),
        (
            "items of 511 kinds",
            json!({"type": "array", "items": union(member, 511)}),
            (0..6).fold("[".to_string(), |text, i| {
                format!("{text}{{\"a\": \"some text\", \"k{}\": true}}, ", 85 * i)
            }) + "{\"a\": \"",
        ),
        (
            "items of 511 kinds, kind first",
            json!({"type": "array", "items": union(first, 511)}),
            (0..6).fold("[".to_string(), |text, i| {
                format!("{text}{{\"type\":\"kind_{}\",\"value\":1}},", 85 * i)
            }) + "{\"type\":\"kind_",
        ),
        ("a ring of 31, 1 deep", ring(1, 31), deep(1)),
        ("a ring of 31, 2 deep", ring(1, 31), deep(2)),
        ("a ring of 31, 3 deep", ring(1, 31), deep(3)),
    ];
    let long: Vec<u32> = (0u32..)
        .zip(tokenizer().ordinary())
        .filter(|(_, t)| t.len() >= 48)
        .map(|(id, _)| id)
        .collect();
    for (name, schema, before) in shapes {
        let start = matcher(Grammar::json_schema(&schema).unwrap());
        // Values in values of the same kinds are the exception.
        let ring = name.starts_with("a ring");
        let (mut times, mut followed) = (Vec::new(), 0);
        for _ in 0..3 {
            let mut m = start.clone();
            for id in tokenizer().encode(&before, false).unwrap() {
                let begun = Instant::now();
                m.push(id, tokenizer().token_bytes(id).unwrap()).unwrap();
                times.push((begun.elapsed().as_secs_f64() * 1e3, id));
            }
            let mask = m.mask(&mut (usize::MAX / 2));
            for &id in long.iter().filter(|&&id| mask.allows(id)) {
                let mut m = m.clone();
                let begun = Instant::now();
                let pushed = m.push(id, tokenizer().token_bytes(id).unwrap());
                times.push((begun.elapsed().as_secs_f64() * 1e3, id));
                assert!(pushed.is_ok(), "{name}: {id} {pushed:?}");
                assert!(ring || m.lost() == 0, "{name}: {id} loses {}", m.lost());
                followed += 1;
            }
        }
        times.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (most, id) = times[times.len() - 1];
        let slowest = String::from_utf8_lossy(tokenizer().token_bytes(id).unwrap());
        println!(
            "PUSH {name}: {} tokens, {followed} long, median {:.2} ms, most {most:.2}, for {} bytes: {slowest:?}",
            times.len(),
            times[times.len() / 2].0,
            slowest.len(),
        );
    }
}

/// Unions at random whose members share up to four fields, some optional, some in another order.
/// Fields that take the same text and are not written the same are left out: the check does not see
/// those.
#[test]
fn unions_at_random_keep_their_members_or_are_refused() {
    let palette = [
        (json!({"type": "integer"}), "17"),
        (json!({"type": "string"}), "\"ab c\""),
        (
            json!({"type": "number", "minimum": 0, "maximum": 99}),
            "17.5",
        ),
        (json!({"type": ["integer", "null"]}), "null"),
        (json!({"enum": ["on", "off"]}), "\"off\""),
        (json!({"type": "string", "pattern": "^o[a-z]*$"}), "\"off\""),
        (
            json!({"type": "array", "items": {"type": "string"}}),
            "[\"a\", \"b\"]",
        ),
        (
            json!({"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "string"}}}),
            "{\"x\": 1, \"y\": \"b\"}",
        ),
        (
            json!({"anyOf": [
                {"type": "object", "required": ["p", "q"], "properties": {"p": {"type": "integer"}, "q": {"type": "integer"}}},
                {"type": "object", "required": ["p", "r"], "properties": {"p": {"type": "integer"}, "r": {"type": "integer"}}}]}),
            "{\"p\": 1, \"r\": 2}",
        ),
        (json!({}), "[1, {\"a\": null}]"),
    ];
    let mut random = Random::new(41);
    let mut below = |n: usize| (random.unit() * n as f64) as usize;
    let (mut taken, mut refused) = (0, 0);
    for case in 0..200 {
        let n = [60, 120, 200, 250, 300, 340, 400, 500][below(8)];
        let shared = 1 + below(4);
        let types: Vec<usize> = (0..shared).map(|_| below(palette.len())).collect();
        let (optional, turned) = (below(2) == 0, below(4) == 0);
        let of = |i: usize| {
            let mut order: Vec<usize> = (0..shared).collect();
            if turned && i % 2 == 1 {
                order.reverse();
            }
            let own = format!("own{i}");
            let (mut fields, mut text) = (serde_json::Map::new(), String::from("{"));
            let mut required = vec![own.clone()];
            for f in order {
                let (schema, value) = &palette[types[f]];
                fields.insert(format!("f{f}"), schema.clone());
                required.extend((!optional).then(|| format!("f{f}")));
                text += &format!("\"f{f}\": {value}, ");
            }
            fields.insert(own.clone(), json!({"type": "integer"}));
            let schema = json!({"type": "object", "properties": fields, "required": required});
            (schema, text + &format!("\"{own}\": 3}}"))
        };
        match Grammar::json_schema(&union(|i| of(i).0, n)) {
            Ok(grammar) => {
                taken += 1;
                let start = matcher(grammar);
                for i in [0, 1, n / 2, n - 1] {
                    let fate = follow(&start, &of(i).1);
                    let what = format!("{case}: {i} of {n}, {types:?} {optional} {turned}");
                    assert_eq!(fate, Ok(()), "{what}");
                }
            }
            Err(e) => {
                assert!(e.why.contains("begin alike"), "{case}: {e}");
                refused += 1;
            }
        }
    }
    println!("UNIONS at random: {taken} taken, {refused} refused");
    assert!(taken > 60 && refused > 20);
}

/// Schemas as tools have them, all of which are taken, and what the build of each takes.
#[test]
fn usual_schemas_are_taken() {
    let optional = |n: usize| {
        let field = json!({"anyOf": [{"type": "string"}, {"type": "null"}], "default": null});
        let all = (0..n).map(|i| (format!("field_{i}"), field.clone()));
        json!({"type": "object", "properties": Value::Object(all.collect())})
    };
    // Trees of expressions, which refer to themselves: the more ways the deeper.
    let tree = |kinds: usize, first: bool| {
        let node = json!({"$ref": "#/$defs/e"});
        let member = |i: usize| {
            let (kind, x) = (json!({"const": format!("kind{i}")}), format!("x{i}"));
            let text = json!({"type": "string"});
            let required = json!(["type", "left", "right"]);
            match first {
                true => json!({"type": "object", "required": required,
                    "properties": {"type": kind, "left": node, "right": node, (x): text}}),
                false => json!({"type": "object", "required": required,
                    "properties": {"left": node, "right": node, "type": kind, (x): text}}),
            }
        };
        let leaves = [json!({"type": "number"}), json!({"type": "string"})];
        let all: Vec<_> = (0..kinds).map(member).chain(leaves).collect();
        json!({"$defs": {"e": {"anyOf": all}}, "$ref": "#/$defs/e"})
    };
    let value = json!({"$ref": "#/$defs/v"});
    let any = json!({"$defs": {"v": {"anyOf": [{"type": "null"}, {"type": "boolean"},
        {"type": "number"}, {"type": "string"}, {"type": "array", "items": value},
        {"type": "object", "additionalProperties": value}]}}, "$ref": "#/$defs/v"});
    // Objects with the same ID and time first and their kind after, as Notion and Slack have.
    let blocks = |n: usize| {
        let text = json!({"type": "array", "items": {"type": "object", "properties": {
            "plain": {"type": "string"}, "href": {"type": ["string", "null"]}}}});
        let member = |i: usize| {
            json!({"type": "object", "required": ["id", "created", "type"], "properties": {
                "id": {"type": "string", "format": "uuid"},
                "created": {"type": "string", "format": "date-time"},
                "archived": {"type": "boolean"},
                "parent": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "type": {"const": format!("t{i}")},
                (format!("t{i}")): {"type": "object", "properties": {
                    "text": text, "color": {"enum": ["red", "blue"]}}}}})
        };
        json!({"type": "object", "properties": {"children": {"type": "array", "items": union(member, n)}}})
    };
    let lists = json!({"type": "array", "items": {"anyOf": [optional(200), optional(201)]}});
    let shapes = [
        ("100 optional", optional(100)),
        ("250 optional", optional(250)),
        ("500 optional", optional(500)),
        ("a list of 2 of 200 optional", lists),
        ("4 of 100 optional", union(|i| optional(100 + i), 4)),
        ("tree of 30, kind first", tree(30, true)),
        ("tree of 30, kind last", tree(30, false)),
        ("tree of 8, kind last", tree(8, false)),
        ("any JSON", any),
        ("30 blocks", blocks(30)),
        ("60 blocks", blocks(60)),
        ("120 blocks", blocks(120)),
    ];
    for (name, schema) in &shapes {
        let mut times: Vec<f64> = (0..5)
            .map(|_| {
                let begun = Instant::now();
                let made = Grammar::json_schema(schema);
                assert!(made.is_ok(), "{name}: {:?}", made.err());
                begun.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        times.sort_by(f64::total_cmp);
        let meter = std::rc::Rc::new(meter::Meter::new());
        schema::json(schema, meter.clone()).unwrap();
        let steps = meter.checked();
        println!("USUAL {name}: {:.1} ms, {steps} steps", times[2]);
        assert!(steps < limits::MAX_CHECK / 4, "{name}: {steps}");
    }
}

/// Members that have the same fields in another order each: there are many sets of places in them,
/// and the check has no end for a long time. Its steps end it, the schema is taken, and the answer
/// is followed all the same.
#[test]
fn a_check_of_many_sets_of_places_ends() {
    let member = |i: usize| {
        let field = |f: usize| {
            (
                format!("f{}", (f * (2 * i + 1)) % 64),
                json!({"type": "string"}),
            )
        };
        let mut fields: serde_json::Map<_, _> = (0..64).map(field).collect();
        fields.insert(format!("k{i}"), json!({"type": "integer"}));
        json!({"type": "object", "properties": fields})
    };
    let schema = union(member, 14);
    let meter = std::rc::Rc::new(meter::Meter::new());
    let begun = Instant::now();
    let made = schema::json(&schema, meter.clone());
    let ms = begun.elapsed().as_secs_f64() * 1e3;
    println!("SETS {} steps, {ms:.0} ms", meter.checked());
    assert!(meter.checked() > limits::MAX_CHECK, "it had an end");
    let fate = follow(&matcher(made.unwrap()), "{\"f0\": \"a\", \"k0\": 1}");
    assert_eq!(fate, Ok(()));
}

/// The verdict on a union near the limit is the same every time, whatever the order of a map.
#[test]
fn the_verdict_on_a_union_never_changes() {
    for (ways, depth) in [
        (17, 2),
        (18, 2),
        (19, 2),
        (7, 3),
        (8, 3),
        (4, 4),
        (3, 5),
        (2, 9),
    ] {
        let (schema, _) = levels(ways, depth, false);
        let verdict = || Grammar::json_schema(&schema).map(|_| ()).map_err(|e| e.why);
        let first = verdict();
        for _ in 0..15 {
            assert_eq!(verdict(), first, "{ways}^{depth}");
        }
    }
}
