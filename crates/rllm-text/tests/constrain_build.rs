//! What the making of a grammar may take, whatever the body of the request says: every loop and
//! every allocation of the build that a body can size, held to a time and to a memory. Each build
//! runs on a thread of its own, so that one that never ends fails here and hangs nothing.
use rllm_text::{
    constrain::{CallTokens, Calls, Grammar, Refused},
    sampler::Random,
};
use serde_json::{Map, Value, json};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::mpsc,
    time::{Duration, Instant},
};

/// The limit of a build is one second, and this is with room for a busy machine and for a build
/// of the tests without optimization.
const LONGEST: Duration = Duration::from_secs(4);
/// A build may hold 128 MiB. The two that the server makes at once stay under 256.
const MOST: usize = 128 << 20;
/// What a grammar may hold once it is made: there may be one for every request in the queue.
const KEPT: usize = 16 << 20;

/// Counts what each thread holds.
struct Counting;
thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}
fn count(change: isize) {
    // Without the counters a thread is ending, and nobody looks any more.
    let _ = HELD.try_with(|held| {
        held.set(held.get() + change);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(held.get())));
    });
}
// SAFETY: hands everything on to the system.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        unsafe { System.dealloc(at, layout) }
    }
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // Both are there while the old one is copied.
        count(size as isize);
        count(-(layout.size() as isize));
        unsafe { System.realloc(at, layout, size) }
    }
}
#[global_allocator]
static COUNTING: Counting = Counting;

enum Body {
    Schema(Value),
    Tools(Vec<Value>),
    /// Tools to call, and a schema that only has to be right.
    Both(Vec<Value>, Value),
}

struct Took {
    refused: Option<Refused>,
    time: Duration,
    peak: usize,
    kept: usize,
}

/// Builds the grammar of `body`, or None if it does not come to an end.
fn build(body: Body) -> Option<Took> {
    let (to, from) = mpsc::channel();
    std::thread::spawn(move || {
        let before = HELD.get();
        PEAK.set(before);
        let begun = Instant::now();
        let made = match &body {
            Body::Schema(schema) => Grammar::json_schema(schema),
            Body::Tools(tools) => {
                let tokens = CallTokens { open: 1, close: 2 };
                let calls = Calls {
                    tools,
                    only: None,
                    many: true,
                    tokens,
                    beside: None,
                };
                calls.grammar(None).map(|(grammar, _)| grammar)
            }
            Body::Both(tools, schema) => {
                let tokens = CallTokens { open: 1, close: 2 };
                let calls = Calls {
                    tools,
                    only: None,
                    many: true,
                    tokens,
                    beside: Some(schema),
                };
                calls.grammar(None).map(|(grammar, _)| grammar)
            }
        };
        let took = Took {
            time: begun.elapsed(),
            peak: (PEAK.get() - before) as usize,
            kept: (HELD.get() - before) as usize,
            refused: made.as_ref().err().cloned(),
        };
        let _ = to.send(took);
    });
    from.recv_timeout(Duration::from_secs(30)).ok()
}

fn within_limits(name: &str, body: Body) -> Took {
    let took = build(body).unwrap_or_else(|| panic!("{name}: the build does not end"));
    println!(
        "BUILD {name}: {:.0} ms, peak {:.1} MiB, kept {:.1} MiB, {}",
        took.time.as_secs_f64() * 1e3,
        took.peak as f64 / 1048576.,
        took.kept as f64 / 1048576.,
        took.refused.as_ref().map_or("made".into(), |r| {
            let why: String = r.why.chars().take(90).collect();
            format!("refused: {why}")
        })
    );
    assert!(took.time < LONGEST, "{name}: {:?}", took.time);
    assert!(took.peak < MOST, "{name}: {} bytes", took.peak);
    assert!(took.kept < KEPT, "{name}: {} bytes kept", took.kept);
    took
}

fn tool(parameters: Value) -> Value {
    json!({"type": "function", "function": {"name": "t", "parameters": parameters}})
}
fn parameter(schema: Value, defs: Value) -> Body {
    let parameters = json!({"type": "object", "$defs": defs, "properties": {"p": schema}});
    Body::Tools(vec![tool(parameters)])
}
fn pattern(pattern: &str) -> Value {
    json!({"type": "string", "pattern": pattern})
}

/// Groups of nothing, repeated: no state is made of them, so counting states counts nothing.
#[test]
fn a_pattern_of_nothing_many_times_ends() {
    for text in [
        "((((){10000}){10000}){10000}){10000}",
        "((((|){10000}){10000}){10000}){10000}",
        "((((){0,10000}){0,10000}){0,10000})*",
        "(((((^|$|){9999}){9999}){9999}){9999}){9999}",
        "((((|||||||){10000}){10000}){10000})+",
    ] {
        within_limits(text, Body::Schema(pattern(text)));
        within_limits(text, parameter(pattern(text), json!({})));
    }
    // What means something still is taken.
    let took = within_limits("a little", Body::Schema(pattern("^(){3}(a|){2}$")));
    assert!(took.refused.is_none());
}

/// Whole they are more than a request may have at all. A part of them gets past that, to the loops
/// behind.
#[test]
fn patterns_made_to_take_long_are_held() {
    for part in [1, 6, 20] {
        patterns(part);
    }
}
fn patterns(part: usize) {
    let many = |n: usize, part: &dyn Fn(usize) -> String| (0..n).map(part).collect::<String>();
    let wide = many(100_000 / part, &|i| {
        char::from_u32(0x4e00 + 2 * i as u32 % 20_000)
            .unwrap()
            .into()
    });
    let ways = |n: usize| vec!["a"; n].join("|");
    for (name, text) in [
        (
            "a class of 100000 members, repeated",
            format!("^([{wide}]){{10000}}$"),
        ),
        (
            "many ways, repeated",
            format!("^({}){{10000}}$", ways(20_000 / part)),
        ),
        ("empty ways", format!("^({})*$", "|".repeat(200_000 / part))),
        ("states of many states", "^(a|b)*a(a|b){18}$".into()),
        (
            "states of many states, long",
            "(.*a.{400}|.*b.{400}|.*c.{400})".into(),
        ),
        ("a long text", many(300_000 / part, &|_| "ab".into())),
        ("open groups", "(".repeat(100_000 / part)),
        (
            "nested repeats",
            "^((((a{1,10}){1,10}){1,10}){1,10}){1,10}$".into(),
        ),
        (
            "many edges",
            format!(
                "^(?:{})*$",
                many(90, &|i| {
                    let c = char::from_u32(0x21 + i as u32).unwrap();
                    format!(
                        "{}\\u{{{:x}}}[a-z]{{{}}}",
                        if i > 0 { "|" } else { "" },
                        c as u32,
                        i + 1
                    )
                })
            ),
        ),
    ] {
        within_limits(&format!("{name}, 1/{part}"), Body::Schema(pattern(&text)));
        let long = json!({"type": "string", "pattern": text, "minLength": 40_000});
        within_limits(
            &format!("{name}, 1/{part}, with a length"),
            Body::Schema(long),
        );
    }
    let all: Vec<_> = (0..2000)
        .map(|i| pattern(&format!("^(a|b)*a(a|b){{12}}{i}$")))
        .collect();
    within_limits("2000 patterns", Body::Schema(json!({ "anyOf": all })));
}

/// A schema that waits for its turn is there as it was read, and only one that is `small`. The
/// worst for its length: values and names that take a few bytes in the body each.
#[test]
fn a_schema_that_waits_holds_a_bounded_memory() {
    type Shape = (&'static str, fn(usize) -> String);
    let shapes: [Shape; 4] = [
        ("numbers", |n| format!("[{}1]", "1,".repeat(n))),
        ("lists", |n| format!("[{}[]]", "[],".repeat(n))),
        ("lists of one", |n| format!("[{}[1]]", "[1],".repeat(n))),
        ("objects of one", |n| {
            format!("[{}{{\"a\":1}}]", "{\"a\":1},".repeat(n))
        }),
    ];
    for (name, body) in shapes {
        // The largest that is let through.
        let (mut low, mut high) = (1, 1 << 20);
        while low + 1 < high {
            let middle = (low + high) / 2;
            let value: Value = serde_json::from_str(&body(middle)).unwrap();
            match rllm_text::constrain::small([&value]) {
                Ok(()) => low = middle,
                Err(_) => high = middle,
            }
        }
        let text = body(low);
        let before = HELD.get();
        let value: Value = serde_json::from_str(&text).unwrap();
        let held = (HELD.get() - before) as f64 / 1048576.;
        drop(value);
        println!("WAITS {name}: {low} of them hold {held:.1} MiB");
        assert!(held < 64., "{name}: {held} MiB");
    }
}

/// One request has one limit, whatever it is made of: two schemas that each take most of it are
/// too much together.
#[test]
fn the_parts_of_a_request_share_its_limit() {
    let many = |n: usize| {
        let all: Vec<_> = (0..n)
            .map(|i| pattern(&format!("^(a|b)*a(a|b){{10}}{i}$")))
            .collect();
        json!({ "anyOf": all })
    };
    // As many as just fit by themselves. The clock may say no before on a slow machine.
    let fits = |n: usize| {
        let took = within_limits(&format!("{n} patterns"), Body::Schema(many(n)));
        took.refused.is_none()
    };
    let most = (1..=200).find(|&n| !fits(n)).expect("not all fit") - 1;
    println!("SHARE {most} patterns fit");
    let parameters = json!({"type": "object", "properties": {"p": many(most)}});
    let both = Body::Both(vec![tool(parameters)], many(most));
    let took = within_limits("the same twice", both);
    assert!(took.refused.is_some());
}

#[test]
fn many_names_are_held() {
    for n in [10_000, 90_000, 160_000] {
        let names: Vec<_> = (0..n).map(|i| format!("a{i:06}")).collect();
        let schema = json!({"type": "object", "required": names});
        within_limits(
            &format!("{n} required, none listed"),
            Body::Schema(schema.clone()),
        );
        within_limits(
            &format!("{n} required parameters"),
            Body::Tools(vec![tool(schema)]),
        );
        let tools = names.iter();
        let tools = tools.map(|n| json!({"type": "function", "function": {"name": n}}));
        within_limits(&format!("{n} tools"), Body::Tools(tools.collect()));
        let mut others: Map<_, _> = names.iter().map(|n| (n.clone(), json!({}))).collect();
        let schema = json!({"type": "object", "properties": others, "additionalProperties": true});
        within_limits(
            &format!("{n} listed beside others"),
            Body::Schema(schema.clone()),
        );
        within_limits(
            &format!("{n} parameters beside others"),
            Body::Tools(vec![tool(schema)]),
        );
        others = names.iter().map(|n| (format!("x-{n}"), json!(1))).collect();
        within_limits(&format!("{n} notes"), Body::Schema(others.into()));
    }
}

#[test]
fn many_values_are_held() {
    for part in [1, 4, 30] {
        values(part);
    }
}
fn values(part: usize) {
    for (name, values) in [
        (
            "numbers",
            (0..300_000 / part).map(|i| json!(i)).collect::<Vec<_>>(),
        ),
        (
            "the same number",
            (0..300_000 / part).map(|_| json!(1)).collect(),
        ),
        (
            "words",
            (0..200_000 / part)
                .map(|i| json!(format!("word {i}")))
                .collect(),
        ),
        (
            "long words",
            (0..200 / part)
                .map(|i| json!(format!("{i}{}", "a".repeat(50_000))))
                .collect(),
        ),
        (
            "lists",
            (0..2000 / part).map(|i| json!(vec![i; 300])).collect(),
        ),
    ] {
        let schema = json!({ "enum": values });
        within_limits(
            &format!("enum of {name}, 1/{part}"),
            Body::Schema(schema.clone()),
        );
        within_limits(
            &format!("parameter of {name}, 1/{part}"),
            parameter(schema.clone(), json!({})),
        );
        let refs: Vec<_> = (0..5000).map(|_| json!({"$ref": "#/$defs/e"})).collect();
        let defs = json!({"e": schema, "u": {"anyOf": refs}});
        within_limits(
            &format!("5000 refs to {name}, 1/{part}"),
            parameter(json!({"$ref": "#/$defs/u"}), defs.clone()),
        );
        let schema = json!({"$defs": defs, "$ref": "#/$defs/u"});
        within_limits(
            &format!("5000 refs to {name}, 1/{part}, no call"),
            Body::Schema(schema),
        );
    }
    let mut ways: Vec<Value> = (0..100_000).map(|_| json!({"type": "null"})).collect();
    ways.push(json!({"enum": (0..100_000).map(|i| i % 10).collect::<Vec<_>>()}));
    within_limits(
        "a union and an enum",
        parameter(json!({ "anyOf": ways }), json!({})),
    );
}

#[test]
fn refs_made_to_take_long_are_held() {
    let r = |to: String| json!({"$ref": format!("#/$defs/{to}")});
    // Two ways at every step: 2^30 of them.
    let mut defs = Map::new();
    for i in 0..30 {
        defs.insert(
            format!("a{i}"),
            json!({"anyOf": [r(format!("a{}", i + 1)), r(format!("a{}", i + 1))]}),
        );
    }
    defs.insert("a30".into(), json!({"type": "null"}));
    let defs = Value::from(defs);
    within_limits(
        "two ways, 30 times",
        parameter(r("a0".into()), defs.clone()),
    );
    let schema = json!({"$defs": defs, "$ref": "#/$defs/a0"});
    within_limits("two ways, 30 times, no call", Body::Schema(schema));

    let chain: Map<_, _> = (0..16_000)
        .map(|i| {
            (
                format!("a{i}"),
                match i {
                    15_999 => json!({"type": "null"}),
                    i => r(format!("a{}", i + 1)),
                },
            )
        })
        .collect();
    let schema = json!({"$defs": chain, "$ref": "#/$defs/a0"});
    within_limits("a chain of 16000", Body::Schema(schema));

    // How deep a value must go is known last where it begins.
    let (levels, long) = (60, 480);
    let mut defs = Map::new();
    for (l, i) in (0..levels).flat_map(|l| (0..long).map(move |i| (l, i))) {
        let way = match (i + 1 < long, l + 1 < levels) {
            (true, _) => r(format!("a{l}_{}", i + 1)),
            (_, true) => {
                json!({"type": "array", "minItems": 1, "items": r(format!("a{}_0", l + 1))})
            }
            _ => json!({"type": "null"}),
        };
        defs.insert(format!("a{l}_{i}"), way);
    }
    let schema = json!({"$defs": defs, "$ref": "#/$defs/a0_0"});
    within_limits("60 levels of 480 refs", Body::Schema(schema));

    // One place under many names: each of them is another text.
    let name = "%".repeat(12);
    let spelled = |n: u32| -> String {
        (0..12)
            .map(|i| if n >> i & 1 == 1 { "%25" } else { "%" })
            .collect()
    };
    let refs: Vec<_> = (0..4096).map(|n| r(spelled(n))).collect();
    let big: Vec<_> = (0..200)
        .map(|i| json!({"type": "array", "items": {"const": i}}))
        .collect();
    let schema =
        json!({"$defs": {(name): {"anyOf": big}}, "type": "array", "items": {"anyOf": refs}});
    within_limits("one place, 4096 names", Body::Schema(schema));
}

/// Where the look for unions that begin alike runs out of its steps: it holds the most then.
#[test]
fn a_check_that_runs_out_is_held() {
    // The same fields in another order in each member.
    let orders = |members: usize, fields: usize| {
        let member = |i: usize| {
            let name = |f: usize| format!("f{}", (f * (2 * i + 1)) % fields);
            let mut all: Map<String, Value> = (0..fields)
                .map(|f| (name(f), json!({"type": "string"})))
                .collect();
            all.insert(format!("k{i}"), json!({"type": "integer"}));
            json!({"type": "object", "properties": all})
        };
        json!({"anyOf": (0..members).map(member).collect::<Vec<_>>()})
    };
    let rows = |objects: usize, fields: usize| {
        let field = |f: usize| (format!("f{f}"), json!({"type": "string"}));
        let one =
            json!({"type": "object", "properties": (0..fields).map(field).collect::<Map<_, _>>()});
        let all: Map<String, Value> = (0..objects)
            .map(|o| (format!("o{o}"), one.clone()))
            .collect();
        json!({"type": "object", "required": all.keys().collect::<Vec<_>>(), "properties": all})
    };
    for (name, schema) in [
        ("14 orders of 64 fields", orders(14, 64)),
        ("30 orders of 16 fields", orders(30, 16)),
        ("3 orders of 128 fields", orders(3, 128)),
        ("10 objects of 500 optional fields", rows(10, 500)),
        ("70 objects of 100 optional fields", rows(70, 100)),
    ] {
        let took = within_limits(name, Body::Schema(schema.clone()));
        assert!(took.refused.is_none(), "{name}: {:?}", took.refused);
        within_limits(&format!("{name}, in a call"), parameter(schema, json!({})));
    }
}

#[test]
fn large_and_deep_schemas_are_held() {
    let nested = |n: usize, step: &dyn Fn(Value) -> Value| {
        (0..n).fold(json!({"type": "null"}), |inner, _| step(inner))
    };
    for (name, schema) in [
        (
            "100000 items",
            json!({"type": "array", "prefixItems": vec![json!({}); 100_000]}),
        ),
        ("100000 ways", json!({"anyOf": vec![json!({}); 100_000]})),
        (
            "100000 ways of nothing",
            json!({"anyOf": vec![json!(false); 100_000]}),
        ),
        ("a list of types", json!({"type": vec!["null"; 300_000]})),
        (
            "nested ways",
            nested(60, &|x| json!({"anyOf": [x, {"type": "null"}]})),
        ),
        (
            "nested lists",
            nested(120, &|x| json!({"type": "array", "items": x})),
        ),
        (
            "20 levels, doubled",
            nested(
                16,
                &|x| json!({"type": "object", "properties": {"a": x, "b": x}}),
            ),
        ),
        (
            "a long name",
            json!({"type": "object", "properties": {("n".repeat(3 << 20)): {}}}),
        ),
        ("a long pattern", pattern(&"[a-z]".repeat(500_000))),
        (
            "ranges",
            json!({"anyOf": (0..3000).map(|i| json!({"type": "number",
            "minimum": 0.123456789 + f64::from(i), "maximum": 1e15 + 0.5 + f64::from(i)})).collect::<Vec<_>>()}),
        ),
    ] {
        within_limits(name, Body::Schema(schema.clone()));
        within_limits(&format!("{name}, in a call"), parameter(schema, json!({})));
    }
}

/// Schemas at random from parts that are each made to take long somewhere, and a few characters
/// changed in patterns of the same kind.
#[test]
fn schemas_at_random_are_held() {
    let begun = Instant::now();
    let (mut made, mut refused) = (0, 0);
    // As many as a short while allows, the first ones on every machine.
    for seed in 0..600 {
        if seed > 60 && begun.elapsed() > Duration::from_secs(40) {
            break;
        }
        let mut random = Random::new(seed);
        let schema = any_schema(&mut random, 0);
        let defs = json!({"a": any_schema(&mut random, 1), "b": any_schema(&mut random, 1)});
        let body = match seed % 3 {
            0 => parameter(schema, defs),
            _ => Body::Schema(json!({"$defs": defs, "type": "array", "items": schema})),
        };
        let took = build(body).unwrap_or_else(|| panic!("{seed}: the build does not end"));
        assert!(took.time < LONGEST, "{seed}: {:?}", took.time);
        assert!(took.peak < MOST, "{seed}: {} bytes", took.peak);
        assert!(took.kept < KEPT, "{seed}: {} bytes kept", took.kept);
        match took.refused {
            None => made += 1,
            Some(_) => refused += 1,
        }
    }
    println!("FUZZ {made} made, {refused} refused");
    assert!(made > 5 && refused > 5, "{made} made, {refused} refused");
}

fn below(random: &mut Random, n: usize) -> usize {
    (random.unit() * n as f64) as usize
}
/// Mostly small, sometimes far too many.
fn many(random: &mut Random) -> usize {
    match below(random, 8) {
        0 => 1 + below(random, 20_000),
        1 | 2 => 1 + below(random, 300),
        _ => 1 + below(random, 4),
    }
}
/// `one` and how often it comes: not so often that the test itself has no end.
fn times(one: Value, n: usize) -> (Value, usize) {
    let most = (4 << 20) / one.to_string().len();
    (one, n.min(most).max(1))
}

fn any_schema(random: &mut Random, depth: usize) -> Value {
    if depth > 5 {
        return json!({"type": "integer"});
    }
    let next = |random: &mut Random| any_schema(random, depth + 1);
    match below(random, 13) {
        0 => pattern(&any_pattern(random, 0)),
        1 => json!({"type": "string", "pattern": any_pattern(random, 0),
            "minLength": many(random), "maxLength": 100_000}),
        2 => json!({"$ref": (["#/$defs/a", "#/$defs/b", "#"][below(random, 3)])}),
        3 => {
            let (one, n) = times(next(random), many(random));
            json!({"anyOf": vec![one; n]})
        }
        4 => {
            let n = many(random);
            json!({"enum": (0..n).map(|i| format!("{i}<")).collect::<Vec<_>>()})
        }
        5 => {
            let (one, n) = times(next(random), many(random));
            let fields: Map<_, _> = (0..n).map(|i| (format!("f{i}"), one.clone())).collect();
            json!({"type": "object", "properties": fields, "additionalProperties": n % 2 == 0,
                "required": (0..n / 2).map(|i| format!("f{i}")).collect::<Vec<_>>()})
        }
        6 => {
            let n = many(random);
            json!({"type": "object", "required": (0..n).map(|i| format!("r{i}")).collect::<Vec<_>>()})
        }
        7 => json!({"type": "array", "items": next(random), "minItems": many(random)}),
        8 => {
            let (one, n) = times(next(random), many(random));
            json!({"type": "array", "prefixItems": vec![one; n], "minItems": n / 2})
        }
        9 => {
            json!({"type": "number", "minimum": random.unit() * 1e6, "maximum": 1e6 + random.unit()})
        }
        10 => json!({"type": "object", "additionalProperties": next(random)}),
        11 => json!({"anyOf": [next(random), next(random)]}),
        _ => json!({"type": ["string", "null", "integer"]}),
    }
}

fn any_pattern(random: &mut Random, depth: usize) -> String {
    let parts = 1 + below(random, 4);
    let mut text = String::new();
    for _ in 0..parts {
        let part = match below(random, if depth > 5 { 6 } else { 10 }) {
            0 => "a".into(),
            1 => ".".into(),
            2 => "[^b]".into(),
            3 => "[а-я一-龥]".into(),
            4 => "".into(),
            5 => "$".into(),
            6 => format!(
                "({}|{})",
                any_pattern(random, depth + 1),
                any_pattern(random, depth + 1)
            ),
            7 => "()".into(),
            _ => format!("({})", any_pattern(random, depth + 1)),
        };
        text += &part;
        if part.len() > 1 || part == "." {
            text += ["", "*", "+", "?", "{3}", "{1,40}", "{10000}", "{0,10000}"][below(random, 8)];
        }
    }
    text
}
