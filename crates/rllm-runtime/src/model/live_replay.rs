//! The whole model on the prompts of a reference: what enters its layers to the bit, the token
//! after the prompt and after the step behind it where the reference is not near a tie, and how far
//! each layer drifts. The drift has no limit: `tolerance.json` holds blocks to it, each from its
//! own saved input, and after 40 layers another valid computation of the reference itself (`alt`)
//! is tens of percent away. It is printed beside that of `alt`.
//!
//! The tokens of a prompt over the budget of the selection (2,048 tokens) are notes and no verdict:
//! the blocks on the same inputs in the same chunks decide, other tokens are to look into.
use super::*;
use crate::{
    replay::{RunReport, diff_bf16},
    replay_images::{Choice, ReplayOptions, Variants},
};
use rllm_checkpoint::safetensors::SavedTensors;
use serde_json::json;

fn wrong(what: String) -> RuntimeError {
    RuntimeError::Verification(what)
}

/// The best token of a row of logits, the first of several alike, and its lead over the next.
fn best(logits: &[u16]) -> Result<(i64, f32)> {
    let (mut first, mut second) = ((0, f32::NEG_INFINITY), f32::NEG_INFINITY);
    for (id, &x) in logits.iter().enumerate() {
        let x = bf16_to_f32(x);
        if !x.is_finite() {
            return Err(wrong(format!("logit {id} is not finite")));
        }
        if x > first.1 {
            (first, second) = ((id as i64, x), first.1);
        } else {
            second = second.max(x);
        }
    }
    Ok((first.0, first.1 - second))
}

/// How the tokens of a replay are held to those of the reference.
#[derive(Default)]
struct Tokens {
    clear: usize,
    near: usize,
    /// Of long prompts, whatever they are.
    notes: usize,
    wrong: Vec<String>,
}

impl Tokens {
    /// Judges the token `got` that the path `way` gives after `at`, or only notes it after a `long`
    /// prompt. A reference that cannot say whether its token is clear is missed in either case.
    fn judge(&mut self, at: &str, way: &str, got: i64, want: Choice, long: bool) {
        let same = got == want.token;
        let verdict = match want.clear {
            None => {
                self.wrong.push(format!(
                    "{at} {way}: the reference has no variants to tell whether its token is clear"
                ));
                "MISSED"
            }
            Some(_) if long => {
                self.notes += 1;
                match same {
                    true => "NOTE, same, a long prompt",
                    false => "NOTE, other, a long prompt",
                }
            }
            Some(true) => {
                self.clear += 1;
                if !same {
                    self.wrong
                        .push(format!("{at} {way}: token {got}, not {}", want.token));
                }
                if same { "OK" } else { "MISSED" }
            }
            Some(false) => {
                self.near += 1;
                match same {
                    true => "same, not judged",
                    false => "other, not judged",
                }
            }
        };
        println!(
            "FIRST_TOKEN {at} {way} token {got} reference {} gap {:.4} {}: {verdict}",
            want.token,
            want.gap,
            want.word()
        );
    }
}

/// From this ratio on a drift is pointed out. Chosen before the first run. It is no limit and gives
/// no verdict.
const FAR: f64 = 10.;

/// How far the layers drift against the variant `alt` of the reference, which is the reference
/// computed another valid way. `run.json` has the drift of `alt` over all rows of a prompt and not
/// by chunk, so the drift here is over all rows too, of all chunks together.
#[derive(Default)]
struct Ratios {
    /// The worst of each layer, and after which prompt and step.
    worst: Vec<(f64, String)>,
    notes: Vec<String>,
}

impl Ratios {
    fn add(&mut self, at: &str, drift: &[f64], alt: &[f64]) {
        if alt.len() != drift.len() {
            let (n, of) = (alt.len(), drift.len());
            self.notes.push(format!(
                "{at}: the reference has the drift of alt for {n} of {of} layers, so there is no ratio"
            ));
            return;
        }
        self.worst
            .resize(self.worst.len().max(drift.len()), (0., String::new()));
        let mut far = Vec::new();
        for (i, (&drift, &alt)) in drift.iter().zip(alt).enumerate() {
            let ratio = match drift == 0. {
                true => 0.,
                false => drift / alt,
            };
            if ratio > FAR {
                far.push(format!("layer {i} {ratio:.1}"));
            }
            if ratio > self.worst[i].0 {
                self.worst[i] = (ratio, at.into());
            }
        }
        if !far.is_empty() {
            self.notes.push(format!(
                "{at}: DRIFT OVER {FAR} TIMES THAT OF alt: {}",
                far.join(", ")
            ));
        }
    }

    fn report(&self) {
        for (i, (ratio, at)) in self.worst.iter().enumerate() {
            println!("LIVE_RATIO layer {i} worst {ratio:.3} {at}");
        }
        for note in &self.notes {
            println!("NOTE {note}");
        }
    }
}

impl Model<'_> {
    /// Reads every prompt of `reference` that `options` ask for as `Model::read` cuts it, in chunks
    /// of [`PREFILL_CHUNK`] tokens, then steps over the token that the reference stepped over. Then
    /// again the way the service reads and steps, for the tokens alone. An error of the kind
    /// `Verification` says what does not hold, after every prompt has been read.
    pub fn replay_prompts(&mut self, reference: &Path, options: &ReplayOptions<'_>) -> Result<()> {
        if options.layers.is_some() || options.chunk.is_some() {
            return Err(RuntimeError::Invalid(
                "the whole model reads all layers, in its own chunks".into(),
            ));
        }
        let run: RunReport = serde_json::from_slice(&std::fs::read(reference.join("run.json"))?)?;
        if run.run.layers != self.manifest.config.text_config.num_hidden_layers {
            return Err(RuntimeError::Invalid("incomplete reference".into()));
        }
        let variants = Variants::read(reference)?;
        let (mut tokens, mut ratios) = (Tokens::default(), Ratios::default());
        let mut inputs = Vec::new();
        for prompt in options.prompts(run)? {
            let images = options.images(&prompt)?;
            let long = prompt.ids.len() > self.attention.budget();
            let mut session = self.session_for(prompt.ids.len() + 1, false)?;
            session.set_images(images.clone())?;
            let mut stepped = 0;
            for step in ["prefill", "decode"] {
                let at = format!("{} {step}", prompt.name);
                let dir = reference.join(&prompt.name).join(step);
                let mut saved = SavedTensors::open(&dir.join("inputs.safetensors"))?;
                let ids = saved.read_i64("input_ids")?.1;
                if step == "prefill" && ids != prompt.ids || step == "decode" && ids.len() != 1 {
                    return Err(RuntimeError::Invalid(format!("{at}: unexpected input IDs")));
                }
                stepped = ids[0];
                let want = Inputs {
                    embeds: saved.read_bf16("embeds")?.1,
                    cos: saved.read_bf16("cos")?.1,
                    sin: saved.read_bf16("sin")?.1,
                };
                let mut logits = Vec::new();
                // Of each layer the squares of the differences and of the reference, over all rows.
                let mut squares = Vec::<[f64; 2]>::new();
                let mut chunks = Vec::new();
                for (nth, chunk) in ids.chunks(PREFILL_CHUNK).enumerate() {
                    let from = nth * PREFILL_CHUNK;
                    let found = self.other_inputs(chunk, &session, &want, from)?;
                    inputs.extend(found.into_iter().map(|what| format!("{at}: {what}")));
                    let mut drift = Vec::new();
                    let mut observe = |_: usize, i: usize, x: &[u16]| -> Result<()> {
                        let file = dir.join(format!("layer_{i:02}.safetensors"));
                        let out =
                            SavedTensors::open(&file)?.read_bf16(&format!("layers.{i}.out"))?;
                        let start = from * 4 * 2048;
                        let want = out.1.get(start..start + x.len()).ok_or_else(|| {
                            RuntimeError::Invalid(format!("{at}: layer {i} has too few rows"))
                        })?;
                        let rel = diff_bf16(x, want)?.rel_l2;
                        drift.push(rel);
                        let own: f64 = want
                            .iter()
                            .map(|&v| f64::from(bf16_to_f32(v)).powi(2))
                            .sum();
                        if squares.len() <= i {
                            squares.resize(i + 1, [0.; 2]);
                        }
                        squares[i][0] += rel * rel * own;
                        squares[i][1] += own;
                        Ok(())
                    };
                    let last = from + chunk.len() == ids.len();
                    logits = self.read_observed(chunk, &mut session, last, &mut observe)?;
                    chunks.push(json!({"from": from, "tokens": chunk.len(), "layers": drift}));
                }
                let whole = squares.iter().map(|[d, own]| (d / own.max(1e-30)).sqrt());
                let whole: Vec<f64> = whole.collect();
                let alt = variants.alt(&prompt.name, step);
                println!(
                    "LIVE_DRIFT {}",
                    json!({"prompt": prompt.name, "step": step, "chunks": chunks,
                           "layers": whole, "reference_alt": alt})
                );
                ratios.add(&at, &whole, &alt);
                let want = variants.choice(&prompt.name, step)?;
                tokens.judge(&at, "layers", best(&logits)?.0, want, long);
            }
            self.close(session);
            if self.accel.is_some() {
                let served = self.serve(&prompt.ids, images, stepped)?;
                for (step, got) in ["prefill", "decode"].into_iter().zip(served) {
                    let want = variants.choice(&prompt.name, step)?;
                    let at = format!("{} {step}", prompt.name);
                    tokens.judge(&at, "served", got, want, long);
                }
            }
        }
        println!(
            "TOKENS clear={} wrong={} not judged={} of long prompts, noted only={}",
            tokens.clear,
            tokens.wrong.len(),
            tokens.near,
            tokens.notes
        );
        ratios.report();
        let mut missed = inputs;
        missed.extend(tokens.wrong);
        if tokens.clear == 0 {
            missed.push("no token of the reference is clear: nothing was judged".into());
        }
        for what in &missed {
            println!("MISSED {what}");
        }
        match missed.first() {
            None => Ok(()),
            Some(first) => Err(wrong(format!("{} of them, first {first}", missed.len()))),
        }
    }

    /// Reads `chunk` in the layers of `forward`, and after the `last` one gives the logits as
    /// `forward_draw` makes them: of the last row alone, so of any chunk in the same room.
    fn read_observed(
        &mut self,
        chunk: &[i64],
        session: &mut Session,
        last: bool,
        observe: &mut Observer<'_>,
    ) -> Result<Vec<u16>> {
        let _guard = self.workspace.enter();
        let tokens = &[chunk.to_vec()];
        let hidden = self.run_layers(tokens, std::slice::from_mut(session), Some(observe))?;
        let logits = match last {
            true => {
                let logits = self.last_logits(&hidden[0])?;
                self.stream.clone_dtoh(&*logits)?
            }
            false => Vec::new(),
        };
        self.stream.synchronize()?;
        self.stream.context().check_err()?;
        session.remaining -= chunk.len();
        session.broken = false;
        Ok(logits)
    }

    /// What differs between the inputs of the layers for `chunk`, the next tokens of `session`,
    /// and the rows from `from` on that the reference saved.
    fn other_inputs(
        &self,
        chunk: &[i64],
        session: &Session,
        want: &Inputs,
        from: usize,
    ) -> Result<Vec<String>> {
        let _guard = self.workspace.enter();
        let n = chunk.len();
        let four = self
            .stream
            .clone_dtoh(&*self.chunk_embedding(chunk, session)?)?;
        let rope = self.chunk_rope(&session.images, session.len(), n)?;
        let (cos, sin) = rope.read(&self.stream)?;
        let mut found = Vec::new();
        for (name, got, streams, want) in [
            ("embeds", four, 4, &want.embeds),
            ("cos", cos, 1, &want.cos),
            ("sin", sin, 1, &want.sin),
        ] {
            let width = got.len() / n / streams;
            let rows = want.get(from * width..(from + n) * width).ok_or_else(|| {
                RuntimeError::Invalid(format!("the reference has too few rows of {name}"))
            })?;
            let mut pairs = got.chunks(width * streams).zip(rows.chunks(width));
            if let Some(at) = pairs.position(|(got, row)| got.chunks(width).any(|one| one != row)) {
                found.push(format!("{name} differ from token {} on", from + at));
            }
        }
        Ok(found)
    }

    /// The tokens after a prompt and after `stepped`, as the service reads and steps.
    fn serve(
        &mut self,
        prompt: &[i64],
        images: Vec<PromptImage>,
        stepped: i64,
    ) -> Result<[i64; 2]> {
        let id = |&id: &i64| {
            u32::try_from(id).map_err(|_| RuntimeError::Invalid(format!("no token {id}")))
        };
        let prompt = prompt.iter().map(id).collect::<Result<Vec<_>>>()?;
        let (greedy, mut random) = (Sampling::GREEDY, Random::new(0));
        let mut session = self.session_for(prompt.len() + 1, false)?;
        session.set_images(images)?;
        let first = self.prefill_and_draw(&prompt, &mut session, &greedy, &mut random)?;
        let feed = Feed {
            session: &mut session,
            tokens: &[id(&stepped)?],
            sampling: &greedy,
            random: &mut random,
        };
        let next = self.step(&mut [feed]).remove(0)?;
        self.close(session);
        Ok([first.into(), next[0].into()])
    }
}

/// What the reference saved of the inputs of its layers, a row for each token.
struct Inputs {
    embeds: Vec<u16>,
    cos: Vec<u16>,
    sin: Vec<u16>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rllm_checkpoint::fp8::f32_to_bf16_rne as bf;

    #[test]
    fn the_first_of_the_best_tokens_and_its_lead() {
        assert_eq!(best(&[1., 3., 2., 3.].map(bf)).unwrap(), (1, 0.));
        assert_eq!(best(&[4., 3., 1.].map(bf)).unwrap(), (0, 1.));
        assert_eq!(best(&[-4., -3., -1.].map(bf)).unwrap(), (2, 2.));
        assert!(best(&[bf(1.), 0x7fc0]).is_err());
    }

    /// The rows of a ratio are those of the prompt, and what is far is said once for each step.
    #[test]
    fn a_drift_far_beyond_the_variant_is_pointed_out() {
        let mut ratios = Ratios::default();
        ratios.add("a prefill", &[0., 0.02, 0.5], &[0.01, 0.01, 0.05]);
        // Exactly the bound is not over it.
        assert!(ratios.notes.is_empty(), "{:?}", ratios.notes);
        ratios.add("b prefill", &[0.11, 0.01, 0.], &[0.01, 0.01, 0.]);
        let worst: Vec<_> = ratios
            .worst
            .iter()
            .map(|(r, at)| (r.round(), &at[..1]))
            .collect();
        assert_eq!(worst, [(11., "b"), (2., "a"), (10., "a")]);
        let far = "b prefill: DRIFT OVER 10 TIMES THAT OF alt: layer 0 11.0";
        assert_eq!(ratios.notes, [far]);
        // A drift where alt has none is far, and without alt that is said.
        ratios.add("c decode", &[0.1, 0., 0.], &[0.; 3]);
        assert!(ratios.notes[1].ends_with("layer 0 inf"));
        ratios.add("d decode", &[0.1; 3], &[]);
        assert!(ratios.notes[2].contains("0 of 3 layers"));
        ratios.report();
    }

    /// Only a clear token of the reference can be missed, and never after a long prompt.
    #[test]
    fn a_near_tie_is_never_judged() {
        let mut tokens = Tokens::default();
        let want = |clear| Choice {
            token: 7,
            gap: 1.,
            clear,
        };
        tokens.judge("a", "layers", 7, want(Some(true)), false);
        for got in [7, 8] {
            tokens.judge("a", "layers", got, want(Some(false)), false);
            tokens.judge("long", "served", got, want(Some(false)), true);
            tokens.judge("long", "served", got, want(Some(true)), true);
        }
        assert_eq!((tokens.clear, tokens.near, tokens.notes), (1, 2, 4));
        assert!(tokens.wrong.is_empty());
        tokens.judge("b", "served", 8, want(Some(true)), false);
        assert_eq!(tokens.wrong, ["b served: token 8, not 7"]);
        // A reference that cannot tell gives no verdict, though the token is the same.
        for long in [false, true] {
            tokens.judge("c", "layers", 7, want(None), long);
        }
        assert_eq!(tokens.wrong.len(), 3);
        assert!(tokens.wrong[2].contains("no variants to tell"));
    }
}
