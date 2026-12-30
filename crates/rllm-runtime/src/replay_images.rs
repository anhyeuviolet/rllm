//! Prompts with images for the replays of the text model: the images of a prompt of
//! `tools/target/ref/image_prompts.py` with their vectors, what narrows a replay, the two mistakes
//! that a replay has to notice, and which tokens of a reference are clear.
use crate::{
    Result, RuntimeError,
    prompt_image::{IMAGE_VECTOR_WIDTH, PromptImage, check_images},
    replay::{RunPrompt, RunReport},
};
use rllm_checkpoint::safetensors::SavedTensors;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, ops::Range, path::Path};

/// The merge of the vision encoder: a token of an image is 2 x 2 patches.
const MERGE: u64 = 2;

/// The prompts of `prompts.json`, all of which have to be judged: an image at the start, one across
/// the end of a chunk, and two images.
pub const IMAGE_PROMPTS: [&str; 3] = ["image_first", "image_straddle", "image_two"];

fn invalid(what: impl Into<String>) -> RuntimeError {
    RuntimeError::Invalid(what.into())
}

/// An image of a prompt, as `image_prompts.py make-prompts` writes it. `start` is the index of its
/// first `<|image_pad|>`, and `grid_thw` counts patches.
#[derive(Debug, Clone, Deserialize)]
pub struct ImageEntry {
    pub image: String,
    pub start: usize,
    pub tokens: usize,
    pub grid_thw: [u64; 3],
}

/// The image of `entry`, with its vectors from the card of `vision.py make`
/// (`IMAGE/merger.safetensors`, `out`, BF16).
pub fn card_image(card: &Path, entry: &ImageEntry) -> Result<PromptImage> {
    let [t, h, w] = entry.grid_thw;
    let (rows, cols) = (h / MERGE, w / MERGE);
    if t != 1 || h % MERGE != 0 || w % MERGE != 0 || (rows * cols) as usize != entry.tokens {
        return Err(invalid(format!(
            "image {}: grid {:?} is not one of {} tokens",
            entry.image, entry.grid_thw, entry.tokens
        )));
    }
    let mut merger = SavedTensors::open(&card.join(&entry.image).join("merger.safetensors"))?;
    let (shape, vectors) = merger.read_bf16("out")?;
    if shape != [entry.tokens as u64, IMAGE_VECTOR_WIDTH as u64] {
        return Err(invalid(format!(
            "image {}: vectors of shape {shape:?}, not [{}, {IMAGE_VECTOR_WIDTH}]",
            entry.image, entry.tokens
        )));
    }
    let bytes: Vec<u8> = vectors.iter().flat_map(|v| v.to_le_bytes()).collect();
    Ok(PromptImage {
        start: entry.start,
        rows: rows as u32,
        cols: cols as u32,
        id: Sha256::digest(&bytes).into(),
        vectors: vectors.into(),
    })
}

/// What a replay must notice. Both are other images that the model takes without a word, so the
/// code under test stays as it is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mistake {
    /// Each row of an image has the vector of the row after it, and the last that of the first.
    VectorsOneRowOff,
    /// The vectors are right and every position is the index: images of 1 x 1 token.
    IndexPositions,
}

impl Mistake {
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "vectors-one-row-off" => Self::VectorsOneRowOff,
            "index-positions" => Self::IndexPositions,
            _ => return None,
        })
    }

    fn put_in(self, images: Vec<PromptImage>) -> Vec<PromptImage> {
        const W: usize = IMAGE_VECTOR_WIDTH;
        match self {
            Self::VectorsOneRowOff => images
                .into_iter()
                .map(|image| {
                    let mut vectors = image.vectors.to_vec();
                    vectors.rotate_left(W);
                    PromptImage {
                        vectors: vectors.into(),
                        ..image
                    }
                })
                .collect(),
            Self::IndexPositions => images
                .iter()
                .flat_map(|image| {
                    let row = |(at, vector): (usize, &[u16])| PromptImage {
                        start: image.start + at,
                        rows: 1,
                        cols: 1,
                        id: image.id,
                        vectors: vector.into(),
                    };
                    image.vectors.chunks(W).enumerate().map(row)
                })
                .collect(),
        }
    }
}

/// What a replay reads of a reference, and how. By default all of it, without images.
#[derive(Debug, Clone, Default)]
pub struct ReplayOptions<'a> {
    /// The card of `vision.py make`, for a reference whose prompts have images.
    pub card: Option<&'a Path>,
    pub mistake: Option<Mistake>,
    /// This prompt alone.
    pub prompt: Option<&'a str>,
    pub layers: Option<Range<usize>>,
    /// Attention only: feeds the saved input in pieces of so many tokens.
    pub chunk: Option<usize>,
}

impl ReplayOptions<'_> {
    /// The images of `prompt`, with the mistake if there is one.
    pub fn images(&self, prompt: &RunPrompt) -> Result<Vec<PromptImage>> {
        if prompt.images.is_empty() {
            return Ok(Vec::new());
        }
        let card = self
            .card
            .ok_or_else(|| invalid(format!("{} has images: give their card", prompt.name)))?;
        let images = prompt.images.iter().map(|entry| card_image(card, entry));
        let images = images.collect::<Result<Vec<_>>>()?;
        let images = match self.mistake {
            Some(mistake) => mistake.put_in(images),
            None => images,
        };
        check_images(&images, prompt.ids.len())
            .map_err(|e| invalid(format!("{}: {e}", prompt.name)))?;
        Ok(images)
    }

    /// The prompts of `run` that are asked for. A reference with images has all of
    /// [`IMAGE_PROMPTS`] and no others, whichever is asked for: fewer would pass for all.
    pub(crate) fn prompts(&self, run: RunReport) -> Result<Vec<RunPrompt>> {
        let mut prompts = run.run.prompts;
        if self.card.is_some() {
            let with = prompts.iter().filter(|p| !p.images.is_empty());
            let mut names: Vec<_> = with.map(|p| p.name.as_str()).collect();
            names.sort_unstable();
            if names != IMAGE_PROMPTS || prompts.len() != names.len() {
                return Err(RuntimeError::Verification(format!(
                    "the reference has {names:?} with images among {} prompts, not {IMAGE_PROMPTS:?}",
                    prompts.len()
                )));
            }
        }
        if let Some(name) = self.prompt {
            prompts.retain(|p| p.name == name);
        }
        if prompts.is_empty() || prompts.iter().any(|p| p.ids.is_empty()) {
            return Err(invalid(format!(
                "the reference has no such prompt: {:?}",
                self.prompt
            )));
        }
        if self.mistake.is_some() && prompts.iter().all(|p| p.images.is_empty()) {
            return Err(invalid("a mistake with images needs a prompt with images"));
        }
        Ok(prompts)
    }

    /// The layers of `total` that are asked for.
    pub(crate) fn layers(&self, total: usize) -> Result<Range<usize>> {
        let layers = self.layers.clone().unwrap_or(0..total);
        if layers.start >= layers.end || layers.end > total {
            return Err(invalid("layer range out of bounds"));
        }
        Ok(layers)
    }
}

/// The token that a reference chose after a step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Choice {
    pub token: i64,
    pub gap: f64,
    /// Whether another valid computation would choose it too, by the rule of `margins.py`: the
    /// margin of the two best tokens is more than twice its largest change in the variants
    /// `emulated` and `alt`. None if the reference did not run them.
    pub clear: Option<bool>,
}

impl Choice {
    pub fn word(&self) -> &'static str {
        match self.clear {
            Some(true) => "clear",
            Some(false) => "NEAR_TIE",
            None => "UNKNOWN",
        }
    }
}

/// What `run.json` says beside its prompts: the choices, and how far the variant `alt` of the
/// reference is from it after each layer.
#[derive(Deserialize)]
pub struct Variants {
    logits: Vec<Logits>,
    layers: Vec<Drift>,
}

#[derive(Deserialize)]
struct Logits {
    prompt: String,
    step: String,
    variant: String,
    token: i64,
    gap: f64,
    /// The best tokens and their log probabilities, the best first.
    top: Vec<(i64, f64)>,
}

#[derive(Deserialize)]
struct Drift {
    prompt: String,
    step: String,
    layer: usize,
    variant: String,
    rel_l2: f64,
}

impl Variants {
    pub fn read(reference: &Path) -> Result<Self> {
        Ok(serde_json::from_slice(&std::fs::read(
            reference.join("run.json"),
        )?)?)
    }

    pub fn choice(&self, prompt: &str, step: &str) -> Result<Choice> {
        let of = |variant: &str| {
            let mut all = self.logits.iter();
            all.find(|l| l.prompt == prompt && l.step == step && l.variant == variant)
        };
        let base = of("base").ok_or_else(|| invalid(format!("no token after {prompt} {step}")))?;
        let [(a, first), (b, second), ..] = base.top[..] else {
            return Err(invalid(format!("no two best tokens after {prompt} {step}")));
        };
        let margin = first - second;
        let change = |other: &Logits| {
            let top: HashMap<i64, f64> = other.top.iter().copied().collect();
            match (top.get(&a), top.get(&b)) {
                (Some(x), Some(y)) => (x - y - margin).abs(),
                // A token that left the best has no known value.
                _ => f64::INFINITY,
            }
        };
        let clear = of("emulated")
            .zip(of("alt"))
            .map(|(x, y)| margin > 2. * change(x).max(change(y)));
        Ok(Choice {
            token: base.token,
            gap: base.gap,
            clear,
        })
    }

    /// `rel_l2` of `alt` after each layer, in order.
    pub fn alt(&self, prompt: &str, step: &str) -> Vec<f64> {
        let mine = |d: &&Drift| d.prompt == prompt && d.step == step && d.variant == "alt";
        let mut layers: Vec<_> = self.layers.iter().filter(mine).collect();
        layers.sort_by_key(|d| d.layer);
        layers.iter().map(|d| d.rel_l2).collect()
    }
}

pub mod strip;

#[cfg(test)]
mod gpu_tests;
#[cfg(test)]
pub(crate) mod testing;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt_image::positions;
    use std::{fs, path::PathBuf};

    const W: usize = IMAGE_VECTOR_WIDTH;

    /// A card with the image `a` of 2 x 3 tokens, whose row `r` holds `r + 1` everywhere.
    fn card(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("rllm-c117-{name}-{}", std::process::id()));
        fs::create_dir_all(dir.join("a")).unwrap();
        let header = format!(
            r#"{{"out":{{"dtype":"BF16","shape":[6,{W}],"data_offsets":[0,{}]}}}}"#,
            12 * W
        );
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend(header.bytes());
        raw.extend((0..6 * W).flat_map(|i| ((i / W) as u16 + 1).to_le_bytes()));
        fs::write(dir.join("a/merger.safetensors"), raw).unwrap();
        dir
    }

    fn prompt(images: &str) -> RunPrompt {
        let ids: Vec<i64> = (0..12).collect();
        let raw = format!(r#"{{"name":"p","ids":{ids:?},"rope_delta":-3,"images":{images}}}"#);
        serde_json::from_str(&raw).unwrap()
    }

    const ONE: &str = r#"[{"image":"a","start":2,"tokens":6,"grid_thw":[1,4,6]}]"#;

    #[test]
    fn an_image_of_the_card_goes_where_the_prompt_says() {
        let dir = card("reads");
        let options = ReplayOptions {
            card: Some(&dir),
            ..Default::default()
        };
        let images = options.images(&prompt(ONE)).unwrap();
        assert_eq!((images[0].rows, images[0].cols, images[0].start), (2, 3, 2));
        assert_eq!(images[0].row(4).unwrap(), [3; W]);
        // A text prompt needs no card, and a prompt with images is not read without one.
        let text: RunPrompt = serde_json::from_str(r#"{"name":"t","ids":[1]}"#).unwrap();
        let bare = ReplayOptions::default();
        assert!(bare.images(&text).unwrap().is_empty());
        assert!(bare.images(&prompt(ONE)).is_err());
        for (bad, why) in [
            (ONE.replace("\"tokens\":6", "\"tokens\":5"), "not one of 5"),
            (ONE.replace("[1,4,6]", "[1,5,6]"), "not one of 6"),
            (
                ONE.replace("\"tokens\":6", "\"tokens\":4")
                    .replace("[1,4,6]", "[1,4,4]"),
                "vectors of shape",
            ),
            (ONE.replace("\"start\":2", "\"start\":7"), "past the prompt"),
            (ONE.replace("\"a\"", "\"none\""), "none"),
        ] {
            let e = options.images(&prompt(&bad)).unwrap_err().to_string();
            assert!(e.contains(why), "{bad}: {e}");
        }
        fs::remove_dir_all(dir).unwrap();
    }

    /// The model takes both mistakes, and each changes what it says and nothing else.
    #[test]
    fn a_mistake_is_other_images_that_the_model_takes() {
        let dir = card("mistakes");
        let of = |mistake| {
            let options = ReplayOptions {
                card: Some(&dir),
                mistake,
                ..Default::default()
            };
            options.images(&prompt(ONE)).unwrap()
        };
        let right = of(None);
        let vectors = |images: &[PromptImage]| -> Vec<u16> {
            images.iter().flat_map(|i| i.vectors.to_vec()).collect()
        };
        let off = of(Some(Mistake::VectorsOneRowOff));
        assert_eq!(positions(&off, 0, 12), positions(&right, 0, 12));
        let firsts: Vec<u16> = vectors(&off).chunks(W).map(|row| row[0]).collect();
        assert_eq!(firsts, [2, 3, 4, 5, 6, 1]);
        let index = of(Some(Mistake::IndexPositions));
        assert_eq!(vectors(&index), vectors(&right));
        let indices: Vec<_> = (0..12).map(|i| [i; 3]).collect();
        assert_eq!(positions(&index, 0, 12), indices);
        assert_ne!(positions(&right, 0, 12), indices);
        fs::remove_dir_all(dir).unwrap();
        for (name, mistake) in [
            ("vectors-one-row-off", Some(Mistake::VectorsOneRowOff)),
            ("index-positions", Some(Mistake::IndexPositions)),
            ("none", None),
        ] {
            assert_eq!(Mistake::named(name), mistake);
        }
    }

    #[test]
    fn a_replay_is_narrowed_to_what_the_reference_has() {
        let run = || -> RunReport {
            serde_json::from_str(
                r#"{"run":{"layers":4,"prompts":[{"name":"a","ids":[1]},{"name":"b","ids":[2]}]}}"#,
            )
            .unwrap()
        };
        let all = ReplayOptions::default();
        assert_eq!(all.prompts(run()).unwrap().len(), 2);
        assert_eq!(all.layers(4).unwrap(), 0..4);
        let of = |prompt, layers, mistake| ReplayOptions {
            prompt,
            layers,
            mistake,
            ..Default::default()
        };
        let one = of(Some("b"), Some(1..3), None);
        assert_eq!(one.prompts(run()).unwrap()[0].ids, [2]);
        assert_eq!(one.layers(4).unwrap(), 1..3);
        assert!(one.layers(2).is_err());
        assert!(of(Some("c"), None, None).prompts(run()).is_err());
        // Without an image there is nothing to get wrong, and the replay would pass.
        let mistake = Some(Mistake::IndexPositions);
        assert!(of(None, None, mistake).prompts(run()).is_err());
    }

    /// Each part reads its prompts here, so none of them can say OK to a part of the reference.
    #[test]
    fn a_reference_with_images_has_all_three_prompts() {
        let options = |prompt| ReplayOptions {
            card: Some(Path::new("card")),
            prompt,
            ..Default::default()
        };
        let run = |names: &[&str], images: &str| -> RunReport {
            let one = |name: &&str| format!(r#"{{"name":"{name}","ids":[1],"images":{images}}}"#);
            let prompts: Vec<_> = names.iter().map(one).collect();
            let raw = format!(
                r#"{{"run":{{"layers":4,"prompts":[{}]}}}}"#,
                prompts.join(",")
            );
            serde_json::from_str(&raw).unwrap()
        };
        let written = ["image_first", "image_straddle", "image_two"];
        assert_eq!(options(None).prompts(run(&written, ONE)).unwrap().len(), 3);
        let one = options(Some("image_two")).prompts(run(&written, ONE));
        assert_eq!(one.unwrap().len(), 1);
        for names in [
            &written[..2],
            &written[1..],
            &["image_first"],
            &[],
            &["image_first", "image_straddle", "image_two", "image_two"],
            &["image_first", "image_straddle", "image_three"],
        ] {
            for prompt in [None, Some("image_first")] {
                let e = options(prompt).prompts(run(names, ONE)).unwrap_err();
                assert!(matches!(e, RuntimeError::Verification(_)), "{names:?}: {e}");
            }
        }
        // The names without the images are no such prompts.
        assert!(options(None).prompts(run(&written, "[]")).is_err());
    }

    #[test]
    fn a_token_is_clear_by_the_rule_of_the_margins() {
        let entry = |variant: &str, a: f64, b: f64| {
            format!(
                r#"{{"prompt":"p","step":"prefill","variant":"{variant}","token":7,"gap":{},"top":[[7,{a}],[9,{b}],[4,-9.0]],"size":3}}"#,
                a - b
            )
        };
        let choice = |entries: &[String]| {
            let raw = format!(r#"{{"layers":[],"logits":[{}]}}"#, entries.join(","));
            let variants: Variants = serde_json::from_str(&raw).unwrap();
            variants.choice("p", "prefill").unwrap()
        };
        let base = entry("base", -0.5, -1.5);
        // The margin of 1 changes by 0.25 and 0.375: clear, for twice that is less than it.
        let near = [
            base.clone(),
            entry("emulated", -0.5, -1.25),
            entry("alt", -0.5, -1.875),
        ];
        let got = choice(&near);
        assert_eq!((got.token, got.clear, got.word()), (7, Some(true), "clear"));
        // By 0.5: not more than twice.
        let tie = [
            base.clone(),
            entry("emulated", -0.5, -1.5),
            entry("alt", -0.5, -2.),
        ];
        assert_eq!(choice(&tie).word(), "NEAR_TIE");
        // The second token is no longer among the best of a variant.
        let left = entry("alt", -0.5, -1.5).replace("[9,", "[8,");
        let left = [base.clone(), entry("emulated", -0.5, -1.5), left];
        assert_eq!(choice(&left).clear, Some(false));
        assert_eq!(choice(&[base]).word(), "UNKNOWN");
    }

    #[test]
    fn the_drift_of_the_variant_is_in_the_order_of_the_layers() {
        let raw = r#"{"logits":[],"layers":[
            {"prompt":"p","step":"prefill","layer":1,"variant":"alt","rel_l2":0.5,"max_abs":1},
            {"prompt":"p","step":"prefill","layer":0,"variant":"alt","rel_l2":0.25,"max_abs":1},
            {"prompt":"p","step":"prefill","layer":0,"variant":"noact","rel_l2":0.75,"max_abs":1},
            {"prompt":"p","step":"decode","layer":0,"variant":"alt","rel_l2":1.0,"max_abs":1}]}"#;
        let variants: Variants = serde_json::from_str(raw).unwrap();
        assert_eq!(variants.alt("p", "prefill"), [0.25, 0.5]);
        assert!(variants.choice("p", "prefill").is_err());
        // What Python writes for an infinite change is no JSON, wherever it stands in the file:
        // replay-images.sh takes it out first.
        for (change, reads) in [("Infinity", false), ("null", true)] {
            let raw = format!(r#"{{"logits":[],"layers":[],"first_token":{{"change":{change}}}}}"#);
            assert_eq!(serde_json::from_str::<Variants>(&raw).is_ok(), reads);
        }
    }

    /// The first text reference: the rule finds the near ties that `margins.py` finds, and the prompts
    /// have no images. The file is not in git.
    #[test]
    #[ignore = "needs run.json of the text reference (RLLM_TEXT_REF)"]
    fn the_near_ties_of_the_text_reference_are_those_of_margins_py() {
        let dir = PathBuf::from(std::env::var_os("RLLM_TEXT_REF").expect("set RLLM_TEXT_REF"));
        let variants = Variants::read(&dir).unwrap();
        let run: RunReport =
            serde_json::from_slice(&fs::read(dir.join("run.json")).unwrap()).unwrap();
        for p in &run.run.prompts {
            assert!(p.images.is_empty());
            for step in ["prefill", "decode"] {
                let got = variants.choice(&p.name, step).unwrap();
                println!("{} {step} {got:?}", p.name);
                // As `margins.py` prints them.
                let near = matches!(
                    (p.name.as_str(), step),
                    ("one_token", _) | ("chat", "prefill")
                );
                assert_eq!(got.clear, Some(!near), "{} {step}", p.name);
                assert_eq!(variants.alt(&p.name, step).len(), 40);
            }
        }
    }
}
