//! Made-up references with images, in the files that `reference.py stream --images` leaves.
use super::*;
use serde_json::{Value, json};
use std::{collections::BTreeMap, fs, path::PathBuf};

pub(crate) const PAD: i64 = 248_056;
const W: usize = IMAGE_VECTOR_WIDTH;

pub(crate) struct Folder(pub PathBuf);
impl Folder {
    pub fn new(name: &str) -> Result<Self> {
        let dir = std::env::temp_dir().join(format!("rllm-c117-{name}-{}", std::process::id()));
        fs::create_dir_all(&dir)?;
        Ok(Self(dir))
    }
}
impl Drop for Folder {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// A safetensors file to be.
#[derive(Default)]
pub(crate) struct Saved(BTreeMap<String, (&'static str, Vec<usize>, Vec<u8>)>);
impl Saved {
    fn put(&mut self, key: &str, kind: &'static str, shape: &[usize], raw: Vec<u8>) {
        self.0.insert(key.into(), (kind, shape.to_vec(), raw));
    }
    pub fn bf16(&mut self, key: &str, shape: &[usize], x: &[u16]) {
        let raw = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(key, "BF16", shape, raw);
    }
    pub fn f32(&mut self, key: &str, shape: &[usize], x: &[f32]) {
        let raw = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(key, "F32", shape, raw);
    }
    pub fn i32(&mut self, key: &str, shape: &[usize], x: &[i32]) {
        let raw = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.put(key, "I32", shape, raw);
    }
    pub fn i64(&mut self, key: &str, shape: &[usize], x: impl IntoIterator<Item = i64>) {
        let raw = x.into_iter().flat_map(i64::to_le_bytes).collect();
        self.put(key, "I64", shape, raw);
    }
    pub fn write(self, path: &Path) -> Result<()> {
        let (mut header, mut payload) = (BTreeMap::new(), Vec::new());
        for (key, (kind, shape, raw)) in self.0 {
            let begin = payload.len();
            payload.extend(raw);
            let offsets = [begin, payload.len()];
            let entry = json!({"dtype": kind, "shape": shape, "data_offsets": offsets});
            header.insert(key, entry);
        }
        let header = serde_json::to_vec(&header)?;
        let mut raw = (header.len() as u64).to_le_bytes().to_vec();
        raw.extend(header);
        raw.extend(payload);
        fs::create_dir_all(path.parent().expect("a file in a folder"))?;
        Ok(fs::write(path, raw)?)
    }
}

/// A prompt of `len` tokens with an image of `grid` tokens (rows, columns) at each start.
pub(crate) struct Prompt {
    pub name: &'static str,
    pub ids: Vec<i64>,
    images: Vec<(String, usize, [usize; 2])>,
}

impl Prompt {
    pub fn new(name: &'static str, vocab: i64, len: usize, images: &[(usize, [usize; 2])]) -> Self {
        let mut ids: Vec<i64> = (0..len as i64)
            .map(|i| (i * i * 31 + i * 7) % vocab)
            .collect();
        for &(start, [rows, cols]) in images {
            ids[start..start + rows * cols].fill(PAD % vocab);
        }
        let named = |(nth, &(start, grid)): (usize, &(usize, [usize; 2]))| {
            (format!("{name}-{nth}"), start, grid)
        };
        Self {
            name,
            ids,
            images: images.iter().enumerate().map(named).collect(),
        }
    }

    fn entry(&self) -> Value {
        let image = |(image, start, [rows, cols]): &(String, usize, [usize; 2])| {
            json!({"image": image, "start": start, "tokens": rows * cols,
                   "grid_thw": [1, rows * 2, cols * 2]})
        };
        let mut entry = json!({"name": self.name, "ids": self.ids});
        if !self.images.is_empty() {
            entry["images"] = self.images.iter().map(image).collect();
        }
        entry
    }

    /// Writes the images into `card`, whose row `k` of all of a prompt is `vector(k)`.
    pub fn write_card(&self, card: &Path, vector: impl Fn(usize) -> Vec<u16>) -> Result<()> {
        let mut k = 0;
        for (image, _, [rows, cols]) in &self.images {
            let n = rows * cols;
            let rows: Vec<u16> = (k..k + n).flat_map(&vector).collect();
            k += n;
            let mut file = Saved::default();
            file.bf16("out", &[n, W], &rows);
            file.write(&card.join(image).join("merger.safetensors"))?;
        }
        Ok(())
    }

    /// The position (T, H, W) of every token and of the one after them, counted token by token
    /// and not with the function under test.
    pub fn positions(&self) -> Vec<[usize; 3]> {
        let (mut at, mut next) = (Vec::new(), 0);
        while at.len() <= self.ids.len() {
            let here = |(_, start, _): &&(String, usize, [usize; 2])| *start == at.len();
            match self.images.iter().find(here) {
                Some((_, _, [rows, cols])) => {
                    for r in 0..*rows {
                        at.extend((0..*cols).map(|c| [next, next + r, next + c]));
                    }
                    next += rows.max(cols);
                }
                None => {
                    at.push([next; 3]);
                    next += 1;
                }
            }
        }
        at
    }

    /// `inputs.safetensors` of a step that reads `ids` after `past` tokens. `row(id)` is the
    /// embedding of a token and `vector(k)` that of the image rows.
    pub fn write_inputs(
        &self,
        path: &Path,
        (past, ids): (usize, &[i64]),
        row: impl Fn(i64) -> Vec<u16>,
        vector: impl Fn(usize) -> Vec<u16>,
    ) -> Result<()> {
        let n = ids.len();
        let (mut embeds, mut k) = (Vec::with_capacity(n * W), 0);
        for (i, &id) in ids.iter().enumerate() {
            let inside = |(_, start, [r, c]): &(String, usize, [usize; 2])| {
                (*start..start + r * c).contains(&(past + i))
            };
            if self.images.iter().any(inside) {
                embeds.extend(vector(k));
                k += 1;
            } else {
                embeds.extend(row(id));
            }
        }
        let at = &self.positions()[past..past + n];
        let (cos, sin) = crate::attention::rotary_at(at, 1e7);
        let mut file = Saved::default();
        file.i64("input_ids", &[1, n], ids.iter().copied());
        file.bf16("embeds", &[1, n, W], &embeds);
        file.bf16("cos", &[1, n, 64], &cos);
        file.bf16("sin", &[1, n, 64], &sin);
        file.i64("mask", &[1, past + n + 1], 0..=(past + n) as i64);
        let axes = (0..3).flat_map(|axis| at.iter().map(move |p| p[axis] as i64));
        file.i64("positions", &[3, n], axes);
        file.write(path)
    }
}

/// `run.json`. `tokens` are those after the steps of the prompts, and whether each is clear. The
/// variant `alt` is a hundredth away after every layer.
pub(crate) fn write_run(
    to: &Path,
    layers: usize,
    prompts: &[Prompt],
    tokens: &[(&str, &str, i64, bool)],
) -> Result<()> {
    let logits = tokens.iter().flat_map(|&(prompt, step, token, clear)| {
        ["base", "emulated", "alt"].map(|variant| {
            // The margin of 1 of the base goes to 0.25 in the variants of a near tie.
            let gap = if clear || variant == "base" { 1. } else { 0.25 };
            json!({"prompt": prompt, "step": step, "variant": variant, "token": token,
                   "gap": gap, "top": [[token, -0.5], [token + 1, -0.5 - gap]]})
        })
    });
    let layers_of = |&(prompt, step, _, _): &(&str, &str, i64, bool)| {
        let entry = move |layer: usize| {
            json!({"prompt": prompt, "step": step, "layer": layer, "variant": "alt",
                   "rel_l2": 0.01})
        };
        (0..layers).map(entry).collect::<Vec<_>>()
    };
    let drift: Vec<_> = tokens.iter().flat_map(layers_of).collect();
    let run = json!({
        "layers": drift, "logits": logits.collect::<Vec<_>>(),
        "run": {"layers": layers, "prompts": prompts.iter().map(Prompt::entry).collect::<Vec<_>>()},
    });
    Ok(fs::write(to.join("run.json"), run.to_string())?)
}

#[test]
fn the_positions_written_are_those_of_the_engine() {
    let prompt = Prompt::new("p", 256, 40, &[(3, [2, 5]), (15, [4, 3])]);
    let image = |(_, start, [rows, cols]): &(String, usize, [usize; 2])| PromptImage {
        start: *start,
        rows: *rows as u32,
        cols: *cols as u32,
        id: [0; 32],
        vectors: vec![0; rows * cols * W].into(),
    };
    let images: Vec<_> = prompt.images.iter().map(image).collect();
    assert_eq!(
        prompt.positions(),
        crate::prompt_image::positions(&images, 0, 41)
    );
}
