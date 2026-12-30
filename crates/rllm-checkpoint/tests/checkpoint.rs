//! A small checkpoint in three shards, and what happens when parts of it are wrong.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};

use rllm_checkpoint::manifest::{Identity, Manifest, sha256};
use rllm_checkpoint::placement::{
    Limits, Placement, plan, plan_with_paged_kv, plan_with_paged_kv_in, plan_with_workspace,
};
use rllm_checkpoint::qwen4::{Config, Role};
use rllm_checkpoint::safetensors::tensor_bytes;
use rllm_pool::{TierId, TopologyProfile};
use serde_json::{Value, json};

const LIMITS: Limits = Limits {
    batch: 1,
    max_input_tokens: 8,
    max_new_tokens: 2,
};

struct Dir(PathBuf);

impl Dir {
    fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let name = format!(
            "rllm-checkpoint-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Two layers, two experts, and a PLE table of 36 used rows in four parts of ten.
fn small_config() -> Value {
    json!({
        "model_type": "qwen4_moe",
        "tie_word_embeddings": false,
        "text_config": {
            "vocab_size": 64, "hidden_size": 128, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "max_position_embeddings": 4096, "hc_count": 2, "hc_lowrank": 8, "head_dim": 16,
            "num_attention_heads": 4, "num_key_value_heads": 2, "rope_parameters": {"partial_rotary_factor": 0.25},
            "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 8,
            "indexer_compress_ratio": 4, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4, "linear_value_head_dim": 8,
            "num_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 32, "ple_layer_ids": [2], "ple_embed_dim": 64,
            "ple_conv_kernel_size": 4, "ngram_size": 3, "heads_per_ngram": 2,
            "make_ngram_vocab_size_divisible_by": 8, "split_ngram_parts": 4
        },
        "quantization_config": {
            "quant_method": "fp8", "activation_scheme": "dynamic", "weight_block_size": [128, 128]
        }
    })
}

#[derive(Clone)]
struct Stored {
    name: String,
    dtype: String,
    shape: Vec<u64>,
    content: Vec<u8>,
    shard: usize,
}

struct Fixture {
    config: Value,
    tensors: Vec<Stored>,
}

const PLE: &str = "model.language_model.layers.1.ple.ple_embedding.";

impl Fixture {
    fn new() -> Self {
        Self::with(small_config())
    }

    fn with(config: Value) -> Self {
        let parsed = Config::parse(config.to_string().as_bytes()).unwrap();
        let mut tensors = Vec::new();
        for t in parsed.text_tensors(10) {
            let dtype = serde_json::to_value(t.dtype).unwrap();
            let bytes = tensor_bytes(t.dtype, &t.shape).unwrap() as usize;
            let words = |v: &[i64]| v.iter().flat_map(|w| w.to_le_bytes()).collect();
            let content = match t.name.strip_prefix(PLE) {
                Some("layer_multipliers") => words(&[3, 5, 7]),
                Some("ngram_heads_vocab_sizes") => words(&[5, 7, 11, 13]),
                Some("ngram_heads_offsets") => words(&[0, 5, 12, 23]),
                _ => vec![0; bytes],
            };
            tensors.push(Stored {
                name: t.name,
                dtype: dtype.as_str().unwrap().into(),
                shape: t.shape,
                content,
                shard: 0,
            });
        }
        for name in ["model.visual.patch_embed.proj.bias", "mtp.fc_hidden.weight"] {
            tensors.push(Stored {
                name: name.into(),
                dtype: "BF16".into(),
                shape: vec![4],
                content: vec![0; 8],
                shard: 0,
            });
        }
        for (i, t) in tensors.iter_mut().enumerate() {
            t.shard = i % 3;
        }
        Self { config, tensors }
    }

    fn find(&mut self, name: &str) -> &mut Stored {
        self.tensors.iter_mut().find(|t| t.name == name).unwrap()
    }

    fn write(&self) -> Dir {
        let dir = Dir::new();
        let (mut weight_map, mut total) = (BTreeMap::new(), 0);
        for shard in 0..3 {
            let file = format!("model-{shard}.safetensors");
            let (mut header, mut payload) = (BTreeMap::new(), Vec::new());
            for Stored {
                name,
                dtype,
                shape,
                content,
                ..
            } in self.tensors.iter().filter(|t| t.shard == shard)
            {
                let begin = payload.len();
                payload.extend_from_slice(content);
                header.insert(
                    name,
                    json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, payload.len()]}),
                );
                weight_map.insert(name, file.clone());
            }
            total += payload.len();
            let header = serde_json::to_vec(&header).unwrap();
            let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
            bytes.extend(header);
            bytes.extend(payload);
            fs::write(dir.0.join(file), bytes).unwrap();
        }
        let index = json!({"metadata": {"total_size": total}, "weight_map": weight_map});
        fs::write(
            dir.0.join("model.safetensors.index.json"),
            index.to_string(),
        )
        .unwrap();
        fs::write(dir.0.join("config.json"), self.config.to_string()).unwrap();
        dir
    }

    fn error(&self) -> String {
        read(&self.write().0).unwrap_err()
    }
}

fn read(dir: &Path) -> Result<(Config, Manifest), String> {
    Manifest::read(dir, Identity::default()).map_err(|err| err.to_string())
}

fn edit(path: &Path, change: impl FnOnce(&mut Value)) {
    let mut value: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
    change(&mut value);
    fs::write(path, value.to_string()).unwrap();
}

#[test]
fn every_tensor_gets_a_role_and_its_place_in_the_file() {
    let fixture = Fixture::new();
    let dir = fixture.write();
    let (_, manifest) = read(&dir.0).unwrap();
    assert_eq!(manifest.tensors.len(), fixture.tensors.len());
    assert_eq!(manifest.text().count(), fixture.tensors.len() - 2);
    assert_eq!(manifest.totals[&Role::Vision].bytes, 8);
    assert_eq!(manifest.totals[&Role::Mtp].tensors, 1);

    // The recorded file offset leads to the content, also in a later shard.
    let sizes = manifest
        .tensors
        .iter()
        .find(|t| t.name == format!("{PLE}ngram_heads_vocab_sizes"))
        .unwrap();
    let file = fs::read(dir.0.join(&sizes.file)).unwrap();
    let at = sizes.file_offset as usize;
    assert_eq!(
        file[at..at + 16],
        [5i64.to_le_bytes(), 7i64.to_le_bytes()].concat()
    );

    let down = manifest
        .tensors
        .iter()
        .find(|t| t.name.ends_with("layers.1.mlp.experts.1.down_proj.weight"))
        .unwrap();
    assert_eq!((down.layer, down.expert), (Some(1), Some(1)));
    assert!(
        manifest
            .tensors
            .iter()
            .any(|t| Some(&t.name) == down.scale.as_ref())
    );
    let part = manifest
        .tensors
        .iter()
        .find(|t| t.role == Role::PleTable)
        .unwrap();
    assert!(
        manifest
            .tensors
            .iter()
            .any(|t| Some(&t.name) == part.scale.as_ref())
    );
    assert_eq!(
        (
            manifest.ple_table.used_rows,
            manifest.ple_table.padding_rows()
        ),
        (36, 4)
    );
}

#[test]
fn tied_embeddings_are_counted_once() {
    let mut config = small_config();
    config["tie_word_embeddings"] = json!(true);
    let (_, manifest) = read(&Fixture::with(config.clone()).write().0).unwrap();
    assert!(manifest.config.tie_word_embeddings);
    assert!(!manifest.totals.contains_key(&Role::LmHead));
    assert_eq!(manifest.totals[&Role::Embedding].tensors, 1);

    // A head that is stored although the config ties it has no role.
    let mut fixture = Fixture::new();
    fixture.config = config;
    assert!(fixture.error().contains("lm_head.weight has no known role"));
}

#[test]
fn contradictions_between_config_and_shards_are_reported() {
    let scale = "model.language_model.layers.0.mlp.experts.1.up_proj.weight_scale_inv";
    let mut f = Fixture::new();
    f.tensors.retain(|t| t.name != scale);
    assert!(f.error().contains(&format!("{scale} is missing")));

    let mut f = Fixture::new();
    f.find("lm_head.weight").shape = vec![128, 64];
    assert!(
        f.error()
            .contains("lm_head.weight: Bf16 [128, 64], the config calls for Bf16 [64, 128]")
    );

    let mut f = Fixture::new();
    f.find("mtp.fc_hidden.weight").name = "model.language_model.surprise".into();
    assert!(f.error().contains("surprise has no known role"));

    let mut f = Fixture::new();
    f.find(&format!("{PLE}ngram_heads_offsets")).content[8] = 6;
    assert!(
        f.error()
            .contains("head 1 has 7 rows at 6, expected offset 5")
    );

    let mut f = Fixture::new();
    f.find("lm_head.weight").dtype = "F16".into();
    assert!(f.error().contains("unsupported dtype F16"));
}

#[test]
fn contradictions_between_index_and_shards_are_reported() {
    let dir = Fixture::new().write();
    let index = dir.0.join("model.safetensors.index.json");
    let good = fs::read(&index).unwrap();
    let failing = |change: &dyn Fn(&mut Value), message: &str| {
        edit(&index, change);
        let err = read(&dir.0).unwrap_err();
        assert!(err.contains(message), "{err}");
        fs::write(&index, &good).unwrap();
    };
    failing(
        &|v| v["metadata"]["total_size"] = json!(1),
        "counts 1 bytes",
    );
    failing(
        &|v| v["weight_map"]["ghost"] = json!("model-1.safetensors"),
        "no shard has it",
    );
    failing(
        &|v| v["weight_map"]["ghost"] = json!("model-9.safetensors"),
        "names model-9.safetensors",
    );
    failing(
        &|v| {
            v["weight_map"]
                .as_object_mut()
                .unwrap()
                .remove("lm_head.weight");
        },
        "does not list lm_head.weight",
    );
    failing(
        &|v| {
            let map = v["weight_map"].as_object_mut().unwrap();
            let other = ["model-0.safetensors", "model-1.safetensors"];
            let now = map["lm_head.weight"].as_str().unwrap();
            let wrong = other.iter().find(|f| **f != now).unwrap();
            map.insert("lm_head.weight".into(), json!(wrong));
        },
        "places lm_head.weight in",
    );

    // The same name in two shards, which the index cannot show.
    let mut f = Fixture::new();
    let mut twin = f.find("lm_head.weight").clone();
    twin.shard = (twin.shard + 1) % 3;
    f.tensors.push(twin);
    assert!(f.error().contains("lm_head.weight is in both"));

    let shard = dir.0.join("model-2.safetensors");
    let bytes = fs::read(&shard).unwrap();
    fs::write(&shard, &bytes[..bytes.len() - 1]).unwrap();
    assert!(read(&dir.0).unwrap_err().contains("leave the payload"));
    fs::remove_file(&shard).unwrap();
    assert!(
        read(&dir.0)
            .unwrap_err()
            .contains("names model-2.safetensors")
    );
    fs::write(&shard, &bytes).unwrap();
    fs::write(dir.0.join("stray.safetensors"), &bytes).unwrap();
    assert!(
        read(&dir.0)
            .unwrap_err()
            .contains("stray.safetensors is not named")
    );
}

/// A source lock for `dir`, as `source_lock.py` writes it.
fn write_lock(dir: &Path) -> Dir {
    let mut files = BTreeMap::new();
    for item in fs::read_dir(dir).unwrap() {
        let item = item.unwrap();
        let record = json!({
            "size": item.metadata().unwrap().len(),
            "sha256": sha256(&item.path()).unwrap(),
            "revision": "abc",
        });
        files.insert(item.file_name().into_string().unwrap(), record);
    }
    let out = Dir::new();
    let lock = json!({"repo": "some/repo", "files": files});
    fs::write(out.0.join("lock.json"), lock.to_string()).unwrap();
    out
}

/// Whoever makes a manifest today gets another one than the machine that wrote the answers of the
/// self-check did. They name the files, and those are the ones of the lock that ships.
#[test]
fn the_self_check_that_ships_names_the_files_of_the_lock() {
    let tools = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/target");
    let read = |file: &str| -> Value {
        serde_json::from_slice(&fs::read(tools.join(file)).unwrap()).unwrap()
    };
    let lock = read("ref/qwen4-35b-a3b-fp8.source.json");
    let files: BTreeMap<String, Value> = serde_json::from_value(lock["files"].clone()).unwrap();
    let list = files
        .iter()
        .map(|(name, f)| format!("{}  {name}\n", f["sha256"].as_str().unwrap()));
    let dir = Dir::new();
    let all = dir.0.join("all");
    fs::write(&all, list.collect::<String>()).unwrap();
    let ships = read("runtime/self-check.fp8.json");
    assert_eq!(ships["content_sha256"], sha256(&all).unwrap());
}

#[test]
fn the_source_lock_pins_every_file() {
    let dir = Fixture::new().write();
    let lock_dir = write_lock(&dir.0);
    let lock = lock_dir.0.join("lock.json");
    let read = |hash_shards| {
        let identity = Identity {
            source_lock: Some(&lock),
            hash_shards,
        };
        Manifest::read(&dir.0, identity).map_err(|err| err.to_string())
    };
    let (_, manifest) = read(true).unwrap();
    assert_eq!(manifest.repo.as_deref(), Some("some/repo"));
    assert!(manifest.shards_hashed);
    assert_eq!(manifest.files.len(), 5);
    assert!(manifest.files.iter().all(|f| f.sha256.is_some()));
    // The files name the checkpoint, whatever else the manifest says about them.
    let content = manifest.content_sha256().unwrap();
    let mut other = manifest.clone();
    other.config.text_config.rope_parameters.rope_theta = Some(1.0);
    assert_eq!(other.content_sha256().as_ref(), Some(&content));
    other.files[0].sha256 = Some("0".repeat(64));
    assert_ne!(other.content_sha256(), Some(content));
    assert_eq!(read(false).unwrap().1.content_sha256(), None);

    // One flipped weight bit: only the full hash sees it, and the manifest says which ran.
    let shard = dir.0.join("model-0.safetensors");
    let mut bytes = fs::read(&shard).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&shard, bytes).unwrap();
    assert!(!read(false).unwrap().1.shards_hashed);
    assert!(
        read(true)
            .unwrap_err()
            .contains("model-0.safetensors: the content differs")
    );

    edit(&lock, |v| {
        v["files"]
            .as_object_mut()
            .unwrap()
            .remove("model-1.safetensors");
    });
    assert!(
        read(false)
            .unwrap_err()
            .contains("model-1.safetensors is not in the source lock")
    );
    fs::write(dir.0.join("config.json"), small_config().to_string() + " ").unwrap();
    assert!(read(false).unwrap_err().contains("config.json: "));
    let unlocked = Identity {
        source_lock: None,
        hash_shards: true,
    };
    assert!(Manifest::read(&dir.0, unlocked).is_err());
}

fn place(topology: &TopologyProfile) -> rllm_checkpoint::Result<Placement> {
    let (config, manifest) = read(&Fixture::new().write().0).unwrap();
    plan(&config, &manifest, "hash".into(), LIMITS, topology)
}

/// The small checkpoint with the text model in the first two shards, and in the third an image
/// tensor and, if asked for, a whole MTP layer.
fn with_mtp(whole: bool) -> Fixture {
    let mut f = Fixture::new();
    f.tensors.retain(|t| !t.name.starts_with("mtp."));
    for t in &mut f.tensors {
        t.shard = if t.name.starts_with("model.visual.") {
            2
        } else {
            t.shard % 2
        };
    }
    let config = Config::parse(f.config.to_string().as_bytes()).unwrap();
    for t in config.mtp_tensors().into_iter().filter(|_| whole) {
        let dtype = serde_json::to_value(t.dtype).unwrap();
        f.tensors.push(Stored {
            content: vec![0; tensor_bytes(t.dtype, &t.shape).unwrap() as usize],
            name: t.name,
            dtype: dtype.as_str().unwrap().into(),
            shape: t.shape,
            shard: 2,
        });
    }
    f
}

#[test]
fn an_mtp_layer_is_checked_only_when_it_is_asked_for() {
    let dir = with_mtp(true).write();
    let (config, manifest) = read(&dir.0).unwrap();
    let names: Vec<_> = config.mtp_tensors().into_iter().map(|t| t.name).collect();
    let found: Vec<_> = manifest.mtp().unwrap().iter().map(|t| &t.name).collect();
    assert_eq!(found, names.iter().collect::<Vec<_>>());

    // Every one of these is a good checkpoint for the text model.
    let refused = |change: &dyn Fn(&mut Fixture), message: &str| {
        let mut f = with_mtp(true);
        change(&mut f);
        let (_, manifest) = read(&f.write().0).unwrap();
        let err = manifest.mtp().unwrap_err().to_string();
        assert!(err.contains(message), "{err}");
    };
    refused(
        &|f| f.tensors.retain(|t| !t.name.starts_with("mtp.")),
        "the checkpoint has no MTP layer",
    );
    let scale = "mtp.layers.0.mlp.experts.1.up_proj.weight_scale_inv";
    refused(
        &|f| f.tensors.retain(|t| t.name != scale),
        &format!("{scale} is missing"),
    );
    refused(
        &|f| f.find("mtp.fc_hidden.weight").shape = vec![64, 256],
        "mtp.fc_hidden.weight: Bf16 [64, 256], the config calls for Bf16 [128, 128]",
    );
    refused(
        &|f| {
            let t = f.find("mtp.pre_fc_norm_hidden.weight");
            (t.dtype, t.shape) = ("F32".into(), vec![t.shape[0] / 2]);
        },
        "mtp.pre_fc_norm_hidden.weight: F32 [",
    );
    refused(
        &|f| {
            let mut other = f.find("mtp.fc_hidden.weight").clone();
            other.name = "mtp.layers.1.surprise".into();
            f.tensors.push(other);
        },
        "mtp.layers.1.surprise has no known role in the MTP layer",
    );
}

#[test]
fn an_mtp_layer_changes_no_plan_of_the_text_model() {
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    for planner in [plan, plan_with_workspace, plan_with_paged_kv] {
        let [with, without] = [true, false].map(|whole| {
            let (config, manifest) = read(&with_mtp(whole).write().0).unwrap();
            let plan = planner(&config, &manifest, "hash".into(), LIMITS, &topology).unwrap();
            serde_json::to_value(plan).unwrap()
        });
        assert_eq!(with, without);
    }
}

#[test]
fn a_plan_with_paged_kv_differs_only_in_the_kv_region() {
    let (config, manifest) = read(&Fixture::new().write().0).unwrap();
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    let run = |planner: fn(&_, &_, _, _, &_) -> rllm_checkpoint::Result<Placement>| -> Placement {
        planner(&config, &manifest, "hash".into(), LIMITS, &topology).unwrap()
    };
    let (fixed, paged) = (run(plan_with_workspace), run(plan_with_paged_kv));
    let tails = |p: &Placement| -> Vec<(String, u64)> {
        let kv = p.regions.iter().find(|r| r.name == "cache.kv").unwrap();
        let items = kv.items.iter().map(|i| (i.name.clone(), i.bytes));
        items.filter(|i| i.0.ends_with("indexer_tail")).collect()
    };
    assert!(!tails(&fixed).is_empty());
    assert_eq!(tails(&fixed), tails(&paged));
    for (a, b) in fixed.regions.iter().zip(&paged.regions) {
        assert_eq!(a.name, b.name);
        if a.name == "cache.kv" {
            assert_eq!(b.items.len(), tails(&paged).len());
            assert_eq!(a.items.len(), 4 * b.items.len());
        } else {
            assert_eq!(a.bytes, b.bytes, "{}", a.name);
        }
    }
}

#[test]
fn a_chosen_workspace_changes_only_its_region_and_what_is_free() {
    let (config, manifest) = read(&Fixture::new().write().0).unwrap();
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    let run = |bytes| {
        let sha = "hash".into();
        plan_with_paged_kv_in(&config, &manifest, sha, LIMITS, &topology, bytes).unwrap()
    };
    let usual = plan_with_paged_kv(&config, &manifest, "hash".into(), LIMITS, &topology).unwrap();
    let json = |p: &Placement| serde_json::to_value(p).unwrap();
    assert_eq!(json(&run(None)), json(&usual));
    let bytes =
        |p: &Placement, name: &str| p.regions.iter().find(|r| r.name == name).unwrap().bytes;
    let before = bytes(&usual, "workspace");
    let chosen = run(Some(before / 2));
    for region in &usual.regions {
        let want = match region.name.as_str() {
            "workspace" => before / 2,
            _ => region.bytes,
        };
        assert_eq!(bytes(&chosen, &region.name), want, "{}", region.name);
    }
    let free = |p: &Placement| p.chosen().unwrap().tiers[0].free_bytes;
    // Regions begin on pages of 2 MiB.
    let more = free(&chosen) - free(&usual);
    assert!(more.abs_diff(before / 2) <= 4 << 20, "{more} of {before}");
}

#[test]
fn the_pool_for_a_plan_commits_only_the_planned_pages() {
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    let plan = place(&topology).unwrap();
    let layout = plan.chosen().unwrap();
    let cut = layout.pool_topology(&topology).unwrap();
    assert_eq!(cut.tiers[0].usable_bytes(), layout.tiers[0].used_bytes);
    assert_eq!(cut.tiers[1].usable_bytes(), 0);
    // 64 MiB of staging and one page of rows, not the host's 45 GiB budget.
    assert_eq!(cut.tiers[2].usable_bytes(), 66 << 20);
    assert_eq!(plan.topology.len(), 3);
}

/// A reference topology whose tier has room for exactly `pages` pages of 2 MiB.
fn with_pages(tier: usize, pages: u64) -> TopologyProfile {
    let mut topology = TopologyProfile::reference_blackwell_48_16_64();
    let t = &mut topology.tiers[tier];
    t.headroom_bytes = t.total_bytes - pages * (2 << 20) - 1;
    topology
}

#[test]
fn placement_covers_every_text_byte_once() {
    let (config, manifest) = read(&Fixture::new().write().0).unwrap();
    let topology = TopologyProfile::reference_blackwell_48_16_64();
    let p = plan(&config, &manifest, "hash".into(), LIMITS, &topology).unwrap();

    let heap: u64 = p
        .host
        .heap
        .iter()
        .filter(|i| i.formula.is_none())
        .map(|i| i.bytes)
        .sum();
    let copied: u64 = p.copies.iter().map(|c| c.bytes).sum();
    let text: u64 = manifest.text().map(|t| t.bytes).sum();
    assert_eq!(copied + heap + p.host.mapped_bytes, text);
    assert_eq!(p.host.mapped_bytes, manifest.totals[&Role::PleTable].bytes);

    // Copies follow each other without overlap, aligned, in pages that hold them.
    for region in ["weights.dense", "weights.experts"] {
        let mut end = 0;
        for c in p.copies.iter().filter(|c| c.region == region) {
            assert!(
                c.region_offset >= end && c.region_offset < end + 256 && c.region_offset % 256 == 0
            );
            end = c.region_offset + c.bytes;
        }
        assert!(end > 0);
    }
    for layout in &p.layouts {
        for tier in &layout.tiers {
            let regions = layout.regions.iter().filter(|r| r.tier == tier.tier);
            let (pages, bytes) = regions.fold((0, 0), |(n, b), r| {
                assert_eq!(r.first_page, n);
                // Padding again, from the gaps between items and the end of the last page.
                let items = &p.regions.iter().find(|x| x.name == r.region).unwrap().items;
                let (mut end, mut gaps) = (0, 0);
                for item in items {
                    let gap = item.offset.checked_sub(end).expect("items do not overlap");
                    assert!(gap < p.align && item.offset.is_multiple_of(p.align));
                    gaps += gap;
                    end = item.offset + item.bytes;
                }
                let tail = r.pages * layout.page_bytes - end;
                assert!(tail < layout.page_bytes);
                assert_eq!(r.padding_bytes, gaps + tail);
                (n + r.pages, b + r.requested_bytes + r.padding_bytes)
            });
            assert_eq!((pages, bytes), (tier.used_pages, tier.used_bytes));
            assert_eq!(
                tier.used_bytes + tier.free_bytes,
                tier.pages * layout.page_bytes
            );
        }
    }
    assert_eq!(p.chosen_page_bytes, Some(2 << 20));

    // Caches for ten positions: 2 heads x 10 x 16 BF16 values, and three groups of four.
    let size = |name: &str| {
        p.assumed
            .iter()
            .find(|a| a.item.name == name)
            .unwrap()
            .item
            .bytes
    };
    assert_eq!(size("layers.1.keys"), 2 * 10 * 16 * 2);
    assert_eq!(size("layers.1.indexer_keys"), 3 * 8 * 2);
    assert_eq!(size("layers.1.indexer_tail"), 4 * (8 + 8) * 2);
    assert_eq!(size("layers.0.delta"), 4 * 8 * 8 * 4);
    assert_eq!(size("layers.0.conv"), 64 * 4 * 2);
    assert_eq!(size("layers.1.ple_conv"), 256 * 9 * 2);
}

#[test]
fn a_plan_fits_to_the_page_and_says_what_is_short() {
    let roomy = place(&TopologyProfile::reference_blackwell_48_16_64()).unwrap();
    let need = roomy.chosen().unwrap().tiers[0].used_pages;

    let exact = place(&with_pages(0, need)).unwrap();
    let layout = exact.chosen().expect("an exact fit");
    assert_eq!(
        (layout.page_bytes, layout.tiers[0].free_bytes),
        (2 << 20, 0)
    );

    let short = place(&with_pages(0, need - 1)).unwrap();
    assert!(short.chosen().is_none());
    assert!(short.copies.iter().all(|c| c.page.is_none()));
    assert!(!short.layouts[0].fits);
    assert!(
        short.layouts[0]
            .pool_topology(&with_pages(0, need - 1))
            .is_none()
    );
    assert!(short.alternatives.iter().all(|a| !a.reason.is_empty()));
    assert_eq!(short.layouts[0].tiers[0].short_bytes, 2 << 20);
    assert_eq!(
        short.layouts[0].overflowing_region.as_deref(),
        Some("workspace")
    );

    // The host's staging buffer has a budget too.
    let no_host = place(&with_pages(2, 3)).unwrap();
    assert_eq!(
        no_host.layouts[0].overflowing_region.as_deref(),
        Some("host.staging")
    );
}

#[test]
fn placement_a_does_not_need_the_peer_card() {
    let mut topology = TopologyProfile::reference_blackwell_48_16_64();
    topology.tiers.retain(|t| t.id != TierId(1));
    assert!(place(&topology).unwrap().chosen().is_some());
    topology.tiers.retain(|t| t.id != TierId(0));
    assert!(
        place(&topology)
            .unwrap_err()
            .to_string()
            .contains("not available")
    );
}

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_checkpoint-manifest"))
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn the_command_writes_the_same_products_every_time() {
    let dir = Fixture::new().write();
    let out = Dir::new();
    let checkpoint = dir.0.to_str().unwrap();
    let run = |name: &str, extra: &[&str]| {
        let target = out.0.join(name);
        let mut args = vec![
            "--checkpoint",
            checkpoint,
            "--text-only",
            "--out",
            target.to_str().unwrap(),
        ];
        args.extend(extra);
        (cli(&args), target)
    };
    let (first, a) = run("a", &[]);
    let (second, b) = run("b", &[]);
    assert!(
        first.status.success() && second.status.success(),
        "{first:?}"
    );
    for product in ["manifest.json", "placement.json", "placement.md"] {
        let content = fs::read(a.join(product)).unwrap();
        assert_eq!(content, fs::read(b.join(product)).unwrap(), "{product}");
        let text = String::from_utf8(content).unwrap();
        assert!(
            !text.contains(dir.0.file_name().unwrap().to_str().unwrap()),
            "{product} has a path"
        );
    }
    let placement: Value =
        serde_json::from_slice(&fs::read(a.join("placement.json")).unwrap()).unwrap();
    assert_eq!(
        placement["manifest_sha256"],
        sha256(&a.join("manifest.json")).unwrap()
    );

    // A second run must not replace the products of the first.
    let (again, _) = run("a", &[]);
    assert_eq!(again.status.code(), Some(1));
    assert!(
        String::from_utf8(again.stderr)
            .unwrap()
            .contains("exists already")
    );

    #[cfg(not(feature = "live"))]
    {
        let (refused, target) = run("c", &["--topology", "live"]);
        assert_eq!(refused.status.code(), Some(2));
        assert!(
            String::from_utf8(refused.stderr)
                .unwrap()
                .contains("--features live")
        );
        assert!(!target.exists());
    }
    for (extra, message) in [
        (&["--batch", "x"][..], "Invalid integer"),
        (&["--what"], "Unknown flag"),
    ] {
        let (refused, target) = run("c", extra);
        assert_eq!(refused.status.code(), Some(2));
        assert!(String::from_utf8(refused.stderr).unwrap().contains(message));
        assert!(!target.exists());
    }
    assert_eq!(
        cli(&["--checkpoint", checkpoint, "--out", "x"])
            .status
            .code(),
        Some(2)
    );
}
