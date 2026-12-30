//! The KV formats on the card. The host version in `kv_format.rs` is the answer key of what is
//! stored, and the kernels for BF16, which the references were checked with, are the answer key
//! of everything else: a format must give what BF16 gives on the values that a read returns.
use super::{
    format_replay::{New, OneLayer, Squeezed, Stored, new_tokens},
    testing, *,
};
use crate::{
    exec::AuxBranch,
    kv_format::{BLOCK, FORMATS, FP4, FP4B, FP8, tests::cases},
    step::{
        MAX_ROWS, StepInput,
        testing::{noise, upload},
    },
};
use cudarc::driver::DevicePtr;

const LARGE: u32 = 0x4640_4640;
/// The formats that do not keep the bits of BF16.
const SQUEEZE: [&KvFormat; 3] = [&FP8, &FP4, &FP4B];
const PICKS: usize = 2048 + 3;

fn device() -> Result<(Arc<CudaContext>, Arc<CudaStream>)> {
    let ctx = CudaContext::new(0)?;
    // SAFETY: one stream, or two that wait for each other by explicit events.
    unsafe { ctx.disable_event_tracking() };
    let s = ctx.new_stream()?;
    Ok((ctx, s))
}

/// The first difference, so that a failure says where it is.
fn equal<T: PartialEq + std::fmt::LowerHex>(what: &str, got: &[T], want: &[T]) {
    assert_eq!(got.len(), want.len(), "{what}");
    if let Some(at) = got.iter().zip(want).position(|(a, b)| a != b) {
        let wrong = got.iter().zip(want).filter(|(a, b)| a != b).count();
        panic!(
            "{what}: {wrong} differ, the first at {at}: {:#x}, not {:#x}",
            got[at], want[at]
        );
    }
}

/// Keys, values and what lies beside their blocks as a format keeps them, `beside` bytes after
/// the keys, for kernels launched by hand.
struct Arrays {
    keys: CudaSlice<u8>,
    values: CudaSlice<u8>,
}
impl Arrays {
    /// Bytes from the keys to what lies beside, for `tokens` tokens.
    fn beside(format: &KvFormat, tokens: usize) -> usize {
        2 * tokens * format.block_bytes
    }
    /// Filled with a byte, as memory that nobody has written.
    fn new(s: &Arc<CudaStream>, format: &KvFormat, tokens: usize, fill: u8) -> Result<Self> {
        let beside = 4 * tokens * format.beside_bytes;
        Ok(Self {
            keys: s.clone_htod(&vec![fill; Self::beside(format, tokens) + beside])?,
            values: s.clone_htod(&vec![fill; 2 * tokens * format.block_bytes])?,
        })
    }
    /// With these BF16 keys and values in it.
    fn holding(s: &Arc<CudaStream>, format: &KvFormat, k: &[u16], v: &[u16]) -> Result<Self> {
        let (mut keys, of_keys) = format.encode_all(k);
        let (values, of_values) = format.encode_all(v);
        if format.beside_bytes > 0 {
            let turns = of_keys.chunks(format.beside_bytes);
            for (k, v) in turns.zip(of_values.chunks(format.beside_bytes)) {
                keys.extend([k, v].concat());
            }
        }
        Ok(Self {
            keys: s.clone_htod(&keys)?,
            values: s.clone_htod(&values)?,
        })
    }
    /// The bytes of the keys and of the values, and those beside each.
    fn stored(&self, s: &Arc<CudaStream>, format: &KvFormat) -> Result<[Stored; 2]> {
        let (keys, values) = (s.clone_dtoh(&self.keys)?, s.clone_dtoh(&self.values)?);
        let (keys, both) = keys.split_at(values.len());
        let beside = |part: usize| -> Vec<u8> {
            let turns = both.chunks(format.beside_bytes.max(1));
            turns.skip(part).step_by(2).flatten().copied().collect()
        };
        Ok([(keys.to_vec(), beside(0)), (values, beside(1))])
    }
}

const CODEC: &str = r#"
extern "C" __global__ void put_blocks(const B* x, B* data, int part) {
    size_t at = blockIdx.x;
    Kv to = part ? kv_values(data, data) : kv_keys(data);
    kv_put8(to, at, threadIdx.x, *(const uint4*)&x[at * 256 + threadIdx.x * 8]);
}
extern "C" __global__ void get_blocks(const B* data, B* eights, B* ones, int part) {
    size_t at = blockIdx.x;
    int lane = threadIdx.x;
    Kv from = part ? kv_values(data, data) : kv_keys(data);
    *(uint4*)&eights[at * 256 + lane * 8] = kv_get8(from, at, lane);
    for (int i = lane; i < 256; i += 32) ones[at * 256 + i] = kv_get(from, at, i);
}
"#;

/// The two functions of FP8 on the card against the host version, which is held to the Python
/// one by the tests there. Every BF16 pattern under tops of every size, then every code under
/// every scale.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_fp8_functions_match_the_answer_key() -> Result<()> {
    const MAX: usize = 1 << 16;
    let (ctx, s) = device()?;
    let beside = MAX * FP8.block_bytes;
    let module = compile_attention(&ctx, &FP8, beside as u64, CODEC)?;
    let put = module.load_function("put_blocks")?;
    let get = module.load_function("get_blocks")?;

    // One array that stands for keys or values, and the scales of both after it.
    let mut words = cases();
    // Values of all sizes side by side, most of them far below the top.
    let mut x = 1u64;
    words.extend((0..4096 * BLOCK).map(|_| {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (((x >> 40) as u16) % 0x7F80) | (((x >> 60) as u16 & 1) << 15)
    }));
    let blocks = words.len() / BLOCK;
    assert!(blocks <= MAX);
    let input = s.clone_htod(&words)?;
    let (codes, scales) = FP8.encode_all(&words);
    for part in [0i32, 1] {
        // NaN beside blocks that are not written, which no read of another block may take.
        let mut data = s.clone_htod(&vec![0xffffu16; (beside + 4 * MAX) / 2])?;
        launch!(s, &put, blocks, 1, 32, &input, &mut data, &part);
        let got: Vec<u8> = s
            .clone_dtoh(&data)?
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        equal("codes", &got[..codes.len()], &codes);
        assert!(got[codes.len()..beside].iter().all(|&b| b == 0xff));
        for (i, (both, want)) in got[beside..].chunks(4).zip(scales.chunks(2)).enumerate() {
            let (own, other) = (2 * part as usize, 2 - 2 * part as usize);
            assert_eq!(both[own..own + 2], *want, "scale of block {i}, part {part}");
            assert_eq!(both[other..other + 2], [0xff; 2], "block {i}, part {part}");
        }
    }

    let codes: Vec<u8> = (0..MAX * BLOCK).map(|i| i as u8).collect();
    let scales: Vec<u8> = (0..=0xffffu16).flat_map(u16::to_le_bytes).collect();
    let want = FP8.decode_all(&codes, &scales);
    for part in [0usize, 1] {
        let mut bytes = codes.clone();
        for scale in scales.chunks(2) {
            let other = [0xff; 2];
            bytes.extend(
                if part == 0 {
                    [scale, &other]
                } else {
                    [&other, scale]
                }
                .concat(),
            );
        }
        let data = s.clone_htod(&bytes)?;
        let mut eights = s.alloc_zeros::<u16>(MAX * BLOCK)?;
        let mut ones = s.alloc_zeros::<u16>(MAX * BLOCK)?;
        let of = part as i32;
        launch!(s, &get, MAX, 1, 32, &data, &mut eights, &mut ones, &of);
        for (name, got) in [("eights", &eights), ("ones", &ones)] {
            let got = s.clone_dtoh(got)?;
            let pairs = got.iter().zip(&want).enumerate();
            let wrong: Vec<_> = pairs
                // Scales are finite or the one NaN, and the code 0x7F only stands under that.
                .filter(|(i, _)| match scale_at(&scales, i / BLOCK) {
                    0x7fc0 => true,
                    scale => scale & 0x7f80 != 0x7f80 && i % 128 != 127,
                })
                .filter(|(_, (a, b))| a != b)
                .map(|(i, (a, b))| (i % BLOCK, i / BLOCK, *a, *b))
                .collect();
            assert!(
                wrong.is_empty(),
                "{name}: {} differ: {:x?}",
                wrong.len(),
                &wrong[..4.min(wrong.len())]
            );
        }
    }
    ctx.check_err()?;
    Ok(())
}
fn scale_at(scales: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([scales[2 * i], scales[2 * i + 1]])
}

/// The same for the two formats in 4 bits: every case, then every two codes under every scale, at
/// every place of a block.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_fp4_functions_match_the_answer_key() -> Result<()> {
    const MAX: usize = 1 << 16;
    const SIDE: usize = 16;
    let (ctx, s) = device()?;
    let mut words = cases();
    // Values of all sizes side by side, then of sizes that a scale can tell apart.
    let mut x = 1u64;
    for (from, sizes) in [(0u16, 0x7F80u16), (0x3B00, 0x0900)] {
        words.extend((0..8192 * BLOCK).map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (from + ((x >> 40) as u16) % sizes) | (((x >> 60) as u16 & 1) << 15)
        }));
    }
    let blocks = words.len() / BLOCK;
    assert!(blocks <= MAX);
    let input = s.clone_htod(&words)?;
    // Every byte of data under every scale, NaN among them, in every group of a block and at every
    // place of a group. Bytes above 0x7F are never written as a scale.
    let mut bytes = Vec::new();
    let mut scales = Vec::new();
    for turn in 0..256usize {
        for block in 0..128 {
            for group in 0..16 {
                scales.push(((block + group) % 128) as u8);
                bytes.extend((0..8).map(|at| (turn * 8 + (at + turn / 32) % 8) as u8));
            }
        }
    }
    for format in [&FP4, &FP4B] {
        let beside = MAX * format.block_bytes;
        let module = compile_attention(&ctx, format, beside as u64, CODEC)?;
        let put = module.load_function("put_blocks")?;
        let get = module.load_function("get_blocks")?;
        // The data of all blocks, then the scales of keys and of values in turns. What nobody wrote
        // is NaN as a scale.
        let laid = |data: &[u8], scales: &[u8], part: usize| {
            let mut all = vec![0xffu8; beside + 2 * SIDE * MAX];
            all[..data.len()].copy_from_slice(data);
            let own = all[beside..].chunks_mut(SIDE).skip(part).step_by(2);
            own.zip(scales.chunks(SIDE))
                .for_each(|(to, from)| to.copy_from_slice(from));
            all
        };
        let (data, by) = format.encode_all(&words);
        for part in [0usize, 1] {
            let of = part as i32;
            let mut on = s.clone_htod(&vec![0xffu8; beside + 2 * SIDE * MAX])?;
            launch!(s, &put, blocks, 1, 32, &input, &mut on, &of);
            let what = format!("{format}, part {part}");
            equal(&what, &s.clone_dtoh(&on)?, &laid(&data, &by, part));

            for (what, data, scales) in [("cases", &data, &by), ("all bytes", &bytes, &scales)] {
                let want = format.decode_all(data, scales);
                let n = want.len() / BLOCK;
                let on = s.clone_htod(&laid(data, scales, part))?;
                let mut eights = s.alloc_zeros::<u16>(n * BLOCK)?;
                let mut ones = s.alloc_zeros::<u16>(n * BLOCK)?;
                launch!(s, &get, n, 1, 32, &on, &mut eights, &mut ones, &of);
                let what = format!("{format}, part {part}, {what} read");
                equal(&format!("{what} in eights"), &s.clone_dtoh(&eights)?, &want);
                equal(&format!("{what} one by one"), &s.clone_dtoh(&ones)?, &want);
            }
        }
        println!(
            "{format}: {blocks} blocks written, and read with {} more",
            scales.len() / SIDE
        );
    }
    ctx.check_err()?;
    Ok(())
}

/// Both kernels that write the KV of a prompt, for every format: what they store is the format of
/// what they store in BF16, and they store it nowhere else. The values are copied, so these are
/// all BF16 patterns. The kernel of a decode step shares its body with one of the two.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_writers_store_the_format_of_what_bf16_stores() -> Result<()> {
    const N: usize = 2048;
    const PAST: usize = 5;
    const ALL: usize = PAST + N + 2;
    let (ctx, s) = device()?;
    let mut values = cases();
    // So that no block is left out.
    values.resize(values.len().next_multiple_of(N * 512), 0);
    let x = |len: usize, seed: u64| noise(&s, len, seed);
    let (qg, index) = (x(N * 8192, 1)?, x(N * 640, 2)?);
    let (qn, kn, iqn) = (x(256, 3)?, x(256, 4)?, x(128, 5)?);
    let (cos, sin) = rotary(PAST, N, 1e7);
    let (cos, sin) = (s.clone_htod(&cos)?, s.clone_htod(&sin)?);
    let mut modules = Vec::new();
    for format in FORMATS {
        let far = Arrays::beside(format, ALL) as u64;
        modules.push((format, attention_module(&ctx, format, far)?));
    }
    let mut done = 0;
    for (round, v) in values.as_chunks::<{ N * 512 }>().0.iter().enumerate() {
        done += v.len();
        let v = s.clone_htod(v)?;
        // Keys of all sizes, a few broken ones, and a head of zeros. They are normalized first.
        let mut k = s.clone_dtoh(&x(N * 512, 10 + round as u64)?)?;
        for (i, head) in k.chunks_mut(BLOCK).enumerate() {
            match i % 64 {
                3 => head[i / 64] = [0x7f80, 0x7fc0, 0xff80][i / 64 % 3],
                5 => head.fill(0x8000 * (i as u16 / 64 % 2)),
                7 => head[BLOCK / 2..].fill(0),
                _ => {
                    let up = [0, 0x0800, 0x1000][i % 3];
                    head.iter_mut()
                        .for_each(|x| *x = x.saturating_sub(up) | *x & 0x8000);
                }
            }
        }
        let k = s.clone_htod(&k)?;
        let mut want: BTreeMap<&str, _> = BTreeMap::new();
        for (format, module) in &modules {
            for (kernel, rows, threads) in
                [("qsa_prep_prefill", 3, 256), ("qsa_prep_fused", 22, 64)]
            {
                let mut to = Arrays::new(&s, format, ALL, 0xa5)?;
                let mut rq = s.alloc_zeros::<u16>(N * 4096)?;
                let mut riq = s.alloc_zeros::<u16>(N * 512)?;
                let (past, n, eps) = (PAST as i32, N as i32, 1e-6f32);
                let function = module.load_function(kernel)?;
                launch!(
                    s,
                    &function,
                    N,
                    rows,
                    threads,
                    &qg,
                    &k,
                    &v,
                    &index,
                    &qn,
                    &kn,
                    &iqn,
                    &cos,
                    &sin,
                    &mut rq,
                    &mut to.keys,
                    &mut to.values,
                    &mut riq,
                    &past,
                    &n,
                    &eps
                );
                let queries = (s.clone_dtoh(&rq)?, s.clone_dtoh(&riq)?);
                let stored = to.stored(&s, format)?;
                let new = |x: &[u8], unit: usize| x[PAST * unit..(PAST + N) * unit].to_vec();
                if format.beside_bytes == 0 {
                    let read = [0, 1].map(|i| format.decode_all(&new(&stored[i].0, 1024), &[]));
                    want.insert(kernel, (read, queries));
                    continue;
                }
                let (plain, same) = &want[kernel];
                assert!(queries == *same, "{kernel} {round}: other queries");
                for (i, (data, beside)) in stored.iter().enumerate() {
                    let units = [2 * format.block_bytes, 2 * format.beside_bytes];
                    let (want, want_beside) = format.encode_all(&plain[i]);
                    let what = format!("{kernel} {round} {}", ["keys", "values"][i]);
                    equal(&what, &new(data, units[0]), &want);
                    equal(
                        &format!("{what}, scales"),
                        &new(beside, units[1]),
                        &want_beside,
                    );
                    for (x, unit) in [(data, units[0]), (beside, units[1])] {
                        let around = x[..PAST * unit].iter().chain(&x[(PAST + N) * unit..]);
                        assert!(
                            around.copied().all(|b| b == 0xa5),
                            "{what}: wrote elsewhere"
                        );
                    }
                }
            }
        }
    }
    assert!(done > 7_000_000);
    ctx.check_err()?;
    Ok(())
}

/// Every kernel that reads keys and values gives, for every format, what the one for BF16 gives on
/// the values that a read of the format returns.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_readers_give_what_bf16_gives_on_the_values_read() -> Result<()> {
    const TOKENS: usize = 5000;
    let (ctx, s) = device()?;
    let mma = GpuDeviceInfo::probe(&ctx, 0)?.compute_capability.0 >= 8;
    // Heads of different sizes, so that a wrong scale is far off.
    let sized = |seed: u64| -> Result<Vec<u16>> {
        let mut x = s.clone_dtoh(&noise(&s, TOKENS * 512, seed)?)?;
        for (i, head) in x.chunks_mut(BLOCK).enumerate() {
            // By up to 2^3, upwards and downwards.
            let by = [0x100i32, -0x80, 0, 0x180, -0x100][i % 5];
            head.iter_mut()
                .filter(|x| **x & 0x7f80 > 0x800)
                .for_each(|x| *x = (i32::from(*x) + by) as u16);
        }
        // Token 0 is in no selection. Nothing may take its scales.
        x[..512].fill(0x7fc0);
        Ok(x)
    };
    let (k, v) = (sized(1)?, sized(2)?);
    let plain = attention_module(&ctx, &BF16, 0)?;
    for format in SQUEEZE {
        let read = |x: &[u16]| {
            let (data, beside) = format.encode_all(x);
            format.decode_all(&data, &beside)
        };
        let far = Arrays::beside(format, TOKENS) as u64;
        let sides = [
            (
                attention_module(&ctx, format, far)?,
                Arrays::holding(&s, format, &k, &v)?,
            ),
            (
                plain.clone(),
                Arrays::holding(&s, &BF16, &read(&k), &read(&v))?,
            ),
        ];
        readers_agree(&s, format, &sides, TOKENS, mma)?;
    }
    ctx.check_err()?;
    Ok(())
}

/// Two sides of modules with their keys and values for `tokens` tokens give the same bits.
fn readers_agree(
    s: &Arc<CudaStream>,
    format: &KvFormat,
    sides: &[(Arc<CudaModule>, Arrays); 2],
    tokens: usize,
    mma: bool,
) -> Result<()> {
    let budget = 2048i32;
    // Below a tile, at its ends, at the ends of the budget.
    for (past, n) in [
        (0usize, 1usize),
        (2, 9),
        (37, 70),
        (247, 9),
        (250, 9),
        (285, 70),
        (310, 12),
        (2030, 40),
        (2047, 1),
        (3000, 33),
        (4995, 4),
        (4998, 1),
    ] {
        let mut x = past as u64 + 7;
        let mut picks = vec![-1i32; n * PICKS];
        for (t, row) in picks.chunks_mut(PICKS).enumerate() {
            let valid = past + t + 1;
            let full = (valid / 4 * 4).min(budget as usize);
            for pick in &mut row[..full] {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                *pick = 1 + ((x >> 33) as usize % (tokens - 1)) as i32;
            }
            for (i, pick) in row[budget as usize..][..valid % 4].iter_mut().enumerate() {
                *pick = 1 + (valid / 4 * 4 + i) as i32 % (tokens as i32 - 1);
            }
        }
        let picks = s.clone_htod(&picks)?;
        let (q, gate) = (noise(s, n * 4096, 3)?, noise(s, n * 8192, 4)?);
        let past_i = past as i32;
        let mut kernels = vec![("sparse_attention_gqa", 2, 256)];
        if mma {
            kernels.push(("sparse_attention_gqa_mma", 2, 128));
        }
        if past + n <= 256 {
            kernels.push(("sparse_attention", 16, 256));
        }
        for (kernel, rows, threads) in kernels {
            let mut out = Vec::new();
            for (module, kv) in sides {
                let function = module.load_function(kernel)?;
                let mut y = s.alloc_zeros::<u16>(n * 4096)?;
                launch!(
                    s, &function, n, rows, threads, &q, &kv.keys, &kv.values, &gate, &picks,
                    &mut y, &past_i, &budget
                );
                out.push(s.clone_dtoh(&y)?);
            }
            assert!(
                out[1].iter().all(|y| y & 0x7f80 != 0x7f80),
                "{kernel} at {past}: not finite"
            );
            assert!(
                out[1].iter().any(|y| y & 0x7fff != 0),
                "{kernel} at {past}: all zero"
            );
            equal(
                &format!("{format}, {kernel} at {past} + {n}"),
                &out[0],
                &out[1],
            );
        }
        if n == 1 {
            let mut out = Vec::new();
            for (module, kv) in sides {
                let function = module.load_function("sparse_attention_gqa_split")?;
                let mut m = s.alloc_zeros::<f32>(256)?;
                let mut l = s.alloc_zeros::<f32>(256)?;
                let mut acc = s.alloc_zeros::<f32>(65536)?;
                launch!(
                    s, &function, 16, 2, 256, &q, &kv.keys, &kv.values, &picks, &mut m, &mut l,
                    &mut acc, &past_i, &budget
                );
                let bits = |x: &CudaSlice<f32>| -> Result<Vec<u32>> {
                    Ok(s.clone_dtoh(x)?.into_iter().map(f32::to_bits).collect())
                };
                out.push([bits(&m)?, bits(&l)?, bits(&acc)?].concat());
            }
            equal(
                &format!("{format}, sparse_attention_gqa_split at {past}"),
                &out[0],
                &out[1],
            );
        }
    }
    Ok(())
}

const CAPACITY: usize = 5004;

fn one_layer(s: &Arc<CudaStream>, format: &'static KvFormat, sessions: usize) -> Result<OneLayer> {
    OneLayer::new(s, &testing::config()?, format, sessions, CAPACITY)
}

/// BF16 kernels whose new tokens go through a format.
fn squeezed(s: &Arc<CudaStream>, format: &'static KvFormat) -> Result<Squeezed> {
    Squeezed::new(s, &testing::config()?, format, 1, CAPACITY)
}
/// The next `n` tokens of these caches.
fn new_of(s: &Arc<CudaStream>, caches: &[(&QsaCache, usize)]) -> Vec<New> {
    let new = caches.iter().map(|&(c, n)| new_tokens(s, c, c.past, n));
    new.collect()
}

/// The stored bytes of `n` tokens after `past`.
fn stored(s: &Arc<CudaStream>, c: &QsaCache, past: usize, n: usize) -> Result<Vec<Stored>> {
    let parts = [kv::KEYS, kv::VALUES].into_iter().map(|array| {
        let (data, beside) = c.stored(s, array, past + n)?;
        let (data_unit, beside_unit) = (2 * c.format.block_bytes, 2 * c.format.beside_bytes);
        Ok((
            data[past * data_unit..].to_vec(),
            beside[past * beside_unit..].to_vec(),
        ))
    });
    parts.collect()
}

/// Sessions side by side over pages full of NaN, then of large numbers, against BF16 kernels
/// whose new tokens are squeezed before the attention reads them. So the token just read must
/// come back from the cache as well, squeezed.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_fp8_sessions_match_squeezed_bf16() -> Result<()> {
    sessions_match(&FP8)
}
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_fp4_sessions_match_squeezed_bf16() -> Result<()> {
    sessions_match(&FP4)?;
    sessions_match(&FP4B)
}
fn sessions_match(format: &'static KvFormat) -> Result<()> {
    let (ctx, s) = &device()?;
    let mut own = one_layer(s, format, 2)?;
    let mut bf16 = squeezed(s, format)?;
    let w = testing::qsa(s, 0)?;
    // Ends and starts inside a group of four, then single tokens.
    let chunks = [
        3usize, 9, 100, 1, 143, 1, 1, 1800, 2, 2047, 1, 1, 1, 1, 1, 2,
    ];
    for (round, pattern) in [0x7fc0_7fc0, LARGE].into_iter().enumerate() {
        own.kv.poison(Some(pattern));
        let mut paged = [own.open()?, own.open()?];
        let mut alone = [
            bf16.layer.ops.qsa_cache(CAPACITY)?,
            bf16.layer.ops.qsa_cache(CAPACITY)?,
        ];
        for (step, &n) in chunks.iter().enumerate() {
            for i in 0..2 {
                let x = noise(s, n * H, (100 + 100 * round + 10 * step + i) as u64)?;
                let (pages, cache) = &mut paged[i];
                let past = cache.past();
                pages.grow(past + n)?;
                let (got, got_picks) = own.ops.qsa(&x, &w, cache)?;
                bf16.expect(new_of(s, &[(&alone[i], n)]));
                let (want, want_picks) = bf16.layer.ops.qsa(&x, &w, &mut alone[i])?;
                let what = format!("{format} round {round} step {step} session {i}");
                assert!(bf16.new.borrow().is_empty(), "{what}: not squeezed");
                let want = s.clone_dtoh(&*want)?;
                assert!(
                    want.iter().all(|v| v & 0x7f80 != 0x7f80),
                    "{what}: not finite"
                );
                assert!(
                    stored(s, cache, past, n)? == bf16.stored.take(),
                    "{what}: stored"
                );
                equal(&what, &s.clone_dtoh(&*got)?, &want);
                assert!(s.clone_dtoh(&*got_picks)? == s.clone_dtoh(&*want_picks)?);
            }
        }
        for ((_, paged), alone) in paged.iter().zip(&alone) {
            let n = alone.past;
            for array in [kv::KEYS, kv::VALUES] {
                equal("read", &paged.read(s, array, n)?, &alone.read(s, array, n)?);
            }
        }
    }
    ctx.check_err()?;
    Ok(())
}

/// Writes one session of a step.
fn rows_of(s: &Arc<CudaStream>, d: &mut StepInput, g: usize, q: &QsaCache, n: usize, at: usize) {
    d.group(g, at, n);
    d.state(0, g, &q.pointers(s));
    for i in 0..n {
        let (cos, sin) = rotary(q.past + i, 1, 1e7);
        d.past[at + i] = (q.past + i) as i32;
        d.cos[at + i].copy_from_slice(&cos);
        d.sin[at + i].copy_from_slice(&sin);
    }
}
fn step_of(s: &Arc<CudaStream>, caches: &[(&QsaCache, usize)]) -> Result<CudaSlice<u8>> {
    upload(s, |d| {
        let mut at = 0;
        for (g, &(cache, n)) in caches.iter().enumerate() {
            rows_of(s, d, g, cache, n, at);
            at += n;
        }
    })
}

/// Decode steps of many sessions at once, some with consecutive positions, in the same way.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_fp8_rows_match_squeezed_bf16() -> Result<()> {
    rows_match(&FP8)
}
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_fp4_rows_match_squeezed_bf16() -> Result<()> {
    rows_match(&FP4)?;
    rows_match(&FP4B)
}
fn rows_match(format: &'static KvFormat) -> Result<()> {
    let (ctx, s) = &device()?;
    let mut own = one_layer(s, format, 6)?;
    let mut bf16 = squeezed(s, format)?;
    let mut aux = AuxBranch::new(ctx)?;
    let w = testing::qsa(s, 0)?;
    // Tokens read, then rows in the step. They need every attention kernel.
    let few = [(3usize, 1usize), (40, 4), (255, 1)];
    let budget = [(254, 3), (700, 1), (2045, 3), (1023, 4)];
    let all = [(3, 1), (254, 4), (2046, 4), (4096, 4), (900, 1), (4999, 2)];
    for (case, sessions) in [&few[..], &budget, &all].into_iter().enumerate() {
        own.kv.poison(Some(LARGE));
        let mut caches = Vec::new();
        for (g, &(past, n)) in sessions.iter().enumerate() {
            let x = noise(s, past * H, 60 + g as u64)?;
            let (pages, mut a) = own.open()?;
            pages.grow(past + n)?;
            own.ops.qsa(&x, &w, &mut a)?;
            let mut b = bf16.layer.ops.qsa_cache(CAPACITY)?;
            bf16.expect(new_of(s, &[(&b, past)]));
            bf16.layer.ops.qsa(&x, &w, &mut b)?;
            caches.push((a, b, n));
        }
        let rows: usize = sessions.iter().map(|s| s.1).sum();
        assert!(rows <= MAX_ROWS);
        let x = noise(s, rows * H, 50 + case as u64)?;
        let past = sessions.iter().flat_map(|&(past, n)| past..past + n);
        let regime = own.ops.regime(past);
        let of_own: Vec<_> = caches.iter().map(|(a, _, n)| (a, *n)).collect();
        let of_bf16: Vec<_> = caches.iter().map(|(_, b, n)| (b, *n)).collect();
        let input = step_of(s, &of_own)?;
        let got = own
            .ops
            .qsa_rows(&x, &w, &Step::new(&input, rows, regime), 0, &mut aux)?;
        let got = s.clone_dtoh(&*got)?;
        let input = step_of(s, &of_bf16)?;
        bf16.expect(new_of(s, &of_bf16));
        let want =
            bf16.layer
                .ops
                .qsa_rows(&x, &w, &Step::new(&input, rows, regime), 0, &mut aux)?;
        let want = s.clone_dtoh(&*want)?;
        assert!(want.iter().all(|v| v & 0x7f80 != 0x7f80), "not finite");
        let mut now = Vec::new();
        for (a, _, n) in &caches {
            now.extend(stored(s, a, a.past, *n)?);
        }
        assert!(now == bf16.stored.take(), "{format}: stored in case {case}");
        for row in 0..rows {
            let at = row * H..(row + 1) * H;
            equal(
                &format!("{format} case {case} row {row}"),
                &got[at.clone()],
                &want[at],
            );
        }
    }
    ctx.check_err()?;
    Ok(())
}

/// The longest session there is, in the pages and the 4 bits that it is served in: read chunk by chunk
/// from the first token, then stepped to the last one beside a short session, with every bit of what
/// comes out, of what is picked and of what is stored against BF16 whose keys and values go
/// through the format. The pool is laid out for four such sessions, as a server lays it out.
#[test]
#[ignore = "requires CUDA with 9 GB free and NVRTC. Takes minutes"]
fn gpu_a_million_tokens_in_fp4b_match_squeezed_bf16() -> Result<()> {
    const CHUNK: usize = 2048;
    const STEP: usize = 5;
    let format = &FP4B;
    let (ctx, s) = &device()?;
    let t = testing::config()?;
    let mut own = OneLayer::new(s, &t, format, 4, MAX_POS)?;
    let mut bf16 = Squeezed::new(s, &t, format, 2, MAX_POS)?;
    let mut aux = AuxBranch::new(ctx)?;
    let w = testing::qsa(s, 0)?;
    own.kv.poison(Some(LARGE));
    // The long session last of all slots, so that it lies as far as any can.
    let short = [own.open()?, bf16.layer.open()?];
    let between = [own.open()?, own.open()?];
    let mut long = [own.open()?, bf16.layer.open()?];
    drop(between);
    let mut short = short;

    // The last chunk ends inside a group, and leaves so many steps.
    let steps = 13;
    let mut read = |twins: &mut [(Rc<SessionPages>, QsaCache); 2], upto: usize| -> Result<()> {
        while twins[0].1.past < upto {
            let past = twins[0].1.past;
            let n = CHUNK.min(upto - past);
            let x = noise(s, n * H, 1000 + past as u64)?;
            let [(own_pages, a), (bf16_pages, b)] = twins;
            own_pages.grow(past + n)?;
            bf16_pages.grow(past + n)?;
            let (got, got_picks) = own.ops.qsa(&x, &w, a)?;
            bf16.expect(new_of(s, &[(b, n)]));
            let (want, want_picks) = bf16.layer.ops.qsa(&x, &w, b)?;
            let what = format!("{format}, {n} tokens after {past}");
            assert!(bf16.new.borrow().is_empty(), "{what}: not squeezed");
            assert!(
                stored(s, a, past, n)? == bf16.stored.take(),
                "{what}: stored"
            );
            equal(&what, &s.clone_dtoh(&*got)?, &s.clone_dtoh(&*want)?);
            let picks = s.clone_dtoh(&*got_picks)?;
            assert!(picks == s.clone_dtoh(&*want_picks)?, "{what}: picks");
        }
        Ok(())
    };
    read(&mut short, 3000)?;
    read(&mut long, MAX_POS - steps * STEP)?;

    for step in 0..steps {
        let past = [&long[0].1, &short[0].1].map(|c| c.past);
        let counts = [STEP, 1 + step % 3];
        let rows = counts.iter().sum::<usize>();
        for (twins, (past, n)) in [&long, &short]
            .into_iter()
            .zip(past.into_iter().zip(counts))
        {
            twins[0].0.grow(past + n)?;
            twins[1].0.grow(past + n)?;
        }
        let x = noise(s, rows * H, 50 + step as u64)?;
        let regime = (own.ops).regime((0..2).flat_map(|g| past[g]..past[g] + counts[g]));
        assert_eq!(regime.stride, MAX_POS / 4);
        let of = |side: usize| [(&long[side].1, counts[0]), (&short[side].1, counts[1])];
        let input = step_of(s, &of(0))?;
        let at = Step::new(&input, rows, regime);
        let got = own.ops.qsa_rows(&x, &w, &at, 0, &mut aux)?;
        let got = s.clone_dtoh(&*got)?;
        let input = step_of(s, &of(1))?;
        bf16.expect(new_of(s, &of(1)));
        let at = Step::new(&input, rows, regime);
        let want = bf16.layer.ops.qsa_rows(&x, &w, &at, 0, &mut aux)?;
        let want = s.clone_dtoh(&*want)?;
        assert!(want.iter().all(|v| v & 0x7f80 != 0x7f80), "not finite");
        let mut now = Vec::new();
        for (cache, n) in of(0) {
            now.extend(stored(s, cache, cache.past, n)?);
        }
        assert!(now == bf16.stored.take(), "step {step}: stored");
        equal(&format!("step {step} at {past:?}"), &got, &want);
        for (twins, n) in [&mut long, &mut short].into_iter().zip(counts) {
            twins[0].1.past += n;
            twins[1].1.past += n;
        }
    }
    assert_eq!(long[0].1.past, MAX_POS);
    // All of it once more: no array ran into another, and no page came twice.
    for [(_, a), (_, b)] in [&long, &short] {
        let n = a.past;
        for array in [kv::KEYS, kv::VALUES] {
            equal("read", &a.read(s, array, n)?, &b.read(s, array, n)?);
        }
        let groups = |c: &QsaCache| s.clone_dtoh(&c.compressed.slice(..n / 4 * 128));
        assert!(groups(a)? == groups(b)?, "compressed keys of {n} tokens");
    }
    ctx.check_err()?;
    Ok(())
}

/// The same chunks and steps from the same caches, again and again, in every format: each kernel
/// that has shared memory and touches keys or values. A race shows in a few runs of a hundred.
#[test]
#[ignore = "requires CUDA and NVRTC. Takes minutes"]
fn gpu_kv_kernels_repeat_bit_exact() -> Result<()> {
    const ROUNDS: usize = 3000;
    let (ctx, s) = device()?;
    let mut aux = AuxBranch::new(&ctx)?;
    let w = testing::qsa(&s, 0)?;
    // A chunk for every kernel of a prompt: tokens before it and in it. They share a cache, so they
    // go upwards: none writes where an earlier one of the next round reads.
    let chunks = [
        (90usize, 3usize),
        (120, 131),
        (1300, 811),
        (2500, 5),
        (3000, 1),
    ];
    let steps = [(2000usize, 3usize), (252, 4), (40, 4), (2047, 2), (4400, 3)];
    for format in FORMATS {
        let mut paged = one_layer(&s, format, 1 + steps.len())?;
        let mut opened = Vec::new();
        for (g, &(past, n)) in [(CAPACITY - 1, 1)].iter().chain(&steps).enumerate() {
            let (pages, mut cache) = paged.open()?;
            pages.grow(past + n)?;
            paged
                .ops
                .qsa(&noise(&s, past * H, 60 + g as u64)?, &w, &mut cache)?;
            opened.push((pages, cache));
        }
        let tails: Vec<_> = (opened.iter())
            .map(|(_, c)| Ok(s.clone_dtoh(&*c.tail)?))
            .collect::<Result<_>>()?;
        let inputs: Vec<_> = (chunks.iter().zip(0u64..))
            .map(|(&(_, n), i)| noise(&s, n * H, 80 + i))
            .collect::<Result<_>>()?;
        let rows: usize = steps.iter().map(|s| s.1).sum();
        let x = noise(&s, rows * H, 90)?;
        let regime = paged
            .ops
            .regime(steps.iter().flat_map(|&(past, n)| past..past + n));
        let mut first = None;
        for round in 0..ROUNDS {
            let mut now = Vec::new();
            for (&(past, n), x) in chunks.iter().zip(&inputs) {
                let cache = &mut opened[0].1;
                cache.past = past;
                s.memcpy_htod(&tails[0], cache.tail.write())?;
                let (y, _) = paged.ops.qsa(x, &w, cache)?;
                let y = s.clone_dtoh(&*y)?;
                now.push((
                    format!("chunk of {n} at {past}"),
                    y,
                    stored(&s, cache, past, n)?,
                ));
            }
            let sessions: Vec<_> = (opened[1..].iter().zip(&steps))
                .map(|((_, cache), &(_, n))| (cache, n))
                .collect();
            for ((cache, _), tail) in sessions.iter().zip(&tails[1..]) {
                let at = cache.tail.device_ptr(&s).0;
                // SAFETY: the tail is as long as it was when it was read.
                let view = unsafe { s.upgrade_device_ptr::<u16>(at, tail.len()) };
                s.memcpy_htod(tail, &mut *std::mem::ManuallyDrop::new(view))?;
            }
            let input = step_of(&s, &sessions)?;
            let step = Step::new(&input, rows, regime);
            let y = paged.ops.qsa_rows(&x, &w, &step, 0, &mut aux)?;
            let y = s.clone_dtoh(&*y)?;
            let mut kept = Vec::new();
            for &(cache, n) in &sessions {
                kept.extend(stored(&s, cache, cache.past, n)?);
            }
            now.push(("step".into(), y, kept));
            let want = first.get_or_insert_with(|| now.clone());
            for (now, want) in now.iter().zip(&*want) {
                assert!(
                    now.2 == want.2,
                    "{format} {}: stored other bytes in round {round}",
                    now.0
                );
                assert!(
                    now.1 == want.1,
                    "{format} {}: differs in round {round}",
                    now.0
                );
            }
        }
    }
    ctx.check_err()?;
    Ok(())
}

/// The check of the replay on the main card, with the BF16 output for a reference.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_replay_of_a_format_finds_what_is_wrong() -> Result<()> {
    let (_, s) = device()?;
    let t = testing::config()?;
    let w = testing::qsa(&s, 0)?;
    let mut ops = AttentionOps::new(s.clone(), &t)?;
    let mut replay = FormatReplay::new(&s, &t, &FP8, CAPACITY)?;
    let run = |ops: &mut AttentionOps, cache: &mut QsaCache, x: &[u16]| -> Result<_> {
        let (y, picks) = ops.qsa(&s.clone_htod(x)?, &w, cache)?;
        Ok((s.clone_dtoh(&*y)?, s.clone_dtoh(&*picks)?))
    };
    for prompt in 0..2u64 {
        let mut cache = ops.qsa_cache(CAPACITY)?;
        replay.start()?;
        for (step, n) in [2500usize, 1].into_iter().enumerate() {
            let x = s.clone_dtoh(&noise(&s, n * H, 7 * prompt + step as u64)?)?;
            let (y, picks) = run(&mut ops, &mut cache, &x)?;
            let plain = (&cache, &picks[..]);
            replay.check("as it is", [&x[..]].into_iter(), &w, plain, &y)?;
        }
    }
    println!("{:?} {:?}", replay.worst, replay.over);
    assert!(replay.worst.rel_l2 > 0.001, "nothing was squeezed");

    // Another input than the one that BF16 had, in the last token alone.
    let mut cache = ops.qsa_cache(CAPACITY)?;
    let x = s.clone_dtoh(&noise(&s, 9 * H, 3)?)?;
    let (y, picks) = run(&mut ops, &mut cache, &x)?;
    let mut changed = x.clone();
    changed[8 * H..].copy_from_slice(&x[..H]);
    replay.start()?;
    let plain = (&cache, &picks[..]);
    let error = replay.check("changed", [&changed[..]].into_iter(), &w, plain, &y);
    let error = error.unwrap_err().to_string();
    assert!(error.contains("fp8, keys: wrong bits"), "{error}");
    let (short, short_picks) = (cache, picks);
    // Another reference: measured to the end, and refused there. A short prompt is not judged.
    let over = replay.over.len();
    let far: Vec<u16> = y.iter().map(|y| y ^ 0x8000).collect();
    replay.start()?;
    let plain = (&short, &short_picks[..]);
    replay.check("short", [&x[..]].into_iter(), &w, plain, &far)?;
    assert_eq!(replay.over.len(), over);
    let mut cache = ops.qsa_cache(CAPACITY)?;
    let x = s.clone_dtoh(&noise(&s, 2100 * H, 3)?)?;
    let (y, picks) = run(&mut ops, &mut cache, &x)?;
    let far: Vec<u16> = y.iter().map(|y| y ^ 0x8000).collect();
    replay.start()?;
    replay.check("far", [&x[..]].into_iter(), &w, (&cache, &picks), &far)?;
    assert_eq!(replay.over.len(), over + 1);
    let mut summary = crate::summary::Summary::default();
    assert!(replay.finish(&mut summary).is_err());

    // A format without an approved limit runs to its end, whatever the reference. Its bits are held.
    let mut replay = FormatReplay::new(&s, &t, &FP4, CAPACITY)?;
    replay.start()?;
    replay.check("far", [&x[..]].into_iter(), &w, (&cache, &picks), &far)?;
    assert_eq!((replay.cases, replay.over.len()), (1, 0));
    replay.start()?;
    let error = replay.check(
        "changed",
        [&changed[..]].into_iter(),
        &w,
        (&short, &short_picks),
        &far,
    );
    let error = error.unwrap_err().to_string();
    assert!(error.contains("fp4, keys: wrong bits"), "{error}");
    replay.finish(&mut summary)
}

/// One bit of what is stored, changed in place.
fn flip(s: &Arc<CudaStream>, array: &mut Scratch<u16>, word: usize) -> Result<()> {
    let mut at = array.write().slice_mut(word..word + 1);
    let was = s.clone_dtoh(&at)?[0];
    Ok(s.memcpy_htod(&[was ^ 1], &mut at)?)
}

/// The digest of a session covers every array of its KV up to the last token, also what lies beside
/// the blocks, and nothing after it.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_digests_cover_every_bit_of_every_format() -> Result<()> {
    use sha2::{Digest, Sha256};
    const N: usize = 7;
    let (_, s) = device()?;
    let w = testing::qsa(&s, 0)?;
    for format in FORMATS {
        let mut paged = one_layer(&s, format, 1)?;
        let (pages, mut cache) = paged.open()?;
        pages.grow(N + 1)?;
        paged.ops.qsa(&noise(&s, N * H, 1)?, &w, &mut cache)?;
        let digest = |cache: &QsaCache| -> Result<_> {
            let mut hash = Sha256::new();
            cache.digest(&s, &mut hash)?;
            Ok(hash.finalize())
        };
        let want = digest(&cache)?;
        let (words, beside) = token_words(format);
        for (name, words) in [("keys", words), ("values", words), ("beside", beside)] {
            if words == 0 {
                continue;
            }
            // The last word of the last token, and the one after it.
            for (word, seen) in [(N * words - 1, true), (N * words, false)] {
                for back in [false, true] {
                    let array = match name {
                        "keys" => &mut cache.keys,
                        "values" => &mut cache.values,
                        _ => cache.beside.as_mut().expect("an array beside the blocks"),
                    };
                    flip(&s, array, word)?;
                    let changed = digest(&cache)? != want;
                    assert_eq!(changed, seen && !back, "{format}, {name}, word {word}");
                }
            }
        }
    }
    Ok(())
}

/// The other half of that check, which has no limit and no shortest prompt: the bits of the
/// output. One wrong bit in a scale ends it, in a prompt and in a step of rows.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_replay_of_a_format_demands_every_bit() -> Result<()> {
    let (ctx, s) = device()?;
    for format in [&FP8, &FP4] {
        demands_every_bit(&s, format)?;
        ctx.check_err()?;
    }
    Ok(())
}
fn demands_every_bit(s: &Arc<CudaStream>, format: &'static KvFormat) -> Result<()> {
    let t = testing::config()?;
    let w = testing::qsa(s, 0)?;
    let mut aux = AuxBranch::new(s.context())?;
    let mut plain = AttentionOps::new(s.clone(), &t)?;
    let mut twins = Twins::new(s, &t, format, 2, CAPACITY)?;
    for (round, broken) in [false, true].into_iter().enumerate() {
        // A prompt that a format is not judged by.
        let mut session = twins.open()?;
        let mut cache = plain.qsa_cache(CAPACITY)?;
        for (step, n) in [1usize, 8, 1, 1].into_iter().enumerate() {
            if broken && step == 3 {
                flip(s, session.format.1.beside.as_mut().unwrap(), 0)?;
            }
            let x = noise(s, n * H, (10 * round + step) as u64)?;
            plain.qsa(&x, &w, &mut cache)?;
            let read = twins.read("short", &x, &w, &mut session);
            if broken && step == 3 {
                let error = read.unwrap_err().to_string();
                assert!(error.contains("output: wrong bits"), "{error}");
                break;
            }
            read?;
            twins.check_stored("short", &session, &cache, cache.past)?;
        }
        drop(session);

        // A step with rows of two sessions, one of them after more tokens than the budget.
        let (mut sessions, mut caches) = (Vec::new(), Vec::new());
        let parts = [(5usize, 4usize), (2300, 2)];
        for (i, (past, n)) in parts.into_iter().enumerate() {
            let x = noise(s, past * H, 30 + i as u64)?;
            let mut session = twins.open()?;
            twins.read("before", &x, &w, &mut session)?;
            session.grow(past + n)?;
            let mut cache = plain.qsa_cache(CAPACITY)?;
            plain.qsa(&x, &w, &mut cache)?;
            sessions.push(session);
            caches.push(cache);
        }
        if broken {
            flip(s, sessions[0].format.1.beside.as_mut().unwrap(), 0)?;
        }
        let rows: usize = parts.iter().map(|p| p.1).sum();
        let x = noise(s, rows * H, 40)?;
        let regime = plain.regime(parts.iter().flat_map(|&(past, n)| past..past + n));
        let of = |caches: [&QsaCache; 2]| {
            let both: Vec<_> = caches.into_iter().zip(parts.map(|p| p.1)).collect();
            step_of(s, &both)
        };
        let inputs = [
            of([&sessions[0].format.1, &sessions[1].format.1])?,
            of([&sessions[0].squeezed.1, &sessions[1].squeezed.1])?,
        ];
        let steps = inputs.each_ref().map(|i| Step::new(i, rows, regime));
        let new = (sessions.iter().zip(parts)).map(|(one, (past, n))| one.new_tokens(s, past, n));
        let both = [&steps[0], &steps[1]];
        let out = twins.rows("rows", &x, &w, both, new.collect(), (0, &mut aux));
        if broken {
            let error = out.unwrap_err().to_string();
            let want = format!("rows: {format} against squeezed BF16");
            assert!(error.contains(&want), "{error}");
            continue;
        }
        out?;
        let input = of([&caches[0], &caches[1]])?;
        plain.qsa_rows(&x, &w, &Step::new(&input, rows, regime), 0, &mut aux)?;
        for ((session, cache), (past, n)) in sessions.iter().zip(&caches).zip(parts) {
            twins.check_stored("rows", session, cache, past + n)?;
        }
    }
    Ok(())
}

/// No format makes a kernel that touches keys or values spill more registers than BF16 does.
#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_formats_spill_nothing() -> Result<()> {
    use cudarc::driver::sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES;
    let (ctx, _) = device()?;
    let mma = GpuDeviceInfo::probe(&ctx, 0)?.compute_capability.0 >= 8;
    let mut bytes: BTreeMap<&str, Vec<i32>> = BTreeMap::new();
    for format in FORMATS {
        let module = attention_module(&ctx, format, 2 << 20)?;
        for kernel in [
            "qsa_prep_prefill",
            "qsa_prep_fused",
            "sparse_attention",
            "sparse_attention_gqa",
            "sparse_attention_gqa_split",
        ]
        .into_iter()
        .chain(mma.then_some("sparse_attention_gqa_mma"))
        {
            let local = (module.load_function(kernel)?)
                .get_attribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES)?;
            bytes.entry(kernel).or_default().push(local);
        }
    }
    println!("LOCAL BYTES {bytes:?}");
    for (kernel, bytes) in bytes {
        assert!(bytes.iter().all(|&b| b <= bytes[0]), "{kernel}: {bytes:?}");
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and NVRTC"]
fn gpu_caches_that_the_kernels_would_misread_are_refused() -> Result<()> {
    let (_, s) = device()?;
    let t = testing::config()?;
    let fp8 = one_layer(&s, &FP8, 1)?;
    let bf16 = one_layer(&s, &BF16, 1)?;
    assert!(fp8.ops.qsa_cache(8).is_err(), "FP8 outside of pages");
    let far = fp8.kv.beside()?;
    let pages = fp8.kv.open(8)?;
    assert!(fp8.ops.qsa_cache_paged(8, 0, &pages).is_ok());
    assert!(
        bf16.ops.qsa_cache_paged(8, 0, &pages).is_err(),
        "FP8 pages for BF16"
    );
    let other = AttentionOps::with_kv(s.clone(), &t, &FP8, far + (2 << 20))?;
    assert!(
        other.qsa_cache_paged(8, 0, &pages).is_err(),
        "scales elsewhere"
    );
    let fp4 = one_layer(&s, &FP4, 1)?;
    assert!(
        fp4.ops.qsa_cache_paged(8, 0, &pages).is_err(),
        "FP8 pages for FP4"
    );
    let fp4b = one_layer(&s, &FP4B, 1)?;
    assert!(
        (fp4b.ops).qsa_cache_paged(8, 0, &fp4.kv.open(8)?).is_err(),
        "the pages of one way to choose the scale for the other"
    );
    let pages = bf16.kv.open(8)?;
    assert!(
        fp8.ops.qsa_cache_paged(8, 0, &pages).is_err(),
        "BF16 pages for FP8"
    );
    Ok(())
}

/// Every warp takes the next of `n` blocks, 256 threads in a block of the grid.
const SPEED: &str = r#"
extern "C" __global__ void time_put(const B* x, B* data, int n) {
    int warp = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    for (int at = warp; at < n; at += gridDim.x * 8) {
        kv_put8(kv_keys(data), at, lane, *(const uint4*)&x[(size_t)at * 256 + lane * 8]);
    }
}
extern "C" __global__ void time_get(const B* data, B* out, int n) {
    int warp = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    unsigned int all = 0;
    for (int at = warp; at < n; at += gridDim.x * 8) {
        uint4 x = kv_get8(kv_keys(data), at, lane);
        all += (x.x ^ x.y) + (x.z ^ x.w);
    }
    // So that no read can be left out.
    if (all == 0x12345678u) out[lane] = (B)all;
}
"#;

/// How long the kernels that touch keys and values take, in every format: the two functions of the
/// format on 65,536 blocks, then a whole attention layer. Run it alone, with
/// `--release --nocapture`.
#[test]
#[ignore = "a measurement: requires CUDA and NVRTC"]
fn gpu_time_kv_kernels() -> Result<()> {
    use cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT;
    const BLOCKS: usize = 1 << 16;
    let (ctx, s) = device()?;
    let w = testing::qsa(&s, 0)?;
    let x = noise(&s, BLOCKS * BLOCK, 5)?;
    for format in FORMATS {
        let far = BLOCKS * format.block_bytes;
        let module = compile_attention(&ctx, format, far as u64, SPEED)?;
        let mut data = s.alloc_zeros::<u16>((far + 2 * BLOCKS * format.beside_bytes) / 2)?;
        let mut out = s.alloc_zeros::<u16>(32)?;
        let n = BLOCKS as i32;
        let mut us = [Vec::new(), Vec::new()];
        // Many, because the card first has to leave the low clocks of an idle one.
        for _ in 0..4000 {
            for (kernel, us) in ["time_put", "time_get"].iter().zip(&mut us) {
                let function = module.load_function(kernel)?;
                let from = ctx.new_event(Some(CU_EVENT_DEFAULT))?;
                let to = ctx.new_event(Some(CU_EVENT_DEFAULT))?;
                from.record(&s)?;
                match *kernel {
                    "time_put" => launch!(s, &function, 512, 1, 256, &x, &mut data, &n),
                    _ => launch!(s, &function, 512, 1, 256, &data, &mut out, &n),
                }
                to.record(&s)?;
                s.synchronize()?;
                us.push(from.elapsed_ms(&to)? * 1e3);
            }
        }
        let [put, get] = us.map(|mut us| {
            us.sort_by(f32::total_cmp);
            us[us.len() / 2]
        });
        println!("KV {format} {BLOCKS} blocks: written in {put:.1} us, read in {get:.1} us");

        let mut paged = one_layer(&s, format, 1)?;
        let (pages, mut cache) = paged.open()?;
        pages.grow(CAPACITY)?;
        paged.ops.qsa(&noise(&s, 2900 * H, 1)?, &w, &mut cache)?;
        for (past, n) in [(2900usize, 2048usize), (0, 256), (2900, 1), (200, 1)] {
            let x = noise(&s, n * H, 2)?;
            let mut us = Vec::new();
            for _ in 0..60 {
                let (from, to) = (
                    ctx.new_event(Some(CU_EVENT_DEFAULT))?,
                    ctx.new_event(Some(CU_EVENT_DEFAULT))?,
                );
                cache.past = past;
                from.record(&s)?;
                paged.ops.qsa(&x, &w, &mut cache)?;
                to.record(&s)?;
                s.synchronize()?;
                us.push(from.elapsed_ms(&to)? * 1e3);
            }
            us.sort_by(f32::total_cmp);
            println!(
                "QSA {format} past={past} n={n} median_us={:.1} p10={:.1}",
                us[30], us[6]
            );
        }
    }
    Ok(())
}
