//! How keys and values lie in the cache. Who runs the model chooses a format when it starts.
//!
//! A block is the 256 values that one head has of the keys, or of the values, of one token. A
//! format says how many bytes a block takes and what lies beside it. A new format needs
//! - an entry in [`FORMATS`], with the host version of its two functions, and
//! - its part of `kv_format.cu`: the same two functions for the card.
//!
//! The kernels are compiled for the one format in use and never ask which it is. The compressed
//! keys that choose the groups stay BF16 in every format.
use crate::{Result, RuntimeError};
use rllm_checkpoint::fp8::{bf16_to_f32, f32_to_bf16_rne, fp8_e4m3_to_f32};
use std::fmt;

/// Values in a block.
pub const BLOCK: usize = 256;

/// One way to keep keys and values.
#[derive(Debug)]
pub struct KvFormat {
    /// For the options of the programs, their output, and the keys of kept prefixes. A change of
    /// the bytes needs another name.
    pub name: &'static str,
    /// What its part of `kv_format.cu` waits for.
    pub(crate) define: &'static str,
    /// Bytes of a block among the keys or the values. Whole multiples of 16.
    pub block_bytes: usize,
    /// Bytes that belong to a block and lie in an array of their own, or 0.
    pub beside_bytes: usize,
    /// The bytes of a block and those beside it, from BF16 values. The answer key of the card.
    pub encode: fn(&[u16; BLOCK], &mut [u8], &mut [u8]),
    /// The BF16 values that a read gives.
    pub decode: fn(&[u8], &[u8], &mut [u16; BLOCK]),
    /// How far the output of an attention layer may be from the reference in `rel_l2` and `peak`.
    /// BF16 has none and is held to `tolerance.json`. Any other format without one is held to its
    /// bits alone: the replays print how far its output is, and judge nothing by it.
    pub out_limit: Option<[f64; 2]>,
}

pub static BF16: KvFormat = KvFormat {
    name: "bf16",
    define: "KV_BF16",
    block_bytes: 512,
    beside_bytes: 0,
    encode: |x, data, _| {
        for (to, x) in data.as_chunks_mut().0.iter_mut().zip(x) {
            *to = x.to_le_bytes();
        }
    },
    decode: |data, _, x| {
        for (to, &from) in x.iter_mut().zip(data.as_chunks().0) {
            *to = u16::from_le_bytes(from);
        }
    },
    out_limit: None,
};

/// E4M3 values and a BF16 scale per block. `tools/target/ref/fp8_codec.py` defines every bit, as
/// `fp8-256`.
pub static FP8: KvFormat = KvFormat {
    name: "fp8",
    define: "KV_FP8",
    block_bytes: 256,
    beside_bytes: 2,
    encode: fp8::encode,
    decode: fp8::decode,
    // Above the most that was measured (`peak` 0.0645), to catch a wrong kernel. The answers of the
    // model judge the quality.
    out_limit: Some([0.045, 0.075]),
};

/// E2M1 values, two in a byte, and an E4M3 scale for every 16 of them: the largest magnitude over 6.
/// `tools/target/ref/fp4_codec.py` defines every bit, as `fp4-16`.
pub static FP4: KvFormat = KvFormat {
    name: "fp4",
    define: "KV_FP4",
    block_bytes: 128,
    beside_bytes: 16,
    encode: fp4::encode::<0>,
    decode: fp4::decode,
    // No limit: this format is judged by the answers of the model, not by this number.
    out_limit: None,
};

/// As [`FP4`], but the scale is the best of the one there and the three E4M3 values below it, by the
/// sum of the squared errors: `fp4b-16` of `fp4_codec.py`. Another name because the bytes differ. A
/// read is the same.
pub static FP4B: KvFormat = KvFormat {
    name: "fp4b",
    define: "KV_FP4B",
    encode: fp4::encode::<3>,
    ..FP4
};

/// The default of the programs that check and measure comes first: the reference is held bit by
/// bit in BF16 only, and a model that streams its layers keeps no other format.
pub static FORMATS: [&KvFormat; 4] = [&BF16, &FP8, &FP4, &FP4B];

/// What `rllm-server` keeps keys and values in when nobody says. Half the memory of BF16, so that
/// four sessions hold 743,953 tokens and not 386,066. Vietnamese answers in FP8 were no worse than
/// in BF16 or in vLLM. `--kv-format bf16` gives the other one.
pub static SERVICE: &KvFormat = &FP8;

impl Default for &'static KvFormat {
    fn default() -> Self {
        FORMATS[0]
    }
}
impl PartialEq for KvFormat {
    fn eq(&self, other: &Self) -> bool {
        self.name == other.name
    }
}
impl fmt::Display for KvFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name)
    }
}

impl KvFormat {
    pub fn named(name: &str) -> Option<&'static Self> {
        FORMATS.into_iter().find(|f| f.name == name)
    }
    /// The format that `RLLM_KV_FORMAT` names, for the programs that check and measure. Prints
    /// it, so that every log says what it is about.
    pub fn from_env() -> Result<&'static Self> {
        let name = std::env::var("RLLM_KV_FORMAT").unwrap_or_default();
        let format = match name.as_str() {
            "" => <&Self>::default(),
            name => Self::named(name)
                .ok_or_else(|| RuntimeError::Invalid(format!("no KV format {name:?}")))?,
        };
        println!("KV FORMAT {format}");
        Ok(format)
    }
    /// The bytes of whole blocks and of what lies beside them.
    pub fn encode_all(&self, x: &[u16]) -> (Vec<u8>, Vec<u8>) {
        let blocks = x.as_chunks::<BLOCK>().0;
        let mut data = vec![0; blocks.len() * self.block_bytes];
        let mut beside = vec![0; blocks.len() * self.beside_bytes];
        for (i, x) in blocks.iter().enumerate() {
            let data = &mut data[i * self.block_bytes..][..self.block_bytes];
            let beside = &mut beside[i * self.beside_bytes..][..self.beside_bytes];
            (self.encode)(x, data, beside);
        }
        (data, beside)
    }
    /// The BF16 values that reading whole blocks gives.
    pub fn decode_all(&self, data: &[u8], beside: &[u8]) -> Vec<u16> {
        let mut x = vec![0; data.len() / self.block_bytes * BLOCK];
        for (i, x) in x.as_chunks_mut().0.iter_mut().enumerate() {
            let data = &data[i * self.block_bytes..][..self.block_bytes];
            let beside = &beside[i * self.beside_bytes..][..self.beside_bytes];
            (self.decode)(data, beside, x);
        }
        x
    }
}

mod fp8 {
    use super::*;

    const INF: u16 = 0x7F80;
    const NAN: u16 = 0x7FC0;
    /// Magnitudes up to 448, the largest one of E4M3.
    const LARGEST: u8 = 0x7E;

    /// The E4M3 magnitude nearest to `x`, which is not negative. Between two, the even one. By
    /// comparing with the neighbours and not by its bits, unlike the card.
    pub(super) fn nearest(x: f32) -> u8 {
        let x = f64::from(x);
        let value = |code: u8| f64::from(fp8_e4m3_to_f32(code));
        // The first magnitude that is not below `x`.
        let (mut low, mut high) = (0, LARGEST);
        while low < high {
            let middle = (low + high) / 2;
            if value(middle) < x {
                low = middle + 1;
            } else {
                high = middle;
            }
        }
        if high == 0 || value(high) <= x {
            return high;
        }
        let between = f64::midpoint(value(high - 1), value(high));
        if x < between || (x == between && high % 2 == 1) {
            high - 1
        } else {
            high
        }
    }

    pub(super) fn encode(x: &[u16; BLOCK], codes: &mut [u8], scale: &mut [u8]) {
        // Magnitudes compare like integers.
        let top = x.iter().map(|x| x & 0x7FFF).max().unwrap_or(0);
        let by = match top {
            0 => 0x3F80,
            INF.. => NAN,
            // At least the smallest normal number.
            _ => f32_to_bf16_rne(bf16_to_f32(top) / 448.0).max(0x0080),
        };
        scale.copy_from_slice(&by.to_le_bytes());
        for (code, &x) in codes.iter_mut().zip(x) {
            *code = if top >= INF {
                0x7F
            } else {
                nearest(bf16_to_f32(x & 0x7FFF) / bf16_to_f32(by)) | (x >> 8) as u8 & 0x80
            };
        }
    }

    pub(super) fn decode(codes: &[u8], scale: &[u8], x: &mut [u16; BLOCK]) {
        let scale = bf16_to_f32(u16::from_le_bytes([scale[0], scale[1]]));
        for (x, &code) in x.iter_mut().zip(codes) {
            let value = fp8_e4m3_to_f32(code) * scale;
            *x = if value.is_nan() {
                NAN
            } else {
                f32_to_bf16_rne(value)
            };
        }
    }
}

mod fp4 {
    use super::*;

    /// Values that share a scale.
    const GROUP: usize = 16;
    const INF: u16 = 0x7F80;
    const NAN: u16 = 0x7FC0;
    /// The scale of a group with NaN or infinity. The values have no code for it.
    const BAD: u8 = 0x7F;
    /// The magnitudes of E2M1 by code.
    const E2M1: [f32; 8] = [0., 0.5, 1., 1.5, 2., 3., 4., 6.];

    /// The code of the magnitude nearest to `x / scale`. Between two, the even one. By comparing `x`
    /// with the middles times the scale, which are exact, and not by a division, unlike the card.
    fn code(x: f32, scale: f32) -> u8 {
        let past = |&code: &u8| {
            let middle = (E2M1[usize::from(code)] + E2M1[usize::from(code) + 1]) / 2.0 * scale;
            x > middle || (x == middle && code % 2 == 1)
        };
        (0..7).take_while(past).count() as u8
    }

    /// The sum of the squared errors under a scale. Every operation and their order are part of the
    /// format, because a tie between two scales may hang on the last bit.
    fn error(x: &[f32; GROUP], scale: f32) -> f32 {
        let square = |&x: &f32| {
            let d = x - E2M1[usize::from(code(x, scale))] * scale;
            d * d
        };
        let [first, second] = [0, 8].map(|from| {
            let eight = x[from..from + 8].iter().map(square);
            eight.reduce(|sum, square| sum + square).unwrap_or(0.0)
        });
        first + second
    }

    /// The scale of a group with this largest magnitude, neither 0 nor NaN: the best of the one that
    /// lets `top` read as 6 and the `BELOW` codes under it.
    fn best<const BELOW: u8>(x: &[f32; GROUP], top: f32) -> u8 {
        let first = fp8::nearest(top / 6.0).max(1);
        let (mut best, mut least) = (first, error(x, fp8_e4m3_to_f32(first)));
        for step in 1..=BELOW.min(first - 1) {
            let now = error(x, fp8_e4m3_to_f32(first - step));
            if now < least {
                (best, least) = (first - step, now);
            }
        }
        best
    }

    pub(super) fn encode<const BELOW: u8>(x: &[u16; BLOCK], data: &mut [u8], scales: &mut [u8]) {
        let groups = x.as_chunks::<GROUP>().0.iter();
        for ((x, data), by) in groups.zip(data.chunks_mut(GROUP / 2)).zip(scales) {
            let sizes = x.map(|x| bf16_to_f32(x & 0x7FFF));
            // Magnitudes compare like integers.
            let top = x.iter().map(|x| x & 0x7FFF).max().unwrap_or(0);
            *by = match top {
                0 => 0,
                INF.. => BAD,
                _ => best::<BELOW>(&sizes, bf16_to_f32(top)),
            };
            let scale = fp8_e4m3_to_f32(*by);
            let code = |i: usize| match *by {
                BAD => 0,
                0 => (x[i] >> 12) as u8 & 8,
                _ => code(sizes[i], scale) | (x[i] >> 12) as u8 & 8,
            };
            for (i, byte) in data.iter_mut().enumerate() {
                *byte = code(2 * i) | code(2 * i + 1) << 4;
            }
        }
    }

    pub(super) fn decode(data: &[u8], scales: &[u8], x: &mut [u16; BLOCK]) {
        for (i, x) in x.iter_mut().enumerate() {
            let code = data[i / 2] >> (i % 2 * 4) & 15;
            let by = scales[i / GROUP];
            let value = E2M1[usize::from(code & 7)] * fp8_e4m3_to_f32(by);
            *x = match by {
                BAD => NAN,
                // Exact: 2 by 4 significant bits.
                _ => (value.to_bits() >> 16) as u16 | u16::from(code & 8) << 12,
            };
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    /// What decides about a whole block, then what decides about 16 neighbours.
    pub fn cases() -> Vec<u16> {
        [whole_blocks(), groups()].concat()
    }

    /// Blocks with every BF16 pattern under tops of every size, and blocks of their own for what
    /// a whole block decides: only zeros, NaN, infinities, subnormal numbers alone.
    fn whole_blocks() -> Vec<u16> {
        let mut out = Vec::new();
        // Every pattern as it is. 255 a block, the last block short of them is filled with zeros.
        let under = |out: &mut Vec<u16>, top: u16| {
            for part in (0..=0xFFFFu16).collect::<Vec<_>>().chunks(255) {
                let start = out.len();
                // Larger ones are brought down to the top, with their sign.
                out.extend(part.iter().map(|x| (x & 0x7FFF).min(top) | x & 0x8000));
                out.resize(start + 255, 0);
                out.push(top);
            }
        };
        // Every eighth exponent up to the largest, with mantissas whose scale is rounded up,
        // rounded down, and exact.
        for exponent in (0..255u16).step_by(8).chain([1, 2, 7, 9, 254]) {
            for mantissa in [0x2A, 0x60] {
                under(&mut out, exponent << 7 | mantissa);
            }
        }
        // The same with nothing brought down: blocks of neighbours, most of them broken.
        out.extend(0..=0xFFFFu16);
        // Every magnitude alone in a block of zeros of either sign: all scales there are.
        for top in (0..0x8000u16).step_by(3).chain(0x7F70..0x7F84) {
            let start = out.len();
            out.resize(start + BLOCK, 0x8000 * (top & 1));
            out[start + usize::from(top) % BLOCK] = top;
            out[start + usize::from(top.rotate_left(5)) % BLOCK] = top | 0x8000;
        }
        // One bad number among good ones, at every place.
        for at in 0..BLOCK {
            let start = out.len();
            out.extend((0..BLOCK as u16).map(|i| 0x3F80 + i));
            out[start + at] = [0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81][at % 5];
        }
        out
    }

    /// Groups where the order of the sum decides the best scale of `fp4b`: `ORDER` of
    /// `tools/target/ref/fp4_test.py`, which says what each of them tells apart.
    const ORDER: [[u16; 16]; 4] = [
        [
            0xBF29, 0x3F3D, 0xBF7B, 0x3E04, 0x3F82, 0x3F2F, 0xBD97, 0x3F12, 0x400A, 0x3E91, 0x3E30,
            0x3EAA, 0x3F18, 0xBB57, 0x3F51, 0xBFC6,
        ],
        [
            0xBF8E, 0xBFAF, 0xB9BC, 0x3FB0, 0xBFDD, 0x3F96, 0x3FD6, 0xBEA8, 0x3F7F, 0xBF8C, 0xBF19,
            0xBEBA, 0x3FC0, 0xBF8B, 0xBE99, 0xBE8E,
        ],
        [
            0x3F8F, 0x3E56, 0x3E06, 0xBFCC, 0x3FF0, 0x3FBA, 0x3BA3, 0x3F75, 0xBF77, 0x3ECA, 0x3FEA,
            0xBFEC, 0xBF05, 0xBFA1, 0x3FD8, 0x3F5B,
        ],
        [
            0x3F0F, 0xBE80, 0x3EB7, 0x39D1, 0x3F2F, 0x3F01, 0xBF8C, 0xBE5C, 0x3EE4, 0xC00A, 0x4027,
            0xBFF8, 0x3F2F, 0x3FAD, 0xBF17, 0xBF68,
        ],
    ];

    /// Blocks whose 16 groups differ: every E4M3 scale at every place, bad groups among good ones,
    /// and neighbours of random sizes.
    fn groups() -> Vec<u16> {
        // Sixteenths of a scale: every magnitude, every middle between two, and values near zero.
        const SIZES: [f32; 16] = [
            96., 80., 64., 56., 48., 40., 32., 28., 24., 20., 16., 12., 8., 4., 2., 1.,
        ];
        let mut out = Vec::new();
        // As they are, then all but the top a BF16 step further out, then one further in.
        for step in [0, 1, -1] {
            for shift in 0..127usize {
                for group in 0..16 {
                    let scale = fp8_e4m3_to_f32(((shift + group) % 127) as u8);
                    out.extend((0..16usize).map(|i| {
                        let from = (i + 16 - group) % 16;
                        let x = f32_to_bf16_rne(SIZES[from] / 16.0 * scale);
                        let x = if from == 0 {
                            x
                        } else {
                            x.saturating_add_signed(step)
                        };
                        x | (((i + group) % 2) << 15) as u16
                    }));
                }
            }
        }
        // One bad number at every place. Every group has another size.
        for at in 0..BLOCK {
            let start = out.len();
            out.extend((0..BLOCK).map(|i| (0x3C00 + i / 16 * 0x80 + i % 16 * 7) as u16));
            out[start + at] = [0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81][at % 5];
        }
        // Between 2^-3 and 4.
        let mut x = 1u64;
        out.extend((0..1024 * BLOCK).map(|_| {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (0x3E00 + (x >> 40) % 0x280) as u16 | ((x >> 60 & 1) << 15) as u16
        }));
        out.extend([ORDER; 4].as_flattened().as_flattened());
        out
    }

    fn hash(parts: &[&[u8]]) -> String {
        let mut hash = Sha256::new();
        parts.iter().for_each(|part| hash.update(part));
        format!("{:x}", hash.finalize())
    }
    fn le(x: &[u16]) -> Vec<u8> {
        x.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn fp8_is_the_one_of_the_reference() {
        let x = whole_blocks();
        let (codes, scales) = FP8.encode_all(&x);
        let read = le(&FP8.decode_all(&codes, &scales));
        assert_eq!(x.len() % BLOCK, 0);
        let got = [&le(&x)[..], &codes, &scales, &read].map(|part| hash(&[part]));
        // From `encode(x, 256)` and `decode` of `fp8_codec.py` on the same input.
        assert_eq!(
            got,
            [
                "c687cf5c156d22e92b654ff38e2d0d4a811794f8aa4c9e51d8487661e1442bb5",
                "e48b5c849cac175a772d474e65a471feefb1af9515532d789c1fb05275cef345",
                "39b6ec260fe57d87d85b749b9d9e75eb83e25339f752aad0cb756bde0db29205",
                "626a96e5e53dcf3e7675d4e22c06018df71d9fc27a441b67e0ac806774da9873",
            ]
        );
    }

    /// `HASHES` of `tools/target/ref/fp4_test.py`, on the same input: 32,209 blocks.
    #[test]
    fn fp4_is_the_one_of_the_reference() {
        let x = cases();
        assert_eq!(x.len(), 32_209 * BLOCK);
        let mut got = vec![hash(&[&le(&x)])];
        for format in [&FP4, &FP4B] {
            let (data, scales) = format.encode_all(&x);
            let read = le(&format.decode_all(&data, &scales));
            got.extend([&data, &scales, &read].map(|part| hash(&[part])));
        }
        assert_eq!(
            got,
            [
                "25e2ec94a4cdff4713c29ebe60691b9806a0b6609678b2e84a65d5e18e6e6495",
                "30cf4584eea3eecf05d120293ced68d79a941805f9d80030537114763b86694f",
                "d53632c3bfb55f263fdad6e84295a1572b73f046434d8ad064109891bcc44399",
                "f20e3b57473daf9dd5514a9f4ad3b43f29393190015e3a595e40971107446bad",
                "3a415c27b06152a77c5f92cf1b9d5e7e77b5456998524269c9a8224e5138292f",
                "644d92b256b19d664e05f3e383976764d64de4434382c6d1f7f085a662a1c009",
                "0f9ea52b5e83ddfcc921f8ce83f815044232dbc3902b4b5f1a76116168350610",
            ]
        );
    }

    #[test]
    fn a_bad_number_spoils_its_sixteen_and_no_other() {
        for format in [&FP4, &FP4B] {
            let good = [0x40C0u16, 0xC040].repeat(BLOCK / 2);
            let want = format.encode_all(&good);
            assert_eq!(format.decode_all(&want.0, &want.1), good);
            for at in 0..BLOCK {
                let mut x = good.clone();
                x[at] = [0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81][at % 5];
                let (data, scales) = format.encode_all(&x);
                let read = format.decode_all(&data, &scales);
                for (i, (read, good)) in read.iter().zip(&good).enumerate() {
                    let want = if i / 16 == at / 16 { 0x7FC0 } else { *good };
                    assert_eq!(*read, want, "{format}: value {i} beside a bad one at {at}");
                }
            }
        }
    }

    #[test]
    fn bf16_is_stored_as_it_is() {
        let x: Vec<u16> = (0..=0xFFFF).collect();
        let (data, beside) = BF16.encode_all(&x);
        assert_eq!((data, beside.len()), (le(&x), 0));
        assert_eq!(BF16.decode_all(&le(&x), &[]), x);
    }

    #[test]
    fn formats_have_names_of_their_own() {
        assert_eq!(<&KvFormat>::default().name, "bf16");
        for f in FORMATS {
            assert_eq!(KvFormat::named(f.name), Some(f));
            assert_eq!(f.block_bytes % 16, 0);
        }
        assert_ne!(BF16, FP8);
        assert_ne!(FP4, FP4B);
        assert_eq!(KvFormat::named("FP8"), None);
    }
}
