//! Exact OCP FP8 E4M3 (`float8_e4m3fn`) and BF16 conversions with IEEE round-to-nearest-even.

/// Converts a raw `BF16` (`u16`) bit pattern to `f32`.
#[inline]
pub const fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Rounds an `f32` to `BF16` (`u16`) using round-to-nearest-ties-to-even (RNE).
/// NaNs are preserved as quiet NaN.
#[inline]
pub const fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let rounding_bias = 0x7FFF + ((bits >> 16) & 1);
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Decodes a raw OCP `float8_e4m3fn` byte using exact IEEE/OCP bit layout (bias 7, no inf).
const fn decode_e4m3(b: u8) -> f32 {
    let sign = (b as u32) & 0x80;
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 15 && mant == 7 {
        return f32::from_bits((sign << 24) | 0x7FC0_0000);
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign << 24);
        }
        // Subnormal: mant * 2^-9, normalize to f32.
        let shift = (mant as u32).leading_zeros() - 29; // mant in 1..=7 => shift in 0..=2
        let norm_mant = ((mant as u32) << (shift + 21)) & 0x007F_FFFF;
        let f32_exp = (120 - shift) << 23;
        return f32::from_bits((sign << 24) | f32_exp | norm_mant);
    }
    let f32_exp = ((exp as u32) + 120) << 23; // 127 - 7 = 120
    let f32_mant = (mant as u32) << 20;
    f32::from_bits((sign << 24) | f32_exp | f32_mant)
}

const E4M3_LUT: [f32; 256] = {
    let mut table = [0.0f32; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = decode_e4m3(i as u8);
        i += 1;
    }
    table
};

/// Decodes an OCP `float8_e4m3fn` byte to `f32`.
#[inline]
pub const fn fp8_e4m3_to_f32(bits: u8) -> f32 {
    E4M3_LUT[bits as usize]
}

/// Quantizes an `f32` to OCP `float8_e4m3fn` using round-to-nearest-ties-to-even (RNE),
/// saturating magnitudes above `448.0` to `±448.0` (`0x7E` / `0xFE`).
#[inline]
pub fn f32_to_fp8_e4m3_rne(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    if x.is_nan() {
        return sign | 0x7F;
    }
    let abs_x = f32::from_bits(bits & 0x7FFF_FFFF);
    if abs_x >= 448.0 {
        return sign | 0x7E;
    }
    if abs_x < 0.015_625 {
        // 2^-6: adding 2^14 aligns the f32 ULP to 2^-9, producing exact RNE subnormals
        // (and seamlessly rolling into normal 0x08 when rounding 15 * 2^-10 -> 1 * 2^-6).
        let rounded = (abs_x + 16_384.0).to_bits() & 0xFF;
        return sign | (rounded as u8);
    }
    let abs_bits = abs_x.to_bits();
    let rounding_bias = 0x7_FFFF + ((abs_bits >> 20) & 1);
    let rounded = abs_bits.wrapping_add(rounding_bias);
    let exp32 = ((rounded >> 23) & 0xFF) as i32 - 127;
    let e4 = (exp32 + 7) as u8;
    let m3 = ((rounded >> 20) & 0x07) as u8;
    sign | (e4 << 3) | m3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_and_ties_to_even() {
        assert_eq!(bf16_to_f32(0x3F80), 1.0);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert!(bf16_to_f32(f32_to_bf16_rne(f32::NAN)).is_nan());
    }

    #[test]
    fn fp8_e4m3_lut_and_rne_cover_subnormals_normals_saturation_and_nan() {
        assert_eq!(fp8_e4m3_to_f32(0x00).to_bits(), 0.0f32.to_bits());
        assert_eq!(fp8_e4m3_to_f32(0x80).to_bits(), (-0.0f32).to_bits());
        assert_eq!(fp8_e4m3_to_f32(0x01), 1.0 / 512.0);
        assert_eq!(fp8_e4m3_to_f32(0x07), 7.0 / 512.0);
        assert_eq!(fp8_e4m3_to_f32(0x08), 1.0 / 64.0);
        assert_eq!(fp8_e4m3_to_f32(0x38), 1.0);
        assert_eq!(fp8_e4m3_to_f32(0x7E), 448.0);
        assert_eq!(fp8_e4m3_to_f32(0xFE), -448.0);
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());

        // Every finite value in E4M3 round-trips cleanly.
        for b in 0..=255u8 {
            let v = fp8_e4m3_to_f32(b);
            if v.is_nan() {
                assert_eq!(f32_to_fp8_e4m3_rne(v) & 0x7F, 0x7F);
            } else {
                assert_eq!(f32_to_fp8_e4m3_rne(v), b, "byte {b:#04x}");
            }
        }

        // Ties to even across subnormal, subnormal->normal, and top normal boundaries.
        assert_eq!(f32_to_fp8_e4m3_rne(1.0 / 1024.0), 0x00); // 0.5 ULP -> even 0
        assert_eq!(f32_to_fp8_e4m3_rne(3.0 / 1024.0), 0x02); // 1.5 ULP -> even 2
        assert_eq!(f32_to_fp8_e4m3_rne(15.0 / 1024.0), 0x08); // 7.5 ULP -> normal 8 (2^-6)
        assert_eq!(f32_to_fp8_e4m3_rne(240.0), 0x77);
        assert_eq!(f32_to_fp8_e4m3_rne(248.0), 0x78); // halfway 240..256 -> even 256 (0x78)
        assert_eq!(f32_to_fp8_e4m3_rne(272.0), 0x78); // halfway 256..288 -> even 256 (0x78)
        assert_eq!(f32_to_fp8_e4m3_rne(432.0), 0x7E); // halfway 416..448 -> even 448 (0x7E)
        assert_eq!(f32_to_fp8_e4m3_rne(1000.0), 0x7E);
        assert_eq!(f32_to_fp8_e4m3_rne(-1000.0), 0xFE);
    }
}
