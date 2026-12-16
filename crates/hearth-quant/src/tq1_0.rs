// TQ1_0: stock llama.cpp ternary packing, GGML type 34.
// 256-element blocks, 54 bytes: qs[48] (5 trits/byte) + qh[4] (4 trits/byte) +
// fp16 scale d (last field).
// Reference: ggml-org/llama.cpp ggml/src/ggml-quants.c (dequantize_row_tq1_0,
// quantize_row_tq1_0_ref) and ggml-common.h (block_tq1_0).
//
// Element layout inside a block (r = 0..256):
//   r < 160  -> byte qs[r % 32],      trit r / 32
//   r < 240  -> byte qs[32 + (r-160) % 16], trit (r-160) / 16
//   else     -> byte qh[(r-240) % 4], trit (r-240) / 4
// A trit is extracted from byte b at plane n with
//   q = (b * 3^n) mod 256;  xi = (q * 3) >> 8;  weight = xi - 1  in {-1, 0, 1}.
// The encoder scales the base-3 digit group by ceil(256 * Q / 243), and the
// multiply-and-shift above inverts that without a division.
//
// The AVX2 kernel decodes a block into an i16 buffer (32/16-element vector
// stages for qs, a 16-element scalar tail for qh) and then runs the same
// `madd` sub-block dot the PTQ1_0 kernel uses. The scalar reference mirrors
// the lane structure of that dot, so the two are bit-identical.

use half::f16;

const BLOCK_SIZE: usize = 256;
const BLOCK_BYTES: usize = 54;
const QS_BYTES: usize = 48;
const QH_BYTES: usize = 4;
const POW3: [u16; 5] = [1, 3, 9, 27, 81];

/// One trit plane of a packed byte: `(((b * 3^n) & 0xFF) * 3 >> 8) - 1`.
#[inline]
fn trit_of(byte: u8, n: usize) -> i16 {
    let prod = (u16::from(byte) * POW3[n]) & 0xFF;
    ((prod * 3) >> 8) as i16 - 1
}

/// Decode one 256-element block into trits (scalar reference).
fn decode_block_scalar(block: &[u8], out: &mut [i16; BLOCK_SIZE]) {
    let qs = &block[..QS_BYTES];
    let qh = &block[QS_BYTES..QS_BYTES + QH_BYTES];
    for n in 0..5 {
        for m in 0..32 {
            out[n * 32 + m] = trit_of(qs[m], n);
        }
    }
    for n in 0..5 {
        for m in 0..16 {
            out[160 + n * 16 + m] = trit_of(qs[32 + m], n);
        }
    }
    for n in 0..4 {
        for j in 0..4 {
            out[240 + n * 4 + j] = trit_of(qh[j], n);
        }
    }
}

/// Dequantize TQ1_0 (type 34) to f32, matching dequantize_row_tq1_0.
pub fn dequantize(data: &[u8], out: &mut [f32]) {
    let blocks = data.len() / BLOCK_BYTES;
    let mut w = [0i16; BLOCK_SIZE];
    for b in 0..blocks {
        let bo = b * BLOCK_BYTES;
        let scale = f16::from_le_bytes([data[bo + 52], data[bo + 53]]).to_f32();
        decode_block_scalar(&data[bo..bo + BLOCK_BYTES], &mut w);
        let base = b * BLOCK_SIZE;
        for i in 0..BLOCK_SIZE {
            if base + i >= out.len() {
                return;
            }
            out[base + i] = w[i] as f32 * scale;
        }
    }
}

/// Dot product of one TQ1_0 row with an f32 vector (scalar reference).
pub fn dot_tq1_0_f32(weight_row: &[u8], vec: &[f32], n: usize) -> f32 {
    let blocks = n / BLOCK_SIZE;
    let mut w = [0i16; BLOCK_SIZE];
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bo = b * BLOCK_BYTES;
        let scale = f16::from_le_bytes([weight_row[bo + 52], weight_row[bo + 53]]).to_f32();
        decode_block_scalar(&weight_row[bo..bo + BLOCK_BYTES], &mut w);
        let base = b * BLOCK_SIZE;
        let mut acc = 0.0f32;
        for i in 0..BLOCK_SIZE {
            acc += w[i] as f32 * vec[base + i];
        }
        sum += acc * scale;
    }
    sum
}

/// Dot product of one TQ1_0 row with a Q8_0-quantized activation vector.
pub fn dot_tq1_0_q8_0(weight_row: &[u8], act_data: &[u8], n: usize) -> f32 {
    unsafe { dot_tq1_0_q8_0_ptr(weight_row.as_ptr(), act_data.as_ptr(), n) }
}

/// # Safety
/// w_ptr valid for n/256*54 bytes, a_ptr valid for n/32*34 bytes.
///
/// Dispatches to the AVX2 kernel when the CPU supports it; the scalar path is
/// the reference implementation and the fallback for other targets.
pub unsafe fn dot_tq1_0_q8_0_ptr(w_ptr: *const u8, a_ptr: *const u8, n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            return dot_tq1_0_q8_0_avx2(w_ptr, a_ptr, n);
        }
    }
    dot_tq1_0_q8_0_ptr_scalar(w_ptr, a_ptr, n)
}

/// Name of the kernel [`dot_tq1_0_q8_0_ptr`] selects on this machine.
pub fn kernel_name() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            return "avx2";
        }
    }
    "scalar"
}

#[cfg(target_arch = "x86_64")]
static AVX2_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// Cached AVX2 + F16C probe (2 = unknown, 1 = yes, 0 = no).
#[cfg(target_arch = "x86_64")]
#[inline]
fn avx2_available() -> bool {
    use std::sync::atomic::Ordering;
    let v = AVX2_STATE.load(Ordering::Relaxed);
    if v < 2 {
        return v == 1;
    }
    let ok =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c");
    AVX2_STATE.store(if ok { 1 } else { 0 }, Ordering::Relaxed);
    ok
}

/// AVX2 TQ1_0 x Q8_0 dot. A 256-element block covers exactly eight 32-element
/// Q8_0 sub-blocks, so the block is decoded once into `wvals` and each sub-block
/// is a 16-lane `madd` pair, accumulated in f32 with the sub-block scale.
///
/// # Safety
/// Same contract as the scalar version.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "f16c")]
pub unsafe fn dot_tq1_0_q8_0_avx2(w_ptr: *const u8, a_ptr: *const u8, n: usize) -> f32 {
    use std::arch::x86_64::*;
    let blocks = n / BLOCK_SIZE;
    if blocks == 0 {
        return 0.0;
    }
    let mask_ff = _mm256_set1_epi16(0xFF);
    let three = _mm256_set1_epi16(3);
    let one = _mm256_set1_epi16(1);
    let mut wvals = [0i16; BLOCK_SIZE];
    let wp = wvals.as_mut_ptr();
    let mut sum = 0.0f32;

    for b in 0..blocks {
        let bo = b * BLOCK_BYTES;
        let scale = crate::f16_bits_to_f32(u16::from_le_bytes([
            *w_ptr.add(bo + 52),
            *w_ptr.add(bo + 53),
        ]));

        // First 32 qs bytes: five planes of 32 elements each.
        let raw = _mm256_loadu_si256(w_ptr.add(bo) as *const __m256i);
        let lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(raw));
        let hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(raw, 1));
        for (nn, &p3) in POW3.iter().enumerate() {
            let vp = _mm256_set1_epi16(p3 as i16);
            let tlo = _mm256_and_si256(_mm256_mullo_epi16(lo, vp), mask_ff);
            let vlo = _mm256_sub_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(tlo, three), 8), one);
            _mm256_storeu_si256(wp.add(nn * 32) as *mut __m256i, vlo);

            let thi = _mm256_and_si256(_mm256_mullo_epi16(hi, vp), mask_ff);
            let vhi = _mm256_sub_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(thi, three), 8), one);
            _mm256_storeu_si256(wp.add(nn * 32 + 16) as *mut __m256i, vhi);
        }
        // Remaining 16 qs bytes: five planes of 16 elements each.
        let raw2 = _mm_loadu_si128(w_ptr.add(bo + 32) as *const __m128i);
        let mid = _mm256_cvtepu8_epi16(raw2);
        for (nn, &p3) in POW3.iter().enumerate() {
            let vp = _mm256_set1_epi16(p3 as i16);
            let t = _mm256_and_si256(_mm256_mullo_epi16(mid, vp), mask_ff);
            let v = _mm256_sub_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(t, three), 8), one);
            _mm256_storeu_si256(wp.add(160 + nn * 16) as *mut __m256i, v);
        }
        // qh: 4 bytes x 4 trits, interleaved as [n][byte] at elements 240..256.
        for n in 0..4 {
            for j in 0..QH_BYTES {
                let byte = *w_ptr.add(bo + QS_BYTES + j);
                *wp.add(240 + n * 4 + j) = trit_of(byte, n);
            }
        }

        let mut acc = _mm256_setzero_ps();
        for s in 0..8 {
            let a_off = (b * 8 + s) * 34;
            let a_scale = crate::f16_bits_to_f32(u16::from_le_bytes([
                *a_ptr.add(a_off),
                *a_ptr.add(a_off + 1),
            ]));
            let wl = _mm256_loadu_si256(wp.add(s * 32) as *const __m256i);
            let wh = _mm256_loadu_si256(wp.add(s * 32 + 16) as *const __m256i);
            let a32 = _mm256_loadu_si256(a_ptr.add(a_off + 2) as *const __m256i);
            let al = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a32));
            let ah = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a32, 1));
            let p = _mm256_add_epi32(_mm256_madd_epi16(wl, al), _mm256_madd_epi16(wh, ah));
            acc = _mm256_add_ps(
                acc,
                _mm256_mul_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(a_scale)),
            );
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        let block_acc: f32 = lanes.iter().sum();
        sum += block_acc * scale;
    }
    sum
}

/// Paired-token TQ1_0 x Q8_0 dot: one weight block is decoded once and dotted
/// against two activation rows. Bit-identical to two calls to
/// [`dot_tq1_0_q8_0_ptr`], so only the prefill path is affected.
///
/// # Safety
/// w_ptr valid for n/256*54 bytes, a0_ptr and a1_ptr each valid for n/32*34 bytes.
pub unsafe fn dot_tq1_0_q8_0x2_ptr(
    w_ptr: *const u8,
    a0_ptr: *const u8,
    a1_ptr: *const u8,
    n: usize,
) -> (f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if avx2_available() {
            return dot_tq1_0_q8_0x2_avx2(w_ptr, a0_ptr, a1_ptr, n);
        }
    }
    (
        dot_tq1_0_q8_0_ptr(w_ptr, a0_ptr, n),
        dot_tq1_0_q8_0_ptr(w_ptr, a1_ptr, n),
    )
}

/// AVX2 paired-token kernel: the decode half of [`dot_tq1_0_q8_0_avx2`] runs
/// once per block, then the sub-block dot runs once for each activation row.
///
/// # Safety
/// Same contract as [`dot_tq1_0_q8_0x2_ptr`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "f16c")]
pub unsafe fn dot_tq1_0_q8_0x2_avx2(
    w_ptr: *const u8,
    a0_ptr: *const u8,
    a1_ptr: *const u8,
    n: usize,
) -> (f32, f32) {
    use std::arch::x86_64::*;
    let blocks = n / BLOCK_SIZE;
    if blocks == 0 {
        return (0.0, 0.0);
    }
    let mask_ff = _mm256_set1_epi16(0xFF);
    let three = _mm256_set1_epi16(3);
    let one = _mm256_set1_epi16(1);
    let mut wvals = [0i16; BLOCK_SIZE];
    let wp = wvals.as_mut_ptr();
    let mut sums = [0.0f32; 2];

    for b in 0..blocks {
        let bo = b * BLOCK_BYTES;
        let scale = crate::f16_bits_to_f32(u16::from_le_bytes([
            *w_ptr.add(bo + 52),
            *w_ptr.add(bo + 53),
        ]));

        let raw = _mm256_loadu_si256(w_ptr.add(bo) as *const __m256i);
        let lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(raw));
        let hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(raw, 1));
        for (nn, &p3) in POW3.iter().enumerate() {
            let vp = _mm256_set1_epi16(p3 as i16);
            let tlo = _mm256_and_si256(_mm256_mullo_epi16(lo, vp), mask_ff);
            let vlo = _mm256_sub_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(tlo, three), 8), one);
            _mm256_storeu_si256(wp.add(nn * 32) as *mut __m256i, vlo);
            let thi = _mm256_and_si256(_mm256_mullo_epi16(hi, vp), mask_ff);
            let vhi = _mm256_sub_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(thi, three), 8), one);
            _mm256_storeu_si256(wp.add(nn * 32 + 16) as *mut __m256i, vhi);
        }
        let raw2 = _mm_loadu_si128(w_ptr.add(bo + 32) as *const __m128i);
        let mid = _mm256_cvtepu8_epi16(raw2);
        for (nn, &p3) in POW3.iter().enumerate() {
            let vp = _mm256_set1_epi16(p3 as i16);
            let t = _mm256_and_si256(_mm256_mullo_epi16(mid, vp), mask_ff);
            let v = _mm256_sub_epi16(_mm256_srli_epi16(_mm256_mullo_epi16(t, three), 8), one);
            _mm256_storeu_si256(wp.add(160 + nn * 16) as *mut __m256i, v);
        }
        for n in 0..4 {
            for j in 0..QH_BYTES {
                let byte = *w_ptr.add(bo + QS_BYTES + j);
                *wp.add(240 + n * 4 + j) = trit_of(byte, n);
            }
        }

        let mut acc = [_mm256_setzero_ps(); 2];
        for (t, a_ptr) in [a0_ptr, a1_ptr].into_iter().enumerate() {
            for s in 0..8 {
                let a_off = (b * 8 + s) * 34;
                let a_scale = crate::f16_bits_to_f32(u16::from_le_bytes([
                    *a_ptr.add(a_off),
                    *a_ptr.add(a_off + 1),
                ]));
                let wl = _mm256_loadu_si256(wp.add(s * 32) as *const __m256i);
                let wh = _mm256_loadu_si256(wp.add(s * 32 + 16) as *const __m256i);
                let a32 = _mm256_loadu_si256(a_ptr.add(a_off + 2) as *const __m256i);
                let al = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a32));
                let ah = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a32, 1));
                let p = _mm256_add_epi32(_mm256_madd_epi16(wl, al), _mm256_madd_epi16(wh, ah));
                acc[t] = _mm256_add_ps(
                    acc[t],
                    _mm256_mul_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(a_scale)),
                );
            }
        }
        let mut lanes = [0.0f32; 8];
        for (t, &a) in acc.iter().enumerate() {
            _mm256_storeu_ps(lanes.as_mut_ptr(), a);
            sums[t] += lanes.iter().sum::<f32>() * scale;
        }
    }
    (sums[0], sums[1])
}

/// Scalar reference for [`dot_tq1_0_q8_0_ptr`], mirroring the AVX2 lane layout:
/// each 32-element sub-block yields eight i32 lanes of paired products, which
/// are widened, scaled and accumulated in the same order as the vector kernel.
///
/// # Safety
/// Same contract as [`dot_tq1_0_q8_0_ptr`].
pub unsafe fn dot_tq1_0_q8_0_ptr_scalar(w_ptr: *const u8, a_ptr: *const u8, n: usize) -> f32 {
    let blocks = n / BLOCK_SIZE;
    let mut w = [0i16; BLOCK_SIZE];
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bo = b * BLOCK_BYTES;
        let scale = f16::from_le_bytes([*w_ptr.add(bo + 52), *w_ptr.add(bo + 53)]).to_f32();
        let block = std::slice::from_raw_parts(w_ptr.add(bo), BLOCK_BYTES);
        decode_block_scalar(block, &mut w);

        let mut acc_lanes = [0.0f32; 8];
        for s in 0..8 {
            let a_off = (b * 8 + s) * 34;
            let a_scale = f16::from_le_bytes([*a_ptr.add(a_off), *a_ptr.add(a_off + 1)]).to_f32();
            let a = std::slice::from_raw_parts(a_ptr.add(a_off + 2), 32);
            let wb = &w[s * 32..s * 32 + 32];
            for k in 0..8 {
                let lo = i32::from(wb[2 * k]) * i32::from(a[2 * k] as i8)
                    + i32::from(wb[2 * k + 1]) * i32::from(a[2 * k + 1] as i8);
                let hi = i32::from(wb[16 + 2 * k]) * i32::from(a[16 + 2 * k] as i8)
                    + i32::from(wb[16 + 2 * k + 1]) * i32::from(a[16 + 2 * k + 1] as i8);
                acc_lanes[k] += ((lo + hi) as f32) * a_scale;
            }
        }
        let block_acc: f32 = acc_lanes.iter().sum();
        sum += block_acc * scale;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic pseudo-random row of f32 values in [-1, 1].
    fn pseudo_random(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0) - 1.0
            })
            .collect()
    }

    /// Pack 5 trits (each -1, 0, +1) into a TQ1_0 byte, the reference way:
    /// digits 0..2, big-endian base 3, then ceil(256 * q / 243).
    fn pack_trits(trits: &[i16; 5]) -> u8 {
        let mut q: u16 = 0;
        for &t in trits {
            q = q * 3 + (t + 1) as u16;
        }
        (q * 256).div_ceil(243) as u8
    }

    /// Build one TQ1_0 block from 256 trits and a scale, using the element
    /// layout of the reference dequantizer in reverse.
    fn build_block(w: &[i16; 256], scale: f32) -> [u8; BLOCK_BYTES] {
        let mut out = [0u8; BLOCK_BYTES];
        for m in 0..32 {
            let tr = [w[m], w[32 + m], w[64 + m], w[96 + m], w[128 + m]];
            out[m] = pack_trits(&tr);
        }
        for m in 0..16 {
            let tr = [w[160 + m], w[176 + m], w[192 + m], w[208 + m], w[224 + m]];
            out[32 + m] = pack_trits(&tr);
        }
        for j in 0..4 {
            // qh packs four trits; the encoder shifts them into the top four
            // base-3 digits, which is a fifth digit of zero (trit -1).
            let tr = [w[240 + j], w[244 + j], w[248 + j], w[252 + j], -1];
            out[48 + j] = pack_trits(&tr);
        }
        let bits = f16::from_f32(scale).to_bits();
        out[52..54].copy_from_slice(&bits.to_le_bytes());
        out
    }

    /// Every trit pattern a byte can encode decodes back to the same trit in
    /// all five planes, for all 256 byte values.
    #[test]
    fn every_byte_round_trips_through_the_trit_extractor() {
        for t0 in -1i16..=1 {
            for t1 in -1i16..=1 {
                for t2 in -1i16..=1 {
                    for t3 in -1i16..=1 {
                        for t4 in -1i16..=1 {
                            let tr = [t0, t1, t2, t3, t4];
                            let b = pack_trits(&tr);
                            for (n, &expect) in tr.iter().enumerate() {
                                assert_eq!(trit_of(b, n), expect, "byte {b} plane {n}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// Dequantize must place each weight at the element index the reference
    /// layout assigns it.
    #[test]
    fn dequantize_places_elements_in_reference_order() {
        let mut w = [0i16; 256];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = match i % 3 {
                0 => -1,
                1 => 0,
                _ => 1,
            };
        }
        // Make the tail distinctive so an order slip there is visible.
        for (i, slot) in w.iter_mut().enumerate().skip(240) {
            *slot = if i % 2 == 0 { 1 } else { -1 };
        }
        let block = build_block(&w, 0.5);
        let mut out = [0.0f32; 256];
        dequantize(&block, &mut out);
        for i in 0..256 {
            assert_eq!(out[i], w[i] as f32 * 0.5, "element {i}");
        }
    }

    /// The AVX2 kernel and the scalar reference are bit-identical.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_bit_for_bit() {
        if !avx2_available() {
            return;
        }
        let n = 512;
        let mut w = vec![0u8; n / BLOCK_SIZE * BLOCK_BYTES];
        for (bi, block) in w.as_chunks_mut::<BLOCK_BYTES>().0.iter_mut().enumerate() {
            let mut trits = [0i16; 256];
            let mut s = 0x1234_5678u32 ^ (bi as u32).wrapping_mul(2_654_435_761);
            for t in trits.iter_mut() {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *t = ((s >> 16) % 3) as i16 - 1;
            }
            let scale = 0.125 * (bi as f32 + 1.0);
            block.copy_from_slice(&build_block(&trits, scale));
        }
        let x = pseudo_random(n, 42);
        let mut q8 = Vec::new();
        crate::quantize_q8_0(&x, &mut q8);
        let vector = unsafe { dot_tq1_0_q8_0_avx2(w.as_ptr(), q8.as_ptr(), n) };
        let scalar = unsafe { dot_tq1_0_q8_0_ptr_scalar(w.as_ptr(), q8.as_ptr(), n) };
        assert_eq!(vector.to_bits(), scalar.to_bits(), "{vector} vs {scalar}");

        // And the f32 reference agrees with the q8 path to within q8 noise.
        let f32_dot = dot_tq1_0_f32(&w, &x, n);
        assert!(
            (f32_dot - scalar).abs() <= f32_dot.abs() * 0.02 + 0.05,
            "f32 {f32_dot} vs q8 {scalar}"
        );
    }

    /// The paired-token kernel must equal two independent single-token dots.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn paired_kernel_is_bit_identical_to_two_single_dots() {
        if !avx2_available() {
            return;
        }
        let n = 512;
        let mut w = vec![0u8; n / BLOCK_SIZE * BLOCK_BYTES];
        for (bi, block) in w.as_chunks_mut::<BLOCK_BYTES>().0.iter_mut().enumerate() {
            let mut trits = [0i16; 256];
            let mut s = 0x9e37_79b9u32 ^ (bi as u32).wrapping_mul(0x85eb_ca6b);
            for t in trits.iter_mut() {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *t = ((s >> 16) % 3) as i16 - 1;
            }
            block.copy_from_slice(&build_block(&trits, 0.0625 * (bi as f32 + 1.0)));
        }
        let x0 = pseudo_random(n, 7);
        let x1 = pseudo_random(n, 99);
        let mut q0 = Vec::new();
        let mut q1 = Vec::new();
        crate::quantize_q8_0(&x0, &mut q0);
        crate::quantize_q8_0(&x1, &mut q1);
        let paired = unsafe { dot_tq1_0_q8_0x2_ptr(w.as_ptr(), q0.as_ptr(), q1.as_ptr(), n) };
        let s0 = unsafe { dot_tq1_0_q8_0_ptr(w.as_ptr(), q0.as_ptr(), n) };
        let s1 = unsafe { dot_tq1_0_q8_0_ptr(w.as_ptr(), q1.as_ptr(), n) };
        assert_eq!(paired.0.to_bits(), s0.to_bits(), "{} vs {s0}", paired.0);
        assert_eq!(paired.1.to_bits(), s1.to_bits(), "{} vs {s1}", paired.1);
    }
}
