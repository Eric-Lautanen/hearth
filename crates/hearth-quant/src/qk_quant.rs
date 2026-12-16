use half::f16;

/// Q2_K dequant: 256 elements → f32, super-block structure
/// Block layout (84 bytes, reference ggml-common.h `block_q2_K`):
///   scales[16]  at 0   4-bit scale (low nibble) + 4-bit min (high nibble)
///   qs[64]      at 16  2-bit quants, 4 per byte (2-bit plane per 16-element group)
///   d           at 80  fp16 super-block scale for scales
///   dmin        at 82  fp16 super-block scale for mins
pub fn dequantize_q2_k(data: &[u8], out: &mut [f32]) {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 84;
    let blocks = data.len() / BLOCK_BYTES;
    for b in 0..blocks {
        let bp = b * BLOCK_BYTES;
        let dp = b * BLOCK_SIZE;
        let d = f16::from_le_bytes([data[bp + 80], data[bp + 81]]).to_f32();
        let dmin = f16::from_le_bytes([data[bp + 82], data[bp + 83]]).to_f32();
        let scales = &data[bp..bp + 16];
        let qs = &data[bp + 16..bp + 80];
        let mut is = 0usize;
        for half in 0..2 {
            let mut shift = 0u32;
            for j in 0..4 {
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    let idx = dp + half * 128 + j * 32 + l;
                    if idx < out.len() {
                        let q = (qs[half * 32 + l] >> shift) & 3;
                        out[idx] = dl * q as f32 - ml;
                    }
                }
                let sc = scales[is];
                is += 1;
                let dl = d * (sc & 0xF) as f32;
                let ml = dmin * (sc >> 4) as f32;
                for l in 0..16 {
                    let idx = dp + half * 128 + j * 32 + 16 + l;
                    if idx < out.len() {
                        let q = (qs[half * 32 + 16 + l] >> shift) & 3;
                        out[idx] = dl * q as f32 - ml;
                    }
                }
                shift += 2;
            }
        }
    }
}

/// Q5_K dequant: 256 elements → f32
/// Block size: 176 bytes per 256 elements
pub fn dequantize_q5_k(data: &[u8], out: &mut [f32]) {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 176;
    let blocks = data.len() / BLOCK_BYTES;
    for b in 0..blocks {
        let bp = b * BLOCK_BYTES;
        let dp = b * BLOCK_SIZE;
        let d = f16::from_le_bytes([data[bp], data[bp + 1]]).to_f32();
        let dmin = f16::from_le_bytes([data[bp + 2], data[bp + 3]]).to_f32();
        let mut scales = [0u8; 16];
        let sc_off = bp + 4;
        scales.copy_from_slice(&data[sc_off..sc_off + 16]);
        // High bits for the 5th bit (32 bytes)
        let hi_off = bp + 20;
        // 5-bit quantized data: Q5_K packs as 4-bit low (64 bytes) + 1-bit high (32 bytes)
        let ql_off = bp + 52;
        for j in 0..64 {
            let ql = data[ql_off + j];
            let qh = data[hi_off + j / 2];
            for k in 0..4 {
                let idx = j * 4 + k;
                if dp + idx >= out.len() {
                    break;
                }
                let si = idx / 16;
                // Low 4 bits from ql, high bit from qh (2 values per byte)
                let nib = (ql >> (k * 2)) & 0x03;
                let hb = (qh >> (if k < 2 { k * 4 + 2 } else { (k - 2) * 4 })) & 0x01;
                let v = nib as i32 | ((hb as i32) << 2);
                let dl = d * ((scales[si] & 0x0F) as f32);
                let ml = dmin * ((scales[si] >> 4) as f32);
                out[dp + idx] = (v as f32) * dl - ml;
            }
        }
    }
}

/// Q6_K dequant: 256 elements per block
/// Block layout (210 bytes total):
///   ql[128]    lower 4 bits of each 6-bit quant (2 values per byte)
///   qh[64]     upper 2 bits of each 6-bit quant (4 values per byte)
///   scales[16] int8 scales, one per 16-element sub-block
///   d[2]       fp16 super-block scale
pub fn dequantize_q6_k(data: &[u8], out: &mut [f32]) {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 210;
    let blocks = data.len() / BLOCK_BYTES;
    for b in 0..blocks {
        let bp = b * BLOCK_BYTES;
        let dp = b * BLOCK_SIZE;
        let ql_off = bp;
        let qh_off = bp + 128;
        let sc_off = bp + 192;
        let d = f16::from_le_bytes([data[bp + 208], data[bp + 209]]).to_f32();
        for i in 0..256usize {
            let out_idx = dp + i;
            if out_idx >= out.len() {
                break;
            }
            let ql_byte = data[ql_off + i / 2];
            let low4 = if i % 2 == 0 {
                ql_byte & 0x0F
            } else {
                ql_byte >> 4
            };
            let qh_byte = data[qh_off + i / 4];
            let high2 = (qh_byte >> ((i % 4) * 2)) & 0x03;
            let q = ((low4 as i32) | ((high2 as i32) << 4)) - 32;
            let scale = data[sc_off + i / 16] as i8 as f32;
            out[out_idx] = (q as f32) * scale * d;
        }
    }
}

/// Q6_K fused dot product: compute q·vec without full dequant.
/// Block: 256 elements packed into 210 bytes (ql[128], qh[64], scales[16], d[2]).
pub fn dot_q6_k_f32(row: &[u8], vec: &[f32], n: usize) -> f32 {
    use half::f16;
    use wide::f32x8;
    let blocks = n / 256;
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bp = b * 210;
        let d = f16::from_le_bytes([row[bp + 208], row[bp + 209]]).to_f32();
        let vec_base = b * 256;
        for sb in 0..16 {
            let sc = row[bp + 192 + sb] as i8 as f32;
            let sd = sc * d;
            let elem_base = sb * 16;
            for i in (0..16).step_by(8) {
                let mut q = [0.0f32; 8];
                for (j, qj) in q.iter_mut().enumerate() {
                    let elem = elem_base + i + j;
                    let ql_byte = row[bp + (elem >> 1)];
                    let low4 = if (elem & 1) == 0 {
                        ql_byte & 0x0F
                    } else {
                        ql_byte >> 4
                    };
                    let qh_byte = row[bp + 128 + (elem >> 2)];
                    let high2 = (qh_byte >> ((elem & 3) << 1)) & 0x03;
                    let quant = (low4 | (high2 << 4)) as i32 - 32;
                    *qj = (quant as f32) * sd;
                }
                let vq = f32x8::new(q);
                let vv = f32x8::from(&vec[vec_base + elem_base + i..vec_base + elem_base + i + 8]);
                sum += vq.mul_add(vv, f32x8::ZERO).reduce_add();
            }
        }
    }
    sum
}

/// Unpack the 12 packed scale bytes of a Q3_K block into 16 signed 6-bit
/// scales, mirroring the reference's 32-bit shuffle (`dequantize_row_q3_K`).
fn unpack_q3_k_scales(raw: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let word = |o: usize| u32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]);
    let mut aux = [word(0), word(4), word(8), 0u32];
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut out = [0i8; 16];
    for (i, w) in aux.iter().enumerate() {
        let bytes = w.to_le_bytes();
        for k in 0..4 {
            out[i * 4 + k] = bytes[k] as i8;
        }
    }
    out
}

/// Q3_K block layout (110 bytes, reference `block_q3_K`):
///   hmask[32]  at 0   high bit of each 3-bit quant (bit per 16-element group)
///   qs[64]     at 32  low 2 bits, 2-bit plane per 16-element group
///   scales[12] at 96  packed 6-bit scales (16 of them)
///   d          at 108 fp16 super-block scale
///
/// Decode the 256 signed 3-bit quants (in [-4, 3]) into `q` and return `d`.
fn decode_q3_k_block(block: &[u8], q: &mut [i16; 256]) -> f32 {
    let hmask = &block[..32];
    let qs = &block[32..96];
    let d_all = f16::from_le_bytes([block[108], block[109]]).to_f32();
    let mut m: u8 = 1;
    // hmask stays on the same 32 bytes across both 128-element halves; the bit
    // `m` walks 1,2,4,8 then 16,32,64,128. Only qs advances by 32 per half.
    for half in 0..2 {
        let mut shift = 0u32;
        for j in 0..4 {
            for l in 0..16 {
                let qi = half * 32 + l;
                let high = if hmask[l] & m != 0 { 0 } else { 4 };
                q[half * 128 + j * 32 + l] = (((qs[qi] >> shift) & 3) as i16) - high;
            }
            for l in 0..16 {
                let qi = half * 32 + 16 + l;
                let high = if hmask[16 + l] & m != 0 { 0 } else { 4 };
                q[half * 128 + j * 32 + 16 + l] = (((qs[qi] >> shift) & 3) as i16) - high;
            }
            shift += 2;
            m <<= 1;
        }
    }
    d_all
}

/// Q3_K dequant: 256 elements → f32
/// Block size: 110 bytes per 256 elements
pub fn dequantize_q3_k(data: &[u8], out: &mut [f32]) {
    const BLOCK_SIZE: usize = 256;
    const BLOCK_BYTES: usize = 110;
    let blocks = data.len() / BLOCK_BYTES;
    let mut q = [0i16; BLOCK_SIZE];
    for b in 0..blocks {
        let bp = b * BLOCK_BYTES;
        let dp = b * BLOCK_SIZE;
        let block = &data[bp..bp + BLOCK_BYTES];
        let d_all = decode_q3_k_block(block, &mut q);
        let scales = unpack_q3_k_scales(&block[96..108]);
        for i in 0..BLOCK_SIZE {
            if dp + i >= out.len() {
                break;
            }
            let dl = d_all * (scales[i / 16] as f32 - 32.0);
            out[dp + i] = dl * q[i] as f32;
        }
    }
}

/// Dot product of one Q3_K row with a Q8_0-quantized activation vector.
///
/// # Safety
/// w_ptr valid for n/256*110 bytes, a_ptr valid for n/32*34 bytes.
pub unsafe fn dot_q3_k_q8_0_ptr(w_ptr: *const u8, a_ptr: *const u8, n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if !crate::scalar_only() && q3_k_avx2_available() {
            return dot_q3_k_q8_0_avx2(w_ptr, a_ptr, n);
        }
    }
    dot_q3_k_q8_0_ptr_scalar(w_ptr, a_ptr, n)
}

/// Scalar reference for [`dot_q3_k_q8_0_ptr`]. Its integer products are exact in
/// both paths; the float accumulation order differs (per-group scalar sums vs
/// vector-lane sums), so the AVX2 kernel agrees with it to a tight tolerance,
/// not bit-for-bit.
///
/// # Safety
/// Same contract as [`dot_q3_k_q8_0_ptr`].
pub unsafe fn dot_q3_k_q8_0_ptr_scalar(w_ptr: *const u8, a_ptr: *const u8, n: usize) -> f32 {
    const BLOCK_BYTES: usize = 110;
    let blocks = n / 256;
    let mut q = [0i16; 256];
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let bo = b * BLOCK_BYTES;
        let block = std::slice::from_raw_parts(w_ptr.add(bo), BLOCK_BYTES);
        let d_all = decode_q3_k_block(block, &mut q);
        let scales = unpack_q3_k_scales(&block[96..108]);
        let mut block_sum = 0.0f32;
        for s in 0..8 {
            let a_off = (b * 8 + s) * 34;
            let a_scale = f16::from_le_bytes([*a_ptr.add(a_off), *a_ptr.add(a_off + 1)]).to_f32();
            let a = std::slice::from_raw_parts(a_ptr.add(a_off + 2), 32);
            let mut p0 = 0i32;
            let mut p1 = 0i32;
            for i in 0..16 {
                p0 += i32::from(q[s * 32 + i]) * i32::from(a[i] as i8);
                p1 += i32::from(q[s * 32 + 16 + i]) * i32::from(a[16 + i] as i8);
            }
            let sc0 = d_all * (scales[s * 2] as f32 - 32.0);
            let sc1 = d_all * (scales[s * 2 + 1] as f32 - 32.0);
            block_sum += ((p0 as f32) * sc0 + (p1 as f32) * sc1) * a_scale;
        }
        sum += block_sum;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
static Q3_K_AVX2_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// Cached AVX2 + F16C probe (2 = unknown, 1 = yes, 0 = no).
#[cfg(target_arch = "x86_64")]
#[inline]
fn q3_k_avx2_available() -> bool {
    use std::sync::atomic::Ordering;
    let v = Q3_K_AVX2_STATE.load(Ordering::Relaxed);
    if v < 2 {
        return v == 1;
    }
    let ok =
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c");
    Q3_K_AVX2_STATE.store(if ok { 1 } else { 0 }, Ordering::Relaxed);
    ok
}

/// AVX2 Q3_K x Q8_0 dot. Each 256-element block decodes to sixteen 16-lane
/// groups (two per 32-element Q8_0 sub-block), and each group is a 16-lane
/// `madd` accumulated in vector lanes; the block's sixteen scales and eight
/// activation scales are folded into one 16-entry vector up front. The lane
/// accumulation order differs from [`dot_q3_k_q8_0_ptr_scalar`] only in f32
/// rounding, so the two agree within a tight relative tolerance.
///
/// # Safety
/// Same contract as [`dot_q3_k_q8_0_ptr`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[target_feature(enable = "f16c")]
pub unsafe fn dot_q3_k_q8_0_avx2(w_ptr: *const u8, a_ptr: *const u8, n: usize) -> f32 {
    use std::arch::x86_64::*;
    const BLOCK_BYTES: usize = 110;
    let blocks = n / 256;
    if blocks == 0 {
        return 0.0;
    }
    let three = _mm256_set1_epi16(3);
    let zero = _mm256_setzero_si256();
    let four = _mm256_set1_epi16(4);
    let bias = _mm256_set1_ps(32.0);
    let mut sum = 0.0f32;
    let mut lanes = [0.0f32; 8];

    for b in 0..blocks {
        let bo = b * BLOCK_BYTES;
        let hm = _mm256_loadu_si256(w_ptr.add(bo) as *const __m256i);
        let hm_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(hm));
        let hm_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(hm, 1));
        let d_all = crate::f16_bits_to_f32(u16::from_le_bytes([
            *w_ptr.add(bo + 108),
            *w_ptr.add(bo + 109),
        ]));

        // The sixteen group scales, already biased and multiplied by d_all and
        // by their sub-block's activation scale: entry 2s is the low 16 elements
        // of sub-block s, entry 2s+1 the high 16.
        let scales = unpack_q3_k_scales(std::slice::from_raw_parts(w_ptr.add(96 + bo), 12));
        let sc_raw = _mm_loadu_si128(scales.as_ptr() as *const __m128i);
        let sc16 = _mm256_cvtepi8_epi16(sc_raw);
        let d_vec = _mm256_set1_ps(d_all);
        let sc_lo = _mm256_mul_ps(
            _mm256_sub_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(sc16))),
                bias,
            ),
            d_vec,
        );
        let sc_hi = _mm256_mul_ps(
            _mm256_sub_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(sc16, 1))),
                bias,
            ),
            d_vec,
        );
        let mut asc16 = [0u16; 8];
        for (s, slot) in asc16.iter_mut().enumerate() {
            let off = (b * 8 + s) * 34;
            *slot = u16::from_le_bytes([*a_ptr.add(off), *a_ptr.add(off + 1)]);
        }
        let a_sc = _mm256_cvtph_ps(_mm_loadu_si128(asc16.as_ptr() as *const __m128i));
        let a_lo = _mm256_unpacklo_ps(a_sc, a_sc);
        let a_hi = _mm256_unpackhi_ps(a_sc, a_sc);
        let pair_lo = _mm256_permute2f128_ps(a_lo, a_hi, 0x20);
        let pair_hi = _mm256_permute2f128_ps(a_lo, a_hi, 0x31);
        let mut scv = [0f32; 16];
        _mm256_storeu_ps(scv.as_mut_ptr(), _mm256_mul_ps(sc_lo, pair_lo));
        _mm256_storeu_ps(scv.as_mut_ptr().add(8), _mm256_mul_ps(sc_hi, pair_hi));
        let scp = scv.as_ptr();

        let mut acc = _mm256_setzero_ps();
        for half in 0..2 {
            let qs_raw = _mm256_loadu_si256(w_ptr.add(bo + 32 + half * 32) as *const __m256i);
            let mut qs_lo = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(qs_raw));
            let mut qs_hi = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(qs_raw, 1));
            for j in 0..4 {
                let m = _mm256_set1_epi16(1i16 << (half * 4 + j));
                let q_lo = _mm256_sub_epi16(
                    _mm256_and_si256(qs_lo, three),
                    _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(hm_lo, m), zero), four),
                );
                let q_hi = _mm256_sub_epi16(
                    _mm256_and_si256(qs_hi, three),
                    _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_and_si256(hm_hi, m), zero), four),
                );
                qs_lo = _mm256_srli_epi16(qs_lo, 2);
                qs_hi = _mm256_srli_epi16(qs_hi, 2);

                let s = half * 4 + j;
                let a_off = (b * 8 + s) * 34;
                let a_raw = _mm256_loadu_si256(a_ptr.add(a_off + 2) as *const __m256i);
                let a_lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(a_raw));
                let a_hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(a_raw, 1));

                let p0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(q_lo, a_lo16));
                let p1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(q_hi, a_hi16));
                let sc0 = _mm256_broadcast_ss(&*scp.add(s * 2));
                let sc1 = _mm256_broadcast_ss(&*scp.add(s * 2 + 1));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(p0, sc0));
                acc = _mm256_add_ps(acc, _mm256_mul_ps(p1, sc1));
            }
        }
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        sum += lanes.iter().sum::<f32>();
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    /// Q2_K: with unit scales and zero mins, the 2-bit plane index `j` of each
    /// 16-element group must land on element `half*128 + j*32 + h2*16 + l`.
    #[test]
    fn q2_k_places_each_two_bit_plane_in_reference_order() {
        let mut block = [0u8; 84];
        // scales: low nibble = 1 (scale), high nibble = 0 (min)
        for s in block.iter_mut().take(16) {
            *s = 0x01;
        }
        // qs = 0b11_10_01_00: plane 0 -> 0, plane 1 -> 1, plane 2 -> 2, plane 3 -> 3
        for q in block.iter_mut().skip(16).take(64) {
            *q = 0xE4;
        }
        block[80..82].copy_from_slice(&f16::from_f32(1.0).to_bits().to_le_bytes());
        block[82..84].copy_from_slice(&f16::from_f32(0.0).to_bits().to_le_bytes());
        let mut out = [0.0f32; 256];
        dequantize_q2_k(&block, &mut out);
        for (idx, &v) in out.iter().enumerate() {
            let rem = idx % 128;
            let j = rem / 32;
            assert_eq!(v, j as f32, "element {idx}");
        }
    }

    /// Build a Q3_K block from explicit scales (0..63, stored biased by 32) and
    /// deterministic quants, using the reference packing.
    fn build_q3_k_block(seed: u32, scales: &[u8; 16], d: f32) -> [u8; 110] {
        let mut block = [0u8; 110];
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (s >> 16) as u8
        };
        for j in 0..16usize {
            let l = scales[j];
            if j < 8 {
                block[96 + j] = l & 0xF;
            } else {
                block[96 + j - 8] |= (l & 0xF) << 4;
            }
            block[96 + 8 + (j % 4)] |= ((l >> 4) & 3) << (2 * (j / 4));
        }
        for b in block.iter_mut().take(96) {
            *b = next();
        }
        block[108..110].copy_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
        block
    }

    /// The Q3_K x Q8_0 dot must agree with dequantizing the row and dotting
    /// against the dequantized activation.
    #[test]
    fn q3_k_dot_matches_dequantized_reference() {
        let scales: [u8; 16] = [
            33, 34, 35, 36, 30, 31, 32, 37, 38, 40, 28, 29, 27, 26, 25, 41,
        ];
        let b0 = build_q3_k_block(0x1234_5678, &scales, 0.03125);
        let b1 = build_q3_k_block(0x9abc_def0, &scales, 0.0625);
        let mut w = Vec::new();
        w.extend_from_slice(&b0);
        w.extend_from_slice(&b1);
        let n = 512;
        let mut row = vec![0.0f32; n];
        dequantize_q3_k(&w, &mut row);

        // Activation x and its Q8_0 dequantization.
        let mut s = 42u32;
        let x: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0) - 1.0
            })
            .collect();
        let mut q8 = Vec::new();
        crate::quantize_q8_0(&x, &mut q8);
        let mut x_hat = vec![0.0f32; n];
        crate::q8_0::dequantize(&q8, &mut x_hat);
        let reference: f32 = row.iter().zip(x_hat.iter()).map(|(a, b)| a * b).sum();
        let got = unsafe { dot_q3_k_q8_0_ptr(w.as_ptr(), q8.as_ptr(), n) };
        assert!(
            (got - reference).abs() <= reference.abs() * 1e-4 + 1e-3,
            "dot {got} vs reference {reference}"
        );
    }

    /// The AVX2 Q3_K kernel agrees with the scalar reference to f32 rounding.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn q3_k_avx2_matches_scalar() {
        if !q3_k_avx2_available() {
            return;
        }
        let scales: [u8; 16] = [
            33, 34, 35, 36, 30, 31, 32, 37, 38, 40, 28, 29, 27, 26, 25, 41,
        ];
        let mut w = Vec::new();
        for bi in 0..3u32 {
            let block = build_q3_k_block(
                0x1234_5678 ^ bi.wrapping_mul(2_654_435_761),
                &scales,
                0.03125 * (bi as f32 + 1.0),
            );
            w.extend_from_slice(&block);
        }
        let n = 768;
        let mut s = 99u32;
        let x: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((s >> 8) as f32 / 8_388_608.0) - 1.0
            })
            .collect();
        let mut q8 = Vec::new();
        crate::quantize_q8_0(&x, &mut q8);
        let vector = unsafe { dot_q3_k_q8_0_avx2(w.as_ptr(), q8.as_ptr(), n) };
        let scalar = unsafe { dot_q3_k_q8_0_ptr_scalar(w.as_ptr(), q8.as_ptr(), n) };
        assert!(
            (vector - scalar).abs() <= scalar.abs() * 1e-5 + 1e-4,
            "{vector} vs {scalar}"
        );
    }
}
