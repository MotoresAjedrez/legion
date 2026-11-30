//! Evaluación NNUE con SCReLU, acumulador incremental de 512 neuronas por
//! perspectiva, cubetas de rey y cabeza de salida WDL.
use crate::board::{Board, BoardState};
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
use core::arch::x86_64::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;

pub const H: usize = 512;
pub const NK: usize = 8;
const QA: i32 = 255;
const QB: i32 = 64;
const SCALE: i32 = 176;

pub const KING_BUCKETS: [u8; 64] = [
    0, 1, 2, 3, 3, 2, 1, 0,
    4, 4, 5, 5, 5, 5, 4, 4,
    6, 6, 6, 6, 6, 6, 6, 6,
    6, 6, 6, 6, 6, 6, 6, 6,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7,
];

#[repr(C, align(64))]
pub struct Net {
    pub fw: [[[i16; H]; 768]; NK],
    pub fb: [i16; H],
    pub ow: [[[i16; 2 * H]; 3]; NB],
    pub ob: [[i32; 3]; NB],
    pub ow_i8: [[[i8; 2 * H]; 3]; NB],
}

/// Cubetas de salida por nº de piezas (si la red trae 1, se replica).
pub const NB: usize = 8;

static NET_BYTES: &[u8] = include_bytes!("../net/nn.legion512wrld");
static mut NET: Net = Net {
    fw: [[[0; H]; 768]; NK],
    fb: [0; H],
    ow: [[[0; 2 * H]; 3]; NB],
    ob: [[0; 3]; NB],
    ow_i8: [[[0; 2 * H]; 3]; NB],
};
static INIT: Once = Once::new();
static ENABLED: AtomicBool = AtomicBool::new(cfg!(not(test)));

/// Red * escala de tablas de endgame (lo que usa eval::evaluate cuando la red está activa).
#[inline]
pub fn evaluate_scaled(b: &Board) -> i32 {
    evaluate_acc_scaled(&b.acc, &b.state)
}

#[inline]
pub fn evaluate_acc_scaled(acc: &[[i16; H]; 2], b: &BoardState) -> i32 {
    let v = evaluate_acc(acc, b.side, b.all_occ());
    let sc = crate::endgame::draw_scale(b);
    if sc == 64 {
        v
    } else {
        v * sc / 64
    }
}

pub fn init() {
    INIT.call_once(|| unsafe {
        let net = &mut *std::ptr::addr_of_mut!(NET);
        let b = NET_BYTES;
        let u32at = |i: usize| u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize;
        // formatos: 0x4C47494F (H), 0x4C473242 (H, NB), 0x4C47334B (H, NB, NK), 0x4C473457 (H, NB, NK, NOUT)
        let magic = u32at(0);
        let (h, nb, nk, nout, mut p) = if magic == 0x4C47_3457 {
            (u32at(4), u32at(8), u32at(12), u32at(16), 20)
        } else if magic == 0x4C47_334B {
            (u32at(4), u32at(8), u32at(12), 1, 16)
        } else if magic == 0x4C47_3242 {
            (u32at(4), u32at(8), 1, 1, 12)
        } else {
            (u32at(4), 1, 1, 1, 8)
        };
        assert!(h == H && (nb == 1 || nb == NB) && (nk == 1 || nk == NK) && (nout == 1 || nout == 3), "red incompatible");
        assert!(b.len() == p + nk * 768 * H * 2 + H * 2 + nb * nout * (2 * H * 2 + 4), "red de tamaño inesperado");
        let mut rd = || {
            let v = i16::from_le_bytes([b[p], b[p + 1]]);
            p += 2;
            v
        };
        for kb in 0..nk {
            for f in 0..768 {
                for i in 0..H {
                    net.fw[kb][f][i] = rd();
                }
            }
        }
        for kb in nk..NK {
            net.fw[kb] = net.fw[0];
        }
        for i in 0..H {
            net.fb[i] = rd();
        }
        if nout == 3 {
            for k in 0..nb {
                for o in 0..3 {
                    for i in 0..2 * H {
                        net.ow[k][o][i] = rd();
                    }
                }
            }
            for k in 0..nb {
                for o in 0..3 {
                    net.ob[k][o] = i32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
                    p += 4;
                }
            }
        } else {
            for k in 0..nb {
                for i in 0..2 * H {
                    net.ow[k][0][i] = rd();
                    net.ow[k][1][i] = 0;
                    net.ow[k][2][i] = 0;
                }
            }
            for k in 0..nb {
                net.ob[k][0] = i32::from_le_bytes([b[p], b[p + 1], b[p + 2], b[p + 3]]);
                net.ob[k][1] = 0;
                net.ob[k][2] = 0;
                p += 4;
            }
        }
        for k in nb..NB {
            net.ow[k] = net.ow[0];
            net.ob[k] = net.ob[0];
        }
        // screlu_dot (NEON) multiplica clamp(a,0,255) * w en i16: exige |w| <= 127
        assert!(net.ow.iter().all(|b| b.iter().all(|r| r.iter().all(|&w| (-127..=127).contains(&w)))), "red: peso de salida fuera de [-127,127] (desbordaria la SCReLU NEON)");
        for k in 0..NB {
            for o in 0..3 {
                for i in 0..2 * H {
                    net.ow_i8[k][o][i] = net.ow[k][o][i] as i8;
                }
            }
        }
        // el acumulador i16 suma como mucho 32 columnas + sesgo: comprobar peor caso real por cubeta y neurona
        let mut worst_acc = 0i32;
        let mut pos_vals = [0i32; 768];
        let mut neg_vals = [0i32; 768];
        for kb in 0..nk {
            for i in 0..H {
                for f in 0..768 {
                    let v = net.fw[kb][f][i] as i32;
                    pos_vals[f] = v.max(0);
                    neg_vals[f] = (-v).max(0);
                }
                pos_vals.select_nth_unstable_by(31, |a, b| b.cmp(a));
                neg_vals.select_nth_unstable_by(31, |a, b| b.cmp(a));
                let b_i = net.fb[i] as i32;
                let hi = pos_vals[..32].iter().sum::<i32>() + b_i;
                let lo = -(neg_vals[..32].iter().sum::<i32>()) + b_i;
                worst_acc = worst_acc.max(hi.abs()).max(lo.abs());
            }
        }
        assert!(worst_acc < 32768, "red: peor caso del acumulador i16 desborda ({worst_acc})");
    });
}

#[inline(always)]
fn net() -> &'static Net {
    unsafe { &*std::ptr::addr_of!(NET) }
}

pub fn set_enabled(on: bool) {
    ENABLED.store(on, Ordering::Relaxed);
}
#[inline(always)]
pub fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// Sesgo inicial del acumulador (tablero vacío).
#[inline]
pub fn bias() -> [[i16; H]; 2] {
    init();
    [net().fb, net().fb]
}

#[inline(always)]
pub fn king_bucket_hm(b: &BoardState, persp: usize) -> u8 {
    let ok = b.king_sq(persp) ^ (persp * 56);
    let kb = KING_BUCKETS[ok];
    let hm = ((ok >> 2) & 1) as u8;
    (kb << 1) | hm
}

#[inline(always)]
fn feat_kb(persp: usize, hm_xor: usize, c: usize, p: usize, sq: usize) -> usize {
    ((c ^ persp) * 384) + p * 64 + ((sq ^ (persp * 56)) ^ hm_xor)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn load_i16(ptr: *const i16, offset: usize) -> __m256i {
    _mm256_loadu_si256(ptr.add(offset).cast())
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn store_i16(ptr: *mut i16, offset: usize, value: __m256i) {
    _mm256_storeu_si256(ptr.add(offset).cast(), value);
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn add_vec(a: &mut [i16; H], w: &[i16; H]) {
    let dst = a.as_mut_ptr();
    unsafe {
        for i in (0..H).step_by(16) {
            let sum = _mm256_add_epi16(load_i16(dst, i), load_i16(w.as_ptr(), i));
            store_i16(dst, i, sum);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn sub_vec(a: &mut [i16; H], w: &[i16; H]) {
    let dst = a.as_mut_ptr();
    unsafe {
        for i in (0..H).step_by(16) {
            let diff = _mm256_sub_epi16(load_i16(dst, i), load_i16(w.as_ptr(), i));
            store_i16(dst, i, diff);
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn add_vec(a: &mut [i16; H], w: &[i16; H]) {
    for i in 0..H {
        a[i] = a[i].wrapping_add(w[i]);
    }
}

#[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn sub_vec(a: &mut [i16; H], w: &[i16; H]) {
    for i in 0..H {
        a[i] = a[i].wrapping_sub(w[i]);
    }
}

/// Acumulador recalculado desde cero para una perspectiva.
pub fn refresh_persp(b: &BoardState, persp: usize) -> [i16; H] {
    init();
    let n = net();
    let kh = king_bucket_hm(b, persp);
    let kb = (kh >> 1) as usize;
    let hm_xor = ((kh & 1) as usize) * 7;
    let mut a = n.fb;
    for c in 0..2 {
        for p in 0..6 {
            let mut bb = b.pieces[c][p];
            while bb != 0 {
                let sq = bb.trailing_zeros() as usize;
                bb &= bb - 1;
                add_vec(&mut a, &n.fw[kb][feat_kb(persp, hm_xor, c, p, sq)]);
            }
        }
    }
    a
}

/// Acumulador recalculado desde cero (para tests y raíz).
pub fn refresh(b: &Board) -> [[i16; H]; 2] {
    refresh_state(&b.state)
}

pub fn refresh_state(b: &BoardState) -> [[i16; H]; 2] {
    [refresh_persp(b, 0), refresh_persp(b, 1)]
}

#[derive(Clone)]
struct FinnyEntry {
    acc: [i16; H],
    pieces: [[u64; 6]; 2],
}

/// Caché de acumuladores por (perspectiva, espejo horizontal, cubeta de rey).
/// Cuando el rey cambia de cubeta o cruza de flanco, solo aplica el diff de piezas.
#[derive(Clone)]
pub struct FinnyTable {
    entries: [[[FinnyEntry; NK]; 2]; 2],
}

impl FinnyTable {
    pub fn new() -> Box<FinnyTable> {
        init();
        let fb = net().fb;
        let empty = FinnyEntry { acc: fb, pieces: [[0; 6]; 2] };
        Box::new(FinnyTable {
            entries: std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| empty.clone()))
            }),
        })
    }

    #[inline(never)]
    pub fn refresh_persp(&mut self, b: &BoardState, persp: usize, dst: &mut [i16; H]) {
        let n = net();
        let kh = king_bucket_hm(b, persp);
        let kb = (kh >> 1) as usize;
        let hm_idx = (kh & 1) as usize;
        let hm_xor = hm_idx * 7;
        let entry = &mut self.entries[persp][hm_idx][kb];
        let fw_kb = &n.fw[kb];
        let mut adds = [core::ptr::null::<i16>(); 32];
        let mut subs = [core::ptr::null::<i16>(); 32];
        let mut na = 0usize;
        let mut nr = 0usize;
        for c in 0..2 {
            for p in 0..6 {
                let cur = b.pieces[c][p];
                let prev = entry.pieces[c][p];
                if cur == prev {
                    continue;
                }
                let mut added = cur & !prev;
                while added != 0 {
                    let sq = added.trailing_zeros() as usize;
                    added &= added - 1;
                    adds[na] = fw_kb[feat_kb(persp, hm_xor, c, p, sq)].as_ptr();
                    na += 1;
                }
                let mut removed = prev & !cur;
                while removed != 0 {
                    let sq = removed.trailing_zeros() as usize;
                    removed &= removed - 1;
                    subs[nr] = fw_kb[feat_kb(persp, hm_xor, c, p, sq)].as_ptr();
                    nr += 1;
                }
                entry.pieces[c][p] = cur;
            }
        }
        if na == 0 && nr == 0 {
            *dst = entry.acc;
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use core::arch::aarch64::*;
            let ep = entry.acc.as_mut_ptr();
            let dp = dst.as_mut_ptr();
            let mut i = 0usize;
            while i < H {
                let mut a0 = vld1q_s16(ep.add(i));
                let mut a1 = vld1q_s16(ep.add(i + 8));
                let mut a2 = vld1q_s16(ep.add(i + 16));
                let mut a3 = vld1q_s16(ep.add(i + 24));
                for &p in &adds[..na] {
                    a0 = vaddq_s16(a0, vld1q_s16(p.add(i)));
                    a1 = vaddq_s16(a1, vld1q_s16(p.add(i + 8)));
                    a2 = vaddq_s16(a2, vld1q_s16(p.add(i + 16)));
                    a3 = vaddq_s16(a3, vld1q_s16(p.add(i + 24)));
                }
                for &p in &subs[..nr] {
                    a0 = vsubq_s16(a0, vld1q_s16(p.add(i)));
                    a1 = vsubq_s16(a1, vld1q_s16(p.add(i + 8)));
                    a2 = vsubq_s16(a2, vld1q_s16(p.add(i + 16)));
                    a3 = vsubq_s16(a3, vld1q_s16(p.add(i + 24)));
                }
                vst1q_s16(ep.add(i), a0);
                vst1q_s16(ep.add(i + 8), a1);
                vst1q_s16(ep.add(i + 16), a2);
                vst1q_s16(ep.add(i + 24), a3);
                vst1q_s16(dp.add(i), a0);
                vst1q_s16(dp.add(i + 8), a1);
                vst1q_s16(dp.add(i + 16), a2);
                vst1q_s16(dp.add(i + 24), a3);
                i += 32;
            }
        }
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        unsafe {
            if na == 0 && nr == 1 {
                sub_vec(&mut entry.acc, &*subs[0].cast::<[i16; H]>());
                *dst = entry.acc;
                return;
            }

            let ep = entry.acc.as_mut_ptr();
            let dp = dst.as_mut_ptr();
            for i in (0..H).step_by(64) {
                let offsets = [i, i + 16, i + 32, i + 48];
                let mut lanes = offsets.map(|offset| load_i16(ep, offset));
                for &p in &adds[..na] {
                    for (lane, offset) in lanes.iter_mut().zip(offsets) {
                        *lane = _mm256_add_epi16(*lane, load_i16(p, offset));
                    }
                }
                for &p in &subs[..nr] {
                    for (lane, offset) in lanes.iter_mut().zip(offsets) {
                        *lane = _mm256_sub_epi16(*lane, load_i16(p, offset));
                    }
                }
                for (lane, offset) in lanes.into_iter().zip(offsets) {
                    store_i16(ep, offset, lane);
                    store_i16(dp, offset, lane);
                }
            }
        }
        #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
        {
            for &p in &adds[..na] {
                unsafe { add_vec(&mut entry.acc, &*(p as *const [i16; H])); }
            }
            for &p in &subs[..nr] {
                unsafe { sub_vec(&mut entry.acc, &*(p as *const [i16; H])); }
            }
            *dst = entry.acc;
        }
    }
}

/// Evaluación de la red en centipeones, desde el punto de vista del que mueve.
#[inline]
pub fn evaluate(b: &Board) -> i32 {
    evaluate_acc(&b.acc, b.side, b.all_occ())
}

#[inline]
pub fn evaluate_acc(acc: &[[i16; H]; 2], side: usize, all_occ: u64) -> i32 {
    let n = net();
    let us = &acc[side];
    let them = &acc[side ^ 1];
    let bk = ((all_occ.count_ones() as usize).saturating_sub(2) / 4).min(NB - 1);
    let sw = screlu_pair(us, them, &n.ow_i8[bk][0], &n.ow[bk][0]);
    let sl = screlu_pair(us, them, &n.ow_i8[bk][2], &n.ow[bk][2]);
    let sum = sw - sl;
    let ob = n.ob[bk][0] - n.ob[bk][2];
    ((sum / QA + ob) as i64 * SCALE as i64 / (QA * QB) as i64) as i32
}

/// WDL nativo de la red (en milésimas: W, D, L desde el punto de vista del que mueve).
pub fn evaluate_wdl(b: &Board, search_cp: Option<i32>) -> (i32, i32, i32) {
    let n = net();
    let us = &b.acc[b.side];
    let them = &b.acc[b.side ^ 1];
    let bk = ((b.all_occ().count_ones() as usize).saturating_sub(2) / 4).min(NB - 1);
    let mut z = [0.0f64; 3];
    for o in 0..3 {
        let s = screlu_pair(us, them, &n.ow_i8[bk][o], &n.ow[bk][o]);
        z[o] = (s as f64 / QA as f64 + n.ob[bk][o] as f64) / (QA * QB) as f64;
    }
    if let Some(cp) = search_cp {
        if cp >= 31000 {
            return (1000, 0, 0);
        }
        if cp <= -31000 {
            return (0, 0, 1000);
        }
        let target_diff = cp as f64 / SCALE as f64;
        let cur_diff = z[0] - z[2];
        let delta = 0.5 * (target_diff - cur_diff);
        z[0] += delta;
        z[2] -= delta;
    }
    let m = z[0].max(z[1]).max(z[2]);
    let ew = (z[0] - m).exp();
    let ed = (z[1] - m).exp();
    let el = (z[2] - m).exp();
    let tot = ew + ed + el;
    let w = ((ew / tot) * 1000.0).round() as i32;
    let d = ((ed / tot) * 1000.0).round() as i32;
    let w = w.clamp(0, 1000);
    let d = d.clamp(0, 1000 - w);
    let l = (1000 - w - d).max(0);
    (w, d, l)
}

/// sum_i clamp(a_i, 0, 255)^2 * w_i  (|w_i| <= 127 por construcción del entrenador)
#[cfg(all(target_arch = "aarch64", target_feature = "i8mm"))]
#[inline(always)]
unsafe fn usdot_s32(
    mut acc: core::arch::aarch64::int32x4_t,
    a: core::arch::aarch64::uint8x16_t,
    b: core::arch::aarch64::int8x16_t,
) -> core::arch::aarch64::int32x4_t {
    core::arch::asm!(
        "usdot {acc:v}.4s, {a:v}.16b, {b:v}.16b",
        acc = inout(vreg) acc,
        a = in(vreg) a,
        b = in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    acc
}

/// sum_i clamp(a_i, 0, 255)^2 * w_i  (|w_i| <= 127 por construcción del entrenador)
#[cfg(all(target_arch = "aarch64", target_feature = "i8mm"))]
#[inline(always)]
fn screlu_pair(us: &[i16; H], them: &[i16; H], ow_i8: &[i8; 2 * H], _ow: &[i16; 2 * H]) -> i32 {
    use core::arch::aarch64::*;
    debug_assert!(H % 32 == 0);
    unsafe {
        let zero = vdupq_n_s16(0);
        let qa = vdupq_n_s16(QA as i16);
        let mut lo_acc0 = vdupq_n_s32(0);
        let mut hi_acc0 = vdupq_n_s32(0);
        let mut lo_acc1 = vdupq_n_s32(0);
        let mut hi_acc1 = vdupq_n_s32(0);
        let pw = ow_i8.as_ptr();

        let mut run = |pa: *const i16, pw_base: *const i8| {
            let mut i = 0usize;
            while i < H {
                let a0 = vminq_s16(vmaxq_s16(vld1q_s16(pa.add(i)), zero), qa);
                let a1 = vminq_s16(vmaxq_s16(vld1q_s16(pa.add(i + 8)), zero), qa);
                let a2 = vminq_s16(vmaxq_s16(vld1q_s16(pa.add(i + 16)), zero), qa);
                let a3 = vminq_s16(vmaxq_s16(vld1q_s16(pa.add(i + 24)), zero), qa);

                let sq0 = vreinterpretq_u8_s16(vmulq_s16(a0, a0));
                let sq1 = vreinterpretq_u8_s16(vmulq_s16(a1, a1));
                let sq2 = vreinterpretq_u8_s16(vmulq_s16(a2, a2));
                let sq3 = vreinterpretq_u8_s16(vmulq_s16(a3, a3));

                let lo0 = vuzp1q_u8(sq0, sq1);
                let hi0 = vuzp2q_u8(sq0, sq1);
                let lo1 = vuzp1q_u8(sq2, sq3);
                let hi1 = vuzp2q_u8(sq2, sq3);

                let w0 = vld1q_s8(pw_base.add(i));
                let w1 = vld1q_s8(pw_base.add(i + 16));

                lo_acc0 = usdot_s32(lo_acc0, lo0, w0);
                hi_acc0 = usdot_s32(hi_acc0, hi0, w0);
                lo_acc1 = usdot_s32(lo_acc1, lo1, w1);
                hi_acc1 = usdot_s32(hi_acc1, hi1, w1);
                i += 32;
            }
        };
        run(us.as_ptr(), pw);
        run(them.as_ptr(), pw.add(H));

        let lo_sum = vaddvq_s32(vaddq_s32(lo_acc0, lo_acc1)) as i64;
        let hi_sum = vaddvq_s32(vaddq_s32(hi_acc0, hi_acc1)) as i64;
        ((hi_sum << 8) + lo_sum) as i32
    }
}

#[cfg(all(target_arch = "aarch64", not(target_feature = "i8mm")))]
#[inline(always)]
fn screlu_pair(us: &[i16; H], them: &[i16; H], _ow_i8: &[i8; 2 * H], ow: &[i16; 2 * H]) -> i32 {
    use core::arch::aarch64::*;
    debug_assert!(H % 16 == 0);
    unsafe {
        let zero = vdupq_n_s16(0);
        let qa = vdupq_n_s16(QA as i16);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let pw = ow.as_ptr();
        for (pa, pw_base) in [(us.as_ptr(), pw), (them.as_ptr(), pw.add(H))] {
            let mut i = 0;
            while i < H {
                let a0 = vminq_s16(vmaxq_s16(vld1q_s16(pa.add(i)), zero), qa);
                let a1 = vminq_s16(vmaxq_s16(vld1q_s16(pa.add(i + 8)), zero), qa);
                let t0 = vmulq_s16(a0, vld1q_s16(pw_base.add(i)));
                let t1 = vmulq_s16(a1, vld1q_s16(pw_base.add(i + 8)));
                s0 = vmlal_s16(s0, vget_low_s16(t0), vget_low_s16(a0));
                s1 = vmlal_high_s16(s1, t0, a0);
                s2 = vmlal_s16(s2, vget_low_s16(t1), vget_low_s16(a1));
                s3 = vmlal_high_s16(s3, t1, a1);
                i += 16;
            }
        }
        vaddvq_s32(vaddq_s32(vaddq_s32(s0, s1), vaddq_s32(s2, s3)))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn screlu_pair(us: &[i16; H], them: &[i16; H], _ow_i8: &[i8; 2 * H], ow: &[i16; 2 * H]) -> i32 {
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut sum0 = zero;
        let mut sum1 = zero;
        let weights = ow.as_ptr();
        for (acc, w) in [(us.as_ptr(), weights), (them.as_ptr(), weights.add(H))] {
            for i in (0..H).step_by(32) {
                let a0 = _mm256_min_epi16(_mm256_max_epi16(load_i16(acc, i), zero), qa);
                let a1 = _mm256_min_epi16(_mm256_max_epi16(load_i16(acc, i + 16), zero), qa);
                // init verifica |w| <= 127, así que 255 * w cabe en i16.
                let t0 = _mm256_mullo_epi16(a0, load_i16(w, i));
                let t1 = _mm256_mullo_epi16(a1, load_i16(w, i + 16));
                sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(a0, t0));
                sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(a1, t1));
            }
        }
        let sum = _mm256_add_epi32(sum0, sum1);
        let halves = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
        let pairs = _mm_add_epi32(halves, _mm_srli_si128::<8>(halves));
        _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128::<4>(pairs)))
    }
}

#[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
#[inline(always)]
fn screlu_pair(us: &[i16; H], them: &[i16; H], _ow_i8: &[i8; 2 * H], ow: &[i16; 2 * H]) -> i32 {
    let mut sum = 0i32;
    for i in 0..H {
        let a = (us[i] as i32).clamp(0, QA);
        sum += a * a * ow[i] as i32;
    }
    for i in 0..H {
        let a = (them[i] as i32).clamp(0, QA);
        sum += a * a * ow[H + i] as i32;
    }
    sum
}

/// Cambios de piezas de una jugada, para aplicarlos al acumulador en UNA sola pasada.
/// id = color*384 + pieza*64 + casilla (perspectiva blanca).
#[derive(Clone, Copy, Default)]
pub struct Delta {
    adds: [u16; 2],
    subs: [u16; 2],
    na: u8,
    ns: u8,
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn apply_persp_1_1(src: *const i16, dst: *mut i16, w1: *const i16, s1: *const i16) {
    use core::arch::aarch64::*;
    let mut i = 0;
    while i < H {
        let r0 = vsubq_s16(vaddq_s16(vld1q_s16(src.add(i)), vld1q_s16(w1.add(i))), vld1q_s16(s1.add(i)));
        let r1 = vsubq_s16(vaddq_s16(vld1q_s16(src.add(i + 8)), vld1q_s16(w1.add(i + 8))), vld1q_s16(s1.add(i + 8)));
        let r2 = vsubq_s16(vaddq_s16(vld1q_s16(src.add(i + 16)), vld1q_s16(w1.add(i + 16))), vld1q_s16(s1.add(i + 16)));
        let r3 = vsubq_s16(vaddq_s16(vld1q_s16(src.add(i + 24)), vld1q_s16(w1.add(i + 24))), vld1q_s16(s1.add(i + 24)));
        vst1q_s16(dst.add(i), r0);
        vst1q_s16(dst.add(i + 8), r1);
        vst1q_s16(dst.add(i + 16), r2);
        vst1q_s16(dst.add(i + 24), r3);
        i += 32;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn apply_persp_1_2(src: *const i16, dst: *mut i16, w1: *const i16, s1: *const i16, s2: *const i16) {
    use core::arch::aarch64::*;
    let mut i = 0;
    while i < H {
        let r0 = vsubq_s16(vsubq_s16(vaddq_s16(vld1q_s16(src.add(i)), vld1q_s16(w1.add(i))), vld1q_s16(s1.add(i))), vld1q_s16(s2.add(i)));
        let r1 = vsubq_s16(vsubq_s16(vaddq_s16(vld1q_s16(src.add(i + 8)), vld1q_s16(w1.add(i + 8))), vld1q_s16(s1.add(i + 8))), vld1q_s16(s2.add(i + 8)));
        let r2 = vsubq_s16(vsubq_s16(vaddq_s16(vld1q_s16(src.add(i + 16)), vld1q_s16(w1.add(i + 16))), vld1q_s16(s1.add(i + 16))), vld1q_s16(s2.add(i + 16)));
        let r3 = vsubq_s16(vsubq_s16(vaddq_s16(vld1q_s16(src.add(i + 24)), vld1q_s16(w1.add(i + 24))), vld1q_s16(s1.add(i + 24))), vld1q_s16(s2.add(i + 24)));
        vst1q_s16(dst.add(i), r0);
        vst1q_s16(dst.add(i + 8), r1);
        vst1q_s16(dst.add(i + 16), r2);
        vst1q_s16(dst.add(i + 24), r3);
        i += 32;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn apply_persp_2_2(src: *const i16, dst: *mut i16, w1: *const i16, w2: *const i16, s1: *const i16, s2: *const i16) {
    use core::arch::aarch64::*;
    let mut i = 0;
    while i < H {
        let r0 = vsubq_s16(vsubq_s16(vaddq_s16(vaddq_s16(vld1q_s16(src.add(i)), vld1q_s16(w1.add(i))), vld1q_s16(w2.add(i))), vld1q_s16(s1.add(i))), vld1q_s16(s2.add(i)));
        let r1 = vsubq_s16(vsubq_s16(vaddq_s16(vaddq_s16(vld1q_s16(src.add(i + 8)), vld1q_s16(w1.add(i + 8))), vld1q_s16(w2.add(i + 8))), vld1q_s16(s1.add(i + 8))), vld1q_s16(s2.add(i + 8)));
        let r2 = vsubq_s16(vsubq_s16(vaddq_s16(vaddq_s16(vld1q_s16(src.add(i + 16)), vld1q_s16(w1.add(i + 16))), vld1q_s16(w2.add(i + 16))), vld1q_s16(s1.add(i + 16))), vld1q_s16(s2.add(i + 16)));
        let r3 = vsubq_s16(vsubq_s16(vaddq_s16(vaddq_s16(vld1q_s16(src.add(i + 24)), vld1q_s16(w1.add(i + 24))), vld1q_s16(w2.add(i + 24))), vld1q_s16(s1.add(i + 24))), vld1q_s16(s2.add(i + 24)));
        vst1q_s16(dst.add(i), r0);
        vst1q_s16(dst.add(i + 8), r1);
        vst1q_s16(dst.add(i + 16), r2);
        vst1q_s16(dst.add(i + 24), r3);
        i += 32;
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn apply_persp_1_1(src: *const i16, dst: *mut i16, w1: *const i16, s1: *const i16) {
    for i in (0..H).step_by(16) {
        let a = _mm256_add_epi16(load_i16(src, i), load_i16(w1, i));
        let a = _mm256_sub_epi16(a, load_i16(s1, i));
        store_i16(dst, i, a);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn apply_persp_1_2(src: *const i16, dst: *mut i16, w1: *const i16, s1: *const i16, s2: *const i16) {
    for i in (0..H).step_by(16) {
        let a = _mm256_add_epi16(load_i16(src, i), load_i16(w1, i));
        let a = _mm256_sub_epi16(a, load_i16(s1, i));
        let a = _mm256_sub_epi16(a, load_i16(s2, i));
        store_i16(dst, i, a);
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
unsafe fn apply_persp_2_2(src: *const i16, dst: *mut i16, w1: *const i16, w2: *const i16, s1: *const i16, s2: *const i16) {
    for i in (0..H).step_by(16) {
        let a = _mm256_add_epi16(load_i16(src, i), load_i16(w1, i));
        let a = _mm256_add_epi16(a, load_i16(w2, i));
        let a = _mm256_sub_epi16(a, load_i16(s1, i));
        let a = _mm256_sub_epi16(a, load_i16(s2, i));
        store_i16(dst, i, a);
    }
}

impl Delta {
    #[inline(always)]
    pub const fn new() -> Delta {
        Delta { adds: [0; 2], subs: [0; 2], na: 0, ns: 0 }
    }
    #[inline(always)]
    pub fn add(&mut self, c: usize, p: usize, sq: usize) {
        self.adds[(self.na & 1) as usize] = (c * 384 + p * 64 + sq) as u16;
        self.na += 1;
    }
    #[inline(always)]
    pub fn sub(&mut self, c: usize, p: usize, sq: usize) {
        self.subs[(self.ns & 1) as usize] = (c * 384 + p * 64 + sq) as u16;
        self.ns += 1;
    }

    #[inline(always)]
    pub fn apply_persp(&self, a: &mut [i16; H], persp: usize, kb: usize, hm_xor: usize) {
        let fw_kb = &net().fw[kb];
        let f = |id: u16| -> &[i16; H] {
            let id = id as usize;
            let idx = if persp == 0 { id ^ hm_xor } else { (if id >= 384 { id - 384 } else { id + 384 }) ^ 56 ^ hm_xor };
            &fw_kb[idx]
        };
        #[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2")))]
        unsafe {
            let ptr = a.as_mut_ptr();
            match (self.na, self.ns) {
                (1, 1) => apply_persp_1_1(ptr, ptr, f(self.adds[0]).as_ptr(), f(self.subs[0]).as_ptr()),
                (1, 2) => apply_persp_1_2(ptr, ptr, f(self.adds[0]).as_ptr(), f(self.subs[0]).as_ptr(), f(self.subs[1]).as_ptr()),
                (2, 2) => apply_persp_2_2(ptr, ptr, f(self.adds[0]).as_ptr(), f(self.adds[1]).as_ptr(), f(self.subs[0]).as_ptr(), f(self.subs[1]).as_ptr()),
                _ => unreachable!(),
            }
        }
        #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
        match (self.na, self.ns) {
            (1, 1) => {
                let (w1, s1) = (f(self.adds[0]), f(self.subs[0]));
                for i in 0..H {
                    a[i] = a[i].wrapping_add(w1[i]).wrapping_sub(s1[i]);
                }
            }
            (1, 2) => {
                let (w1, s1, s2) = (f(self.adds[0]), f(self.subs[0]), f(self.subs[1]));
                for i in 0..H {
                    a[i] = a[i].wrapping_add(w1[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
                }
            }
            (2, 2) => {
                let (w1, w2, s1, s2) = (f(self.adds[0]), f(self.adds[1]), f(self.subs[0]), f(self.subs[1]));
                for i in 0..H {
                    a[i] = a[i].wrapping_add(w1[i]).wrapping_add(w2[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
                }
            }
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    pub fn apply_persp_from(&self, persp: usize, kb: usize, hm_xor: usize, sa: &[i16; H], da: &mut [i16; H]) {
        let fw_kb = &net().fw[kb];
        let f = |id: u16| -> &[i16; H] {
            let id = id as usize;
            let idx = if persp == 0 { id ^ hm_xor } else { (if id >= 384 { id - 384 } else { id + 384 }) ^ 56 ^ hm_xor };
            &fw_kb[idx]
        };
        #[cfg(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2")))]
        unsafe {
            match (self.na, self.ns) {
                (1, 1) => apply_persp_1_1(sa.as_ptr(), da.as_mut_ptr(), f(self.adds[0]).as_ptr(), f(self.subs[0]).as_ptr()),
                (1, 2) => apply_persp_1_2(sa.as_ptr(), da.as_mut_ptr(), f(self.adds[0]).as_ptr(), f(self.subs[0]).as_ptr(), f(self.subs[1]).as_ptr()),
                (2, 2) => apply_persp_2_2(sa.as_ptr(), da.as_mut_ptr(), f(self.adds[0]).as_ptr(), f(self.adds[1]).as_ptr(), f(self.subs[0]).as_ptr(), f(self.subs[1]).as_ptr()),
                _ => unreachable!(),
            }
        }
        #[cfg(not(any(target_arch = "aarch64", all(target_arch = "x86_64", target_feature = "avx2"))))]
        match (self.na, self.ns) {
            (1, 1) => {
                let (w1, s1) = (f(self.adds[0]), f(self.subs[0]));
                for i in 0..H {
                    da[i] = sa[i].wrapping_add(w1[i]).wrapping_sub(s1[i]);
                }
            }
            (1, 2) => {
                let (w1, s1, s2) = (f(self.adds[0]), f(self.subs[0]), f(self.subs[1]));
                for i in 0..H {
                    da[i] = sa[i].wrapping_add(w1[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
                }
            }
            (2, 2) => {
                let (w1, w2, s1, s2) = (f(self.adds[0]), f(self.adds[1]), f(self.subs[0]), f(self.subs[1]));
                for i in 0..H {
                    da[i] = sa[i].wrapping_add(w1[i]).wrapping_add(w2[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]);
                }
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::movegen::{gen_legal, parse_move, Move};

    fn scalar_refresh(b: &BoardState, persp: usize) -> [i16; H] {
        let n = net();
        let kh = king_bucket_hm(b, persp);
        let mut acc = n.fb;
        for (color, pieces) in b.pieces.iter().enumerate() {
            for (piece, &squares) in pieces.iter().enumerate() {
                for sq in 0..64 {
                    if squares & (1 << sq) != 0 {
                        let feature = feat_kb(persp, usize::from(kh & 1) * 7, color, piece, sq);
                        let weights = &n.fw[usize::from(kh >> 1)][feature];
                        for (value, &weight) in acc.iter_mut().zip(weights) {
                            *value = value.wrapping_add(weight);
                        }
                    }
                }
            }
        }
        acc
    }

    fn check_position(b: &Board, finny: &mut FinnyTable) -> usize {
        let expected = std::array::from_fn(|persp| scalar_refresh(&b.state, persp));
        assert_eq!(b.acc, expected, "incremental: {}", b.to_fen());
        assert_eq!(refresh(b), expected, "refresh: {}", b.to_fen());
        for (persp, expected) in expected.iter().enumerate() {
            let mut cached = [0; H];
            finny.refresh_persp(&b.state, persp, &mut cached);
            assert_eq!(&cached, expected, "Finny: {}", b.to_fen());
        }

        let n = net();
        let bucket = ((b.all_occ().count_ones() as usize - 2) / 4).min(NB - 1);
        let us = &expected[b.side];
        let them = &expected[b.side ^ 1];
        let logits: [i64; 3] = std::array::from_fn(|head| {
            let weights = &n.ow[bucket][head];
            let sum = us.iter().chain(them).zip(weights).map(|(&a, &w)| {
                let a = i64::from(a).clamp(0, i64::from(QA));
                a * a * i64::from(w)
            }).sum::<i64>();
            assert_eq!(
                i64::from(screlu_pair(us, them, &n.ow_i8[bucket][head], weights)),
                sum,
                "cabeza {head}: {}", b.to_fen(),
            );
            sum
        });
        let diff = (logits[0] - logits[2]) / i64::from(QA)
            + i64::from(n.ob[bucket][0]) - i64::from(n.ob[bucket][2]);
        let cp = diff * i64::from(SCALE) / i64::from(QA * QB);
        assert_eq!(i64::from(evaluate(b)), cp, "evaluate: {}", b.to_fen());
        bucket
    }

    fn play(b: &mut Board, m: Move) {
        let prev = b.state;
        let mut delta = Delta::new();
        assert!(b.state.make_move_delta(m, &mut delta));
        for persp in 0..2 {
            let kh = king_bucket_hm(&b.state, persp);
            if kh == king_bucket_hm(&prev, persp) {
                let kb = usize::from(kh >> 1);
                let hm_xor = usize::from(kh & 1) * 7;
                let mut dst = [0; H];
                delta.apply_persp_from(persp, kb, hm_xor, &b.acc[persp], &mut dst);
                delta.apply_persp(&mut b.acc[persp], persp, kb, hm_xor);
                assert_eq!(dst, b.acc[persp], "apply_persp_from: {}", b.to_fen());
            } else {
                b.acc[persp] = refresh_persp(&b.state, persp);
            }
        }
    }

    #[test]
    fn x86_matches_scalar() {
        let mut finny = FinnyTable::new();
        let mut buckets = [false; NB];
        let mut rng = 0x6529_5663_e15f_b541u64;
        let mut b = Board::startpos();
        b.acc = refresh(&b);
        let mut checked = 0;
        while checked < 1024 {
            // Inicia partidas desde aperturas, medios juegos y finales.
            if checked % 128 == 0 {
                let (fen, _, _) = crate::perft::SUITE[(checked / 128) % crate::perft::SUITE.len()];
                b = Board::from_fen(fen).unwrap();
                b.acc = refresh(&b);
            }
            buckets[check_position(&b, &mut finny)] = true;
            checked += 1;
            let moves = gen_legal(&b.state);
            if moves.is_empty() {
                b = Board::startpos();
                b.acc = refresh(&b);
                continue;
            }
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            play(&mut b, moves.as_slice()[(rng % moves.as_slice().len() as u64) as usize]);
        }
        assert!(buckets.into_iter().all(|seen| seen));

        for (fen, uci) in [
            ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
            ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q"),
        ] {
            let mut b = Board::from_fen(fen).unwrap();
            b.acc = refresh(&b);
            check_position(&b, &mut finny);
            let m = parse_move(&b.state, uci).unwrap();
            play(&mut b, m);
            check_position(&b, &mut finny);
        }
    }
}
