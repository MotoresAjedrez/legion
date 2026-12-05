//! Red mini propia de Legion: (768 -> H)x2 -> 1, SCReLU, con acumulador incremental
//! guardado dentro de Board (se actualiza en put/remove; copy-make lo copia gratis).
//! Entrenada con tools/nnue/entrenar.py. Formato: u32 magia, u32 H, i16 fw[768][H], i16 fb[H], i16 ow[2H], i32 ob.
use crate::board::{Board, BoardState};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Once;

pub const H: usize = 512;
static ACTIVE_H: AtomicUsize = AtomicUsize::new(H);
static NET_GEN: AtomicUsize = AtomicUsize::new(1);
static HAS_WDL: AtomicBool = AtomicBool::new(true);

#[inline(always)]
pub fn active_h() -> usize {
    ACTIVE_H.load(Ordering::Relaxed)
}

#[inline(always)]
pub fn net_gen() -> usize {
    NET_GEN.load(Ordering::Relaxed)
}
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

static NET_BYTES: &[u8] = include_bytes!("../net/legion512nnuewrld.nnue");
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
    INIT.call_once(|| {
        if let Err(e) = unsafe { load_bytes_internal(NET_BYTES, true) } {
            panic!("{e}");
        }
    });
}

pub fn load_file(path: &str) -> Result<usize, String> {
    init();
    let trimmed = path.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("builtin") {
        return unsafe { load_bytes_internal(NET_BYTES, true) };
    }
    let bytes = std::fs::read(trimmed).map_err(|e| format!("no pude leer '{trimmed}': {e}"))?;
    unsafe { load_bytes_internal(&bytes, false) }
}

unsafe fn load_bytes_internal(b: &[u8], strict_acc: bool) -> Result<usize, String> {
    if b.len() < 20 {
        return Err("archivo NNUE demasiado corto".into());
    }
    let net = &mut *std::ptr::addr_of_mut!(NET);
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
    if !((h == 64 || h == 128 || h == 512) && (nb == 1 || nb == NB) && (nk == 1 || nk == NK) && (nout == 1 || nout == 3)) {
        return Err(format!("red incompatible (H={h}, NB={nb}, NK={nk}, NOUT={nout})"));
    }
    let expected = p + nk * 768 * h * 2 + h * 2 + nb * nout * (2 * h * 2 + 4);
    if b.len() != expected {
        return Err(format!("red de tamaño inesperado ({} != {})", b.len(), expected));
    }
    core::ptr::write_bytes(net as *mut Net, 0, 1);
    let mut rd = || {
        let v = i16::from_le_bytes([b[p], b[p + 1]]);
        p += 2;
        v
    };
    for kb in 0..nk {
        for f in 0..768 {
            for i in 0..h {
                net.fw[kb][f][i] = rd();
            }
        }
    }
    for kb in nk..NK {
        net.fw[kb] = net.fw[0];
    }
    for i in 0..h {
        net.fb[i] = rd();
    }
    if nout == 3 {
        for k in 0..nb {
            for o in 0..3 {
                for i in 0..2 * h {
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
            for i in 0..2 * h {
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
    if !net.ow.iter().all(|b| b.iter().all(|r| r.iter().all(|&w| (-127..=127).contains(&w)))) {
        return Err("red: peso de salida fuera de [-127,127]".into());
    }
    for k in 0..NB {
        for o in 0..3 {
            for i in 0..2 * h {
                net.ow_i8[k][o][i] = net.ow[k][o][i] as i8;
            }
        }
    }
    let mut worst_acc = 0i32;
    let mut pos_vals = [0i32; 768];
    let mut neg_vals = [0i32; 768];
    for kb in 0..nk {
        for i in 0..h {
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
    if worst_acc >= 32768 {
        if strict_acc {
            return Err(format!("red: peor caso del acumulador i16 desborda ({worst_acc})"));
        }
        eprintln!("info string aviso NNUE H={h}: worst_acc={worst_acc} >= 32768");
    }
    ACTIVE_H.store(h, Ordering::Relaxed);
    HAS_WDL.store(nout == 3, Ordering::Relaxed);
    NET_GEN.fetch_add(1, Ordering::Relaxed);
    Ok(h)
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

#[inline(always)]
fn add_vec(a: &mut [i16; H], w: &[i16; H], len: usize) {
    for i in 0..len {
        a[i] = a[i].wrapping_add(w[i]);
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn sub_vec(a: &mut [i16; H], w: &[i16; H], len: usize) {
    for i in 0..len {
        a[i] = a[i].wrapping_sub(w[i]);
    }
}

/// Acumulador recalculado desde cero para una perspectiva.
pub fn refresh_persp(b: &BoardState, persp: usize) -> [i16; H] {
    init();
    let n = net();
    let len = active_h();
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
                add_vec(&mut a, &n.fw[kb][feat_kb(persp, hm_xor, c, p, sq)], len);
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
    gen: usize,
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
            gen: net_gen(),
        })
    }

    #[inline(never)]
    pub fn refresh_persp(&mut self, b: &BoardState, persp: usize, dst: &mut [i16; H]) {
        let n = net();
        let g = net_gen();
        if self.gen != g {
            let empty = FinnyEntry { acc: n.fb, pieces: [[0; 6]; 2] };
            self.entries = std::array::from_fn(|_| {
                std::array::from_fn(|_| std::array::from_fn(|_| empty.clone()))
            });
            self.gen = g;
        }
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
            let len = active_h();
            let mut i = 0usize;
            while i < len {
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
        #[cfg(not(target_arch = "aarch64"))]
        {
            let len = active_h();
            for &p in &adds[..na] {
                unsafe { add_vec(&mut entry.acc, &*(p as *const [i16; H]), len); }
            }
            for &p in &subs[..nr] {
                unsafe { sub_vec(&mut entry.acc, &*(p as *const [i16; H]), len); }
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
    let wdl = HAS_WDL.load(Ordering::Relaxed);
    let sum = match active_h() {
        64 if wdl => screlu_pair_wl::<64>(us, them, &n.ow_i8[bk][0], &n.ow_i8[bk][2], &n.ow[bk][0], &n.ow[bk][2]),
        64 => screlu_pair::<64>(us, them, &n.ow_i8[bk][0], &n.ow[bk][0]),
        128 if wdl => screlu_pair_wl::<128>(us, them, &n.ow_i8[bk][0], &n.ow_i8[bk][2], &n.ow[bk][0], &n.ow[bk][2]),
        128 => screlu_pair::<128>(us, them, &n.ow_i8[bk][0], &n.ow[bk][0]),
        _ if wdl => screlu_pair_wl::<512>(us, them, &n.ow_i8[bk][0], &n.ow_i8[bk][2], &n.ow[bk][0], &n.ow[bk][2]),
        _ => screlu_pair::<512>(us, them, &n.ow_i8[bk][0], &n.ow[bk][0]),
    };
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
        let s = match active_h() {
            64 => screlu_pair::<64>(us, them, &n.ow_i8[bk][o], &n.ow[bk][o]),
            128 => screlu_pair::<128>(us, them, &n.ow_i8[bk][o], &n.ow[bk][o]),
            _ => screlu_pair::<512>(us, them, &n.ow_i8[bk][o], &n.ow[bk][o]),
        };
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
fn screlu_pair<const AH: usize>(us: &[i16; H], them: &[i16; H], ow_i8: &[i8; 2 * H], _ow: &[i16; 2 * H]) -> i32 {
    use core::arch::aarch64::*;
    debug_assert!(AH % 32 == 0);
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
            while i < AH {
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
        run(them.as_ptr(), pw.add(AH));

        let lo_sum = vaddvq_s32(vaddq_s32(lo_acc0, lo_acc1)) as i64;
        let hi_sum = vaddvq_s32(vaddq_s32(hi_acc0, hi_acc1)) as i64;
        ((hi_sum << 8) + lo_sum) as i32
    }
}

/// Pasada fusionada W - L para NativeWDL: calcula clamp(a,0,255)^2 una sola vez.
#[cfg(all(target_arch = "aarch64", target_feature = "i8mm"))]
#[inline(always)]
fn screlu_pair_wl<const AH: usize>(
    us: &[i16; H],
    them: &[i16; H],
    ow_w_i8: &[i8; 2 * H],
    ow_l_i8: &[i8; 2 * H],
    _ow_w: &[i16; 2 * H],
    _ow_l: &[i16; 2 * H],
) -> i32 {
    use core::arch::aarch64::*;
    debug_assert!(AH % 32 == 0);
    unsafe {
        let zero = vdupq_n_s16(0);
        let qa = vdupq_n_s16(QA as i16);
        let mut w_lo0 = vdupq_n_s32(0);
        let mut w_hi0 = vdupq_n_s32(0);
        let mut w_lo1 = vdupq_n_s32(0);
        let mut w_hi1 = vdupq_n_s32(0);
        let mut l_lo0 = vdupq_n_s32(0);
        let mut l_hi0 = vdupq_n_s32(0);
        let mut l_lo1 = vdupq_n_s32(0);
        let mut l_hi1 = vdupq_n_s32(0);
        let pww = ow_w_i8.as_ptr();
        let pwl = ow_l_i8.as_ptr();

        let mut run = |pa: *const i16, pw_w: *const i8, pw_l: *const i8| {
            let mut i = 0usize;
            while i < AH {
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

                let ww0 = vld1q_s8(pw_w.add(i));
                let ww1 = vld1q_s8(pw_w.add(i + 16));
                let wl0 = vld1q_s8(pw_l.add(i));
                let wl1 = vld1q_s8(pw_l.add(i + 16));

                w_lo0 = usdot_s32(w_lo0, lo0, ww0);
                w_hi0 = usdot_s32(w_hi0, hi0, ww0);
                w_lo1 = usdot_s32(w_lo1, lo1, ww1);
                w_hi1 = usdot_s32(w_hi1, hi1, ww1);

                l_lo0 = usdot_s32(l_lo0, lo0, wl0);
                l_hi0 = usdot_s32(l_hi0, hi0, wl0);
                l_lo1 = usdot_s32(l_lo1, lo1, wl1);
                l_hi1 = usdot_s32(l_hi1, hi1, wl1);
                i += 32;
            }
        };
        run(us.as_ptr(), pww, pwl);
        run(them.as_ptr(), pww.add(AH), pwl.add(AH));

        let lo_sum = vaddvq_s32(vsubq_s32(vaddq_s32(w_lo0, w_lo1), vaddq_s32(l_lo0, l_lo1))) as i64;
        let hi_sum = vaddvq_s32(vsubq_s32(vaddq_s32(w_hi0, w_hi1), vaddq_s32(l_hi0, l_hi1))) as i64;
        ((hi_sum << 8) + lo_sum) as i32
    }
}

#[cfg(all(target_arch = "aarch64", not(target_feature = "i8mm")))]
#[inline(always)]
fn screlu_pair<const AH: usize>(us: &[i16; H], them: &[i16; H], _ow_i8: &[i8; 2 * H], ow: &[i16; 2 * H]) -> i32 {
    use core::arch::aarch64::*;
    debug_assert!(AH % 16 == 0);
    unsafe {
        let zero = vdupq_n_s16(0);
        let qa = vdupq_n_s16(QA as i16);
        let mut s0 = vdupq_n_s32(0);
        let mut s1 = vdupq_n_s32(0);
        let mut s2 = vdupq_n_s32(0);
        let mut s3 = vdupq_n_s32(0);
        let pw = ow.as_ptr();
        for (pa, pw_base) in [(us.as_ptr(), pw), (them.as_ptr(), pw.add(AH))] {
            let mut i = 0;
            while i < AH {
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

#[cfg(all(target_arch = "aarch64", not(target_feature = "i8mm")))]
#[inline(always)]
fn screlu_pair_wl<const AH: usize>(
    us: &[i16; H],
    them: &[i16; H],
    _ow_w_i8: &[i8; 2 * H],
    _ow_l_i8: &[i8; 2 * H],
    ow_w: &[i16; 2 * H],
    ow_l: &[i16; 2 * H],
) -> i32 {
    screlu_pair::<AH>(us, them, _ow_w_i8, ow_w) - screlu_pair::<AH>(us, them, _ow_l_i8, ow_l)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline(always)]
fn screlu_pair<const AH: usize>(us: &[i16; H], them: &[i16; H], _ow_i8: &[i8; 2 * H], ow: &[i16; 2 * H]) -> i32 {
    use core::arch::x86_64::*;
    debug_assert!(AH % 32 == 0);
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA as i16);
        let mut acc = _mm512_setzero_si512();
        let pw = ow.as_ptr();
        for (pa, pw_base) in [(us.as_ptr(), pw), (them.as_ptr(), pw.add(AH))] {
            let mut i = 0;
            while i < AH {
                let a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(pa.add(i) as *const _), zero), qa);
                let w = _mm512_loadu_si512(pw_base.add(i) as *const _);
                acc = _mm512_add_epi32(acc, _mm512_madd_epi16(_mm512_mullo_epi16(a, w), a));
                i += 32;
            }
        }
        _mm512_reduce_add_epi32(acc)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
#[inline(always)]
fn screlu_pair_wl<const AH: usize>(
    us: &[i16; H],
    them: &[i16; H],
    _ow_w_i8: &[i8; 2 * H],
    _ow_l_i8: &[i8; 2 * H],
    ow_w: &[i16; 2 * H],
    ow_l: &[i16; 2 * H],
) -> i32 {
    use core::arch::x86_64::*;
    debug_assert!(AH % 32 == 0);
    unsafe {
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA as i16);
        let mut acc_w = _mm512_setzero_si512();
        let mut acc_l = _mm512_setzero_si512();
        let pww = ow_w.as_ptr();
        let pwl = ow_l.as_ptr();
        for (pa, bw, bl) in [(us.as_ptr(), pww, pwl), (them.as_ptr(), pww.add(AH), pwl.add(AH))] {
            let mut i = 0;
            while i < AH {
                let a = _mm512_min_epi16(_mm512_max_epi16(_mm512_loadu_si512(pa.add(i) as *const _), zero), qa);
                let ww = _mm512_loadu_si512(bw.add(i) as *const _);
                let wl = _mm512_loadu_si512(bl.add(i) as *const _);
                acc_w = _mm512_add_epi32(acc_w, _mm512_madd_epi16(_mm512_mullo_epi16(a, ww), a));
                acc_l = _mm512_add_epi32(acc_l, _mm512_madd_epi16(_mm512_mullo_epi16(a, wl), a));
                i += 32;
            }
        }
        _mm512_reduce_add_epi32(_mm512_sub_epi32(acc_w, acc_l))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
#[inline(always)]
unsafe fn hsum_epi32_avx2(v: core::arch::x86_64::__m256i) -> i32 {
    use core::arch::x86_64::*;
    let hi = _mm256_extracti128_si256(v, 1);
    let lo = _mm256_castsi256_si128(v);
    let sum128 = _mm_add_epi32(lo, hi);
    let sum64 = _mm_add_epi32(sum128, _mm_srli_si128(sum128, 8));
    let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
    _mm_cvtsi128_si32(sum32)
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
#[inline(always)]
fn screlu_pair<const AH: usize>(us: &[i16; H], them: &[i16; H], _ow_i8: &[i8; 2 * H], ow: &[i16; 2 * H]) -> i32 {
    use core::arch::x86_64::*;
    debug_assert!(AH % 16 == 0);
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut acc = _mm256_setzero_si256();
        let pw = ow.as_ptr();
        for (pa, pw_base) in [(us.as_ptr(), pw), (them.as_ptr(), pw.add(AH))] {
            let mut i = 0;
            while i < AH {
                let a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(pa.add(i) as *const _), zero), qa);
                let w = _mm256_loadu_si256(pw_base.add(i) as *const _);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_mullo_epi16(a, w), a));
                i += 16;
            }
        }
        hsum_epi32_avx2(acc)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "avx2", not(all(target_feature = "avx512f", target_feature = "avx512bw"))))]
#[inline(always)]
fn screlu_pair_wl<const AH: usize>(
    us: &[i16; H],
    them: &[i16; H],
    _ow_w_i8: &[i8; 2 * H],
    _ow_l_i8: &[i8; 2 * H],
    ow_w: &[i16; 2 * H],
    ow_l: &[i16; 2 * H],
) -> i32 {
    use core::arch::x86_64::*;
    debug_assert!(AH % 16 == 0);
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA as i16);
        let mut acc_w = _mm256_setzero_si256();
        let mut acc_l = _mm256_setzero_si256();
        let pww = ow_w.as_ptr();
        let pwl = ow_l.as_ptr();
        for (pa, bw, bl) in [(us.as_ptr(), pww, pwl), (them.as_ptr(), pww.add(AH), pwl.add(AH))] {
            let mut i = 0;
            while i < AH {
                let a = _mm256_min_epi16(_mm256_max_epi16(_mm256_loadu_si256(pa.add(i) as *const _), zero), qa);
                let ww = _mm256_loadu_si256(bw.add(i) as *const _);
                let wl = _mm256_loadu_si256(bl.add(i) as *const _);
                acc_w = _mm256_add_epi32(acc_w, _mm256_madd_epi16(_mm256_mullo_epi16(a, ww), a));
                acc_l = _mm256_add_epi32(acc_l, _mm256_madd_epi16(_mm256_mullo_epi16(a, wl), a));
                i += 16;
            }
        }
        hsum_epi32_avx2(_mm256_sub_epi32(acc_w, acc_l))
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse4.1", not(target_feature = "avx2")))]
#[inline(always)]
fn screlu_pair<const AH: usize>(us: &[i16; H], them: &[i16; H], _ow_i8: &[i8; 2 * H], ow: &[i16; 2 * H]) -> i32 {
    use core::arch::x86_64::*;
    debug_assert!(AH % 8 == 0);
    unsafe {
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA as i16);
        let mut acc = _mm_setzero_si128();
        let pw = ow.as_ptr();
        for (pa, pw_base) in [(us.as_ptr(), pw), (them.as_ptr(), pw.add(AH))] {
            let mut i = 0;
            while i < AH {
                let a = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(pa.add(i) as *const _), zero), qa);
                let w = _mm_loadu_si128(pw_base.add(i) as *const _);
                acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_mullo_epi16(a, w), a));
                i += 8;
            }
        }
        let sum64 = _mm_add_epi32(acc, _mm_srli_si128(acc, 8));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
        _mm_cvtsi128_si32(sum32)
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse4.1", not(target_feature = "avx2")))]
#[inline(always)]
fn screlu_pair_wl<const AH: usize>(
    us: &[i16; H],
    them: &[i16; H],
    _ow_w_i8: &[i8; 2 * H],
    _ow_l_i8: &[i8; 2 * H],
    ow_w: &[i16; 2 * H],
    ow_l: &[i16; 2 * H],
) -> i32 {
    use core::arch::x86_64::*;
    debug_assert!(AH % 8 == 0);
    unsafe {
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA as i16);
        let mut acc_w = _mm_setzero_si128();
        let mut acc_l = _mm_setzero_si128();
        let pww = ow_w.as_ptr();
        let pwl = ow_l.as_ptr();
        for (pa, bw, bl) in [(us.as_ptr(), pww, pwl), (them.as_ptr(), pww.add(AH), pwl.add(AH))] {
            let mut i = 0;
            while i < AH {
                let a = _mm_min_epi16(_mm_max_epi16(_mm_loadu_si128(pa.add(i) as *const _), zero), qa);
                let ww = _mm_loadu_si128(bw.add(i) as *const _);
                let wl = _mm_loadu_si128(bl.add(i) as *const _);
                acc_w = _mm_add_epi32(acc_w, _mm_madd_epi16(_mm_mullo_epi16(a, ww), a));
                acc_l = _mm_add_epi32(acc_l, _mm_madd_epi16(_mm_mullo_epi16(a, wl), a));
                i += 8;
            }
        }
        let d = _mm_sub_epi32(acc_w, acc_l);
        let sum64 = _mm_add_epi32(d, _mm_srli_si128(d, 8));
        let sum32 = _mm_add_epi32(sum64, _mm_srli_si128(sum64, 4));
        _mm_cvtsi128_si32(sum32)
    }
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", any(target_feature = "sse4.1", target_feature = "avx2", all(target_feature = "avx512f", target_feature = "avx512bw")))
)))]
#[inline(always)]
fn screlu_pair<const AH: usize>(us: &[i16; H], them: &[i16; H], _ow_i8: &[i8; 2 * H], ow: &[i16; 2 * H]) -> i32 {
    let mut sum = 0i32;
    for i in 0..AH {
        let a = (us[i] as i32).clamp(0, QA);
        sum += a * a * ow[i] as i32;
    }
    for i in 0..AH {
        let a = (them[i] as i32).clamp(0, QA);
        sum += a * a * ow[AH + i] as i32;
    }
    sum
}

#[cfg(not(any(
    target_arch = "aarch64",
    all(target_arch = "x86_64", any(target_feature = "sse4.1", target_feature = "avx2", all(target_feature = "avx512f", target_feature = "avx512bw")))
)))]
#[inline(always)]
fn screlu_pair_wl<const AH: usize>(
    us: &[i16; H],
    them: &[i16; H],
    _ow_w_i8: &[i8; 2 * H],
    _ow_l_i8: &[i8; 2 * H],
    ow_w: &[i16; 2 * H],
    ow_l: &[i16; 2 * H],
) -> i32 {
    screlu_pair::<AH>(us, them, _ow_w_i8, ow_w) - screlu_pair::<AH>(us, them, _ow_l_i8, ow_l)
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
unsafe fn apply_persp_1_1<const AH: usize>(src: *const i16, dst: *mut i16, w1: *const i16, s1: *const i16) {
    use core::arch::aarch64::*;
    let mut i = 0;
    while i < AH {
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
unsafe fn apply_persp_1_2<const AH: usize>(src: *const i16, dst: *mut i16, w1: *const i16, s1: *const i16, s2: *const i16) {
    use core::arch::aarch64::*;
    let mut i = 0;
    while i < AH {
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
unsafe fn apply_persp_2_2<const AH: usize>(src: *const i16, dst: *mut i16, w1: *const i16, w2: *const i16, s1: *const i16, s2: *const i16) {
    use core::arch::aarch64::*;
    let mut i = 0;
    while i < AH {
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
    unsafe fn apply_raw<const AH: usize>(&self, persp: usize, kb: usize, hm_xor: usize, sa: *const i16, da: *mut i16) {
        let fw_kb = &net().fw[kb];
        let f = |id: u16| -> &[i16; H] {
            let id = id as usize;
            let idx = if persp == 0 { id ^ hm_xor } else { (if id >= 384 { id - 384 } else { id + 384 }) ^ 56 ^ hm_xor };
            &fw_kb[idx]
        };
        #[cfg(target_arch = "aarch64")]
        match (self.na, self.ns) {
            (1, 1) => apply_persp_1_1::<AH>(sa, da, f(self.adds[0]).as_ptr(), f(self.subs[0]).as_ptr()),
            (1, 2) => apply_persp_1_2::<AH>(sa, da, f(self.adds[0]).as_ptr(), f(self.subs[0]).as_ptr(), f(self.subs[1]).as_ptr()),
            (2, 2) => apply_persp_2_2::<AH>(sa, da, f(self.adds[0]).as_ptr(), f(self.adds[1]).as_ptr(), f(self.subs[0]).as_ptr(), f(self.subs[1]).as_ptr()),
            _ => unreachable!(),
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let sa = core::slice::from_raw_parts(sa, AH);
            let da = core::slice::from_raw_parts_mut(da, AH);
            match (self.na, self.ns) {
                (1, 1) => {
                    let (w1, s1) = (f(self.adds[0]), f(self.subs[0]));
                    for i in 0..AH { da[i] = sa[i].wrapping_add(w1[i]).wrapping_sub(s1[i]); }
                }
                (1, 2) => {
                    let (w1, s1, s2) = (f(self.adds[0]), f(self.subs[0]), f(self.subs[1]));
                    for i in 0..AH { da[i] = sa[i].wrapping_add(w1[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]); }
                }
                (2, 2) => {
                    let (w1, w2, s1, s2) = (f(self.adds[0]), f(self.adds[1]), f(self.subs[0]), f(self.subs[1]));
                    for i in 0..AH { da[i] = sa[i].wrapping_add(w1[i]).wrapping_add(w2[i]).wrapping_sub(s1[i]).wrapping_sub(s2[i]); }
                }
                _ => unreachable!(),
            }
        }
    }

    #[inline(always)]
    pub fn apply_persp(&self, a: &mut [i16; H], persp: usize, kb: usize, hm_xor: usize) {
        let ptr = a.as_mut_ptr();
        unsafe {
            match active_h() {
                64 => self.apply_raw::<64>(persp, kb, hm_xor, ptr, ptr),
                128 => self.apply_raw::<128>(persp, kb, hm_xor, ptr, ptr),
                _ => self.apply_raw::<512>(persp, kb, hm_xor, ptr, ptr),
            }
        }
    }

    #[inline(always)]
    pub fn apply_persp_from(&self, persp: usize, kb: usize, hm_xor: usize, sa: &[i16; H], da: &mut [i16; H]) {
        unsafe {
            match active_h() {
                64 => self.apply_raw::<64>(persp, kb, hm_xor, sa.as_ptr(), da.as_mut_ptr()),
                128 => self.apply_raw::<128>(persp, kb, hm_xor, sa.as_ptr(), da.as_mut_ptr()),
                _ => self.apply_raw::<512>(persp, kb, hm_xor, sa.as_ptr(), da.as_mut_ptr()),
            }
        }
    }
}
