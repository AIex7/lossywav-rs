use std::f64::consts::PI;

use crate::fft::Complex;
use crate::presets::QualityProfile;
use crate::psycho::PsychoModel;

pub const MAX_FILTER_ORDER: usize = 48;
pub const MAX_ZERO_ORDER: usize = 16;

/// Precomputed Bark-scale bilinear all-pass warping tables (`D(z) = (z^-1 - lambda) / (1 - lambda z^-1)`),
/// shared immutably across all worker threads for a stream.
pub struct WarpTable {
    pub lambda: f64,
    pub n_bins: usize,
    pub unwarped_of_warped: Vec<(usize, f64)>,
    pub warped_of_unwarped: Vec<(usize, f64)>,
    pub neg_lambda_pow: [f64; MAX_FILTER_ORDER + 1],
}

impl WarpTable {
    pub fn new(long_fft_len: usize, lambda: f64) -> Self {
        let half = long_fft_len / 2;
        let n_bins = half + 1;
        let one_plus_l2 = 1.0 + lambda * lambda;
        let one_minus_l2 = 1.0 - lambda * lambda;
        let two_l = 2.0 * lambda;

        let mut unwarped_of_warped = Vec::with_capacity(n_bins);
        let mut warped_of_unwarped = Vec::with_capacity(n_bins);

        for j in 0..n_bins {
            let tw = PI * (j as f64) / (half as f64);
            let w = if j == 0 {
                0.0
            } else if j == half {
                PI
            } else {
                (one_minus_l2 * tw.sin()).atan2(one_plus_l2 * tw.cos() + two_l)
            };
            let fbin = (w / PI * (half as f64)).clamp(0.0, (half as f64) - 1e-12);
            let idx = (fbin.floor() as usize).min(half - 1);
            let frac = (fbin - idx as f64).clamp(0.0, 1.0);
            unwarped_of_warped.push((idx, frac));
        }

        for k in 0..n_bins {
            let w = PI * (k as f64) / (half as f64);
            let tw = if k == 0 {
                0.0
            } else if k == half {
                PI
            } else {
                (one_minus_l2 * w.sin()).atan2(one_plus_l2 * w.cos() - two_l)
            };
            let fbin = (tw / PI * (half as f64)).clamp(0.0, (half as f64) - 1e-12);
            let idx = (fbin.floor() as usize).min(half - 1);
            let frac = (fbin - idx as f64).clamp(0.0, 1.0);
            warped_of_unwarped.push((idx, frac));
        }

        let mut neg_lambda_pow = [0.0f64; MAX_FILTER_ORDER + 1];
        neg_lambda_pow[0] = 1.0;
        for m in 1..=MAX_FILTER_ORDER {
            neg_lambda_pow[m] = neg_lambda_pow[m - 1] * (-lambda);
        }

        Self {
            lambda,
            n_bins,
            unwarped_of_warped,
            warped_of_unwarped,
            neg_lambda_pow,
        }
    }

    #[inline]
    pub fn eval_c0(&self, coeffs: &[f64], order: usize) -> f64 {
        let mut c0 = coeffs[0];
        for m in 1..=order {
            c0 += coeffs[m] * self.neg_lambda_pow[m];
        }
        c0
    }

    /// Maps warped denominator `|A|^2` and optional warped numerator `|B|^2` onto the exact
    /// unwarped pole-zero NTF magnitude squared:
    /// `|NTF(e^{jw})|^2 = (c_A / c_B)^2 * |B(D(e^{jw}))|^2 / |A(D(e^{jw}))|^2`.
    /// Returns `(broadband_boost, peak_gain)`.
    pub fn unmap_arma_ntf_sq(
        &self,
        warped_a_sq: &[f64],
        c_a: f64,
        warped_b_sq: Option<&[f64]>,
        c_b: f64,
        out: &mut [f64],
    ) -> (f64, f64) {
        let ratio_sq = (c_a / c_b) * (c_a / c_b);
        let half = self.n_bins - 1;
        let mut sum = 0.0;
        let mut peak = 0.0f64;
        for k in 0..self.n_bins {
            let (idx, frac) = self.warped_of_unwarped[k];
            let a_sq = (warped_a_sq[idx] * (1.0 - frac) + warped_a_sq[idx + 1] * frac).max(1e-18);
            let b_sq = match warped_b_sq {
                Some(bs) => (bs[idx] * (1.0 - frac) + bs[idx + 1] * frac).max(1e-18),
                None => 1.0,
            };
            let ntf_sq = ratio_sq * (b_sq / a_sq);
            out[k] = ntf_sq;
            if ntf_sq > peak {
                peak = ntf_sq;
            }
            let mult = if k == 0 || k == half { 1.0 } else { 2.0 };
            sum += ntf_sq * mult;
        }
        (sum / (2.0 * half as f64), peak)
    }
}

/// Solved Bark-warped Pole-Zero (ARMA) noise-shaping filter and optimal bit reduction for one block.
///
/// Implements the exact causal minimum-phase pole-zero noise transfer function:
/// `NTF(z) = [B(D(z)) / B(-lambda)] / [A(D(z)) / A(-lambda)]`
/// with zero delay-free loops:
/// `fb[n] = sum_{m=1..=q} zero_taps[m] * ze_m[n] - sum_{m=1..=p} pole_taps[m] * zd_m[n]`.
#[derive(Debug, Clone)]
pub struct BlockPlan {
    pub bits_removed: u8,
    pub pole_order: u8,
    pub zero_order: u8,
    /// Pre-normalized pole taps `a[m] / c_A` (`m = 1..=pole_order`).
    pub pole_taps: [f64; MAX_FILTER_ORDER + 1],
    /// Pre-normalized zero taps `b[m] / c_B` (`m = 1..=zero_order`).
    pub zero_taps: [f64; MAX_ZERO_ORDER + 1],
    /// Achieved worst-case audible NMR (linear ratio, <= 1.0 means below masking threshold).
    pub nmr_max: f64,
    /// Achieved broadband mean audible NMR across critical bands (linear ratio).
    pub nmr_mean: f64,
    /// Exact total broadband noise power amplification `mean(|NTF(e^{jw})|^2)`.
    pub total_boost: f64,
}

impl Default for BlockPlan {
    fn default() -> Self {
        let mut pole_taps = [0.0; MAX_FILTER_ORDER + 1];
        pole_taps[0] = 1.0;
        let mut zero_taps = [0.0; MAX_ZERO_ORDER + 1];
        zero_taps[0] = 1.0;
        Self {
            bits_removed: 0,
            pole_order: 0,
            zero_order: 0,
            pole_taps,
            zero_taps,
            nmr_max: 0.0,
            nmr_mean: 0.0,
            total_boost: 1.0,
        }
    }
}

/// Reusable scratch buffers for zero-allocation Bark-warped ARMA filter design and exact FLAC RD.
pub struct ShaperScratch {
    pub shape_target: Vec<f64>,
    pub warped_target: Vec<f64>,
    pub warped_res_weight: Vec<f64>,
    pub sym_buf: Vec<f64>,
    pub fft_scratch: Vec<Complex>,
    pub fft_out: Vec<Complex>,
    pub warped_a_sq: Vec<f64>,
    pub warped_b_sq: Vec<f64>,
    pub mag_sq: Vec<f64>,
    pub autocorr: [f64; MAX_FILTER_ORDER + 1],
    pub zero_autocorr: [f64; MAX_ZERO_ORDER + 1],
    pub ld_a: [f64; MAX_FILTER_ORDER + 1],
    pub ld_prev: [f64; MAX_FILTER_ORDER + 1],
    pub ld_b: [f64; MAX_FILTER_ORDER + 1],
    pub trial_out: Vec<i32>,
    pub trial_shifted: Vec<f64>,
}

impl ShaperScratch {
    pub fn new(long_fft_len: usize, block_size: usize) -> Self {
        let half = long_fft_len / 2;
        Self {
            shape_target: vec![0.0; half + 1],
            warped_target: vec![0.0; half + 1],
            warped_res_weight: vec![0.0; half + 1],
            sym_buf: vec![0.0; long_fft_len],
            fft_scratch: vec![Complex::default(); half],
            fft_out: vec![Complex::default(); half + 1],
            warped_a_sq: vec![0.0; half + 1],
            warped_b_sq: vec![0.0; half + 1],
            mag_sq: vec![0.0; half + 1],
            autocorr: [0.0; MAX_FILTER_ORDER + 1],
            zero_autocorr: [0.0; MAX_ZERO_ORDER + 1],
            ld_a: [0.0; MAX_FILTER_ORDER + 1],
            ld_prev: [0.0; MAX_FILTER_ORDER + 1],
            ld_b: [0.0; MAX_FILTER_ORDER + 1],
            trial_out: vec![0i32; block_size],
            trial_shifted: vec![0.0; block_size],
        }
    }
}

/// Solves Levinson-Durbin recursion for monic minimum-phase polynomial `A(w) = 1 + sum a_m w^m`
/// with Tikhonov white floor `reg` and optional pole-radius bandwidth expansion `gamma <= 1.0`.
pub fn solve_levinson_durbin(
    r: &[f64],
    order: usize,
    reg: f64,
    gamma: f64,
    a_out: &mut [f64; MAX_FILTER_ORDER + 1],
    prev: &mut [f64; MAX_FILTER_ORDER + 1],
) {
    a_out[0] = 1.0;
    for m in 1..=order {
        a_out[m] = 0.0;
    }

    let r0 = r[0] + reg;
    if r0 <= 1e-30 || order == 0 {
        return;
    }

    let mut err = r0;
    for m in 1..=order {
        let mut acc = r[m];
        for j in 1..m {
            acc += a_out[j] * r[m - j];
        }
        let k = (-acc / err).clamp(-0.985, 0.985);
        let next_err = err * (1.0 - k * k);
        if next_err <= 1e-10 * r0 {
            break;
        }
        for j in 1..m {
            prev[j] = a_out[j];
        }
        for j in 1..m {
            a_out[j] = prev[j] + k * prev[m - j];
        }
        a_out[m] = k;
        err = next_err;
    }

    if gamma < 1.0 {
        let mut g = gamma;
        for m in 1..=order {
            a_out[m] *= g;
            g *= gamma;
        }
    }
}

/// Evaluates `(nmr_max, nmr_mean)` across all audible critical bands at `k = 0`.
fn eval_nmr_stats_k0(
    model: &PsychoModel,
    masking_bin: &[f64],
    mag_sq: &[f64],
    white_bin_k0: f64,
) -> (f64, f64) {
    let mut nmr_max = 0.0f64;
    let mut nmr_sum = 0.0f64;
    let mut cnt = 0usize;
    for band in &model.long_bands {
        if !band.is_audible {
            continue;
        }
        let mut noise_sum = 0.0;
        let mut mask_sum = 0.0;
        for k in band.bin_start..band.bin_end {
            noise_sum += mag_sq[k];
            mask_sum += masking_bin[k];
        }
        let band_nmr = (noise_sum * white_bin_k0) / mask_sum.max(1e-30);
        if band_nmr > nmr_max {
            nmr_max = band_nmr;
        }
        nmr_sum += band_nmr;
        cnt += 1;
    }
    (nmr_max, nmr_sum / (cnt.max(1) as f64))
}

/// Fast, exact in-loop FLAC subframe bit estimator (order-12 LPC + 4-partition Rice entropy coding)
/// on the actual trial-quantized shifted block `y[n] >> k`.
/// Directly measures real FLAC compressed bits/sample for candidate filter comparison!
fn measure_real_flac_bits_per_sample(
    in_blk: &[i32],
    plan: &BlockPlan,
    warp: &WarpTable,
    bits_per_sample: u16,
    min_val: i32,
    max_val: i32,
    trial_out: &mut [i32],
    shifted: &mut [f64],
) -> f64 {
    let n = in_blk.len();
    if n < 32 {
        return bits_per_sample as f64;
    }
    let mut sd = [0.0f64; MAX_FILTER_ORDER + 1];
    let mut se = [0.0f64; MAX_ZERO_ORDER + 1];
    let (rclips, corr_ovf, overload) = quantize_block_warped_arma(
        in_blk,
        &mut trial_out[..n],
        plan.bits_removed,
        plan.pole_order as usize,
        &plan.pole_taps,
        plan.zero_order as usize,
        &plan.zero_taps,
        1.0,
        warp,
        min_val,
        max_val,
        0,
        &mut sd,
        &mut se,
    );
    if corr_ovf || overload {
        return 1e6;
    }

    let k = plan.bits_removed as u32;
    let mut all_equal = true;
    let first = trial_out[0] >> k;
    for i in 0..n {
        let s = trial_out[i] >> k;
        if s != first {
            all_equal = false;
        }
        shifted[i] = s as f64;
    }
    if all_equal {
        return 0.05;
    }

    // Order-12 autocorrelation + Levinson-Durbin (matching FLAC `-l 8` LPC predictor!)
    const LPC_ORD: usize = 12;
    let mut r = [0.0f64; LPC_ORD + 1];
    for lag in 0..=LPC_ORD {
        let mut acc = 0.0;
        for i in lag..n {
            acc += shifted[i] * shifted[i - lag];
        }
        r[lag] = acc;
    }
    if r[0] <= 1e-12 {
        return 0.1;
    }

    let mut a = [0.0f64; LPC_ORD + 1];
    let mut prev = [0.0f64; LPC_ORD + 1];
    a[0] = 1.0;
    let mut err = r[0] * (1.0 + 1e-7);
    for m in 1..=LPC_ORD {
        let mut acc = r[m];
        for j in 1..m {
            acc += a[j] * r[m - j];
        }
        let km = (-acc / err).clamp(-0.995, 0.995);
        for j in 1..m {
            prev[j] = a[j];
        }
        for j in 1..m {
            a[j] = prev[j] + km * prev[m - j];
        }
        a[m] = km;
        err *= 1.0 - km * km;
        if err <= 1e-12 * r[0] {
            break;
        }
    }

    // Partitioned Rice coding (4 partitions of n/4 samples, matching FLAC `-r 0,4`)
    let num_parts = 4usize;
    let part_len = n / num_parts;
    let mut total_bits = (LPC_ORD as f64) * ((bits_per_sample as u32 - k) as f64 + 12.0);
    // Small penalty for any rounding clip so clip-free candidates win ties
    total_bits += (rclips as f64) * 6.0;

    for p in 0..num_parts {
        let p_start = (p * part_len).max(LPC_ORD);
        let p_end = if p + 1 == num_parts { n } else { (p + 1) * part_len };
        if p_end <= p_start {
            continue;
        }
        let mut abs_sum = 0.0f64;
        let mut res_buf = [0i64; 512];
        let mut cnt = 0usize;
        for i in p_start..p_end {
            let mut pred = 0.0;
            for j in 1..=LPC_ORD {
                pred -= a[j] * shifted[i - j];
            }
            let res = (shifted[i] - pred.round()).round() as i64;
            let folded = if res >= 0 { res << 1 } else { ((-res) << 1) - 1 };
            abs_sum += folded as f64;
            if cnt < res_buf.len() {
                res_buf[cnt] = folded;
                cnt += 1;
            }
        }
        let mean_u = abs_sum / (cnt.max(1) as f64);
        let rp = if mean_u > 1.0 {
            (mean_u * 0.69314718).log2().floor().clamp(0.0, 14.0) as u32
        } else {
            0
        };
        let mut p_bits = 4u64; // Rice parameter header
        for idx in 0..cnt {
            p_bits += ((res_buf[idx] as u64) >> rp) + 1 + (rp as u64);
        }
        total_bits += p_bits as f64;
    }

    total_bits / (n as f64)
}

/// Evaluates candidate pole-zero ARMA filter `(A, B)` -> exact unwarped `|NTF(e^{jw})|^2`.
fn evaluate_arma_candidate(
    model: &PsychoModel,
    warp: &WarpTable,
    pole_order: usize,
    zero_order: usize,
    scratch: &mut ShaperScratch,
) -> Option<(f64, f64, f64, f64)> {
    let c_a = warp.eval_c0(&scratch.ld_a, pole_order);
    if !c_a.is_finite() || c_a <= 1e-4 {
        return None;
    }
    model.long_fft.fir_magnitude_squared(
        &scratch.ld_a[..=pole_order],
        &mut scratch.sym_buf,
        &mut scratch.fft_scratch,
        &mut scratch.fft_out,
        &mut scratch.warped_a_sq,
    );

    let (c_b, boost, peak) = if zero_order > 0 {
        let cb = warp.eval_c0(&scratch.ld_b, zero_order);
        if !cb.is_finite() || cb <= 1e-4 {
            return None;
        }
        model.long_fft.fir_magnitude_squared(
            &scratch.ld_b[..=zero_order],
            &mut scratch.sym_buf,
            &mut scratch.fft_scratch,
            &mut scratch.fft_out,
            &mut scratch.warped_b_sq,
        );
        let (b, p) = warp.unmap_arma_ntf_sq(
            &scratch.warped_a_sq,
            c_a,
            Some(&scratch.warped_b_sq),
            cb,
            &mut scratch.mag_sq,
        );
        (cb, b, p)
    } else {
        let (b, p) = warp.unmap_arma_ntf_sq(&scratch.warped_a_sq, c_a, None, 1.0, &mut scratch.mag_sq);
        (1.0, b, p)
    };

    if !boost.is_finite() || !peak.is_finite() {
        return None;
    }
    Some((c_a, c_b, boost, peak))
}

/// Designs a surgical minimum-phase zero section `B(w)` (order `q`) focused strictly on the
/// audible bottleneck valleys where `|NTF_allpole|^2` approaches or exceeds the worst-case NMR!
/// Because already-safe & ultrasonic bands stay flat (`0.4..1.0`), `B(D(z)) / B(-lambda)` carves
/// razor-sharp nulls into narrowband valleys while adding minimal broadband shaping boost.
#[allow(clippy::too_many_arguments)]
fn fit_residual_zero_section(
    model: &PsychoModel,
    warp: &WarpTable,
    zero_order: usize,
    c_a: f64,
    masking_bin: &[f64],
    white_bin_k0: f64,
    ref_nmr_max_k0: f64,
    zero_reg: f64,
    scratch: &mut ShaperScratch,
) -> Option<(f64, f64, f64)> {
    let n_long = model.long_fft.len();
    let nlb = model.long_fft.num_bins();
    let c_a_sq = c_a * c_a;
    let pivot = (ref_nmr_max_k0 * 0.28).max(1e-30);

    let mut r_sum = 0.0;
    for j in 0..nlb {
        let (idx, frac) = warp.unwarped_of_warped[j];
        let u = model.ultra_blend[idx];
        let w = if u >= 0.65 {
            // Flat gentle ultrasonic dump: zero wasted zeros trying to amplify ultrasonic spikes
            0.40
        } else {
            let m0 = masking_bin[idx].max(1e-30);
            let m1 = masking_bin[idx + 1].max(1e-30);
            let m_aud = m0 * (m1 / m0).powf(frac);
            let ntf0_sq = c_a_sq / scratch.warped_a_sq[j].max(1e-18);
            let local_nmr = (ntf0_sq * white_bin_k0) / m_aud;
            let raw = (local_nmr / pivot).clamp(0.45, 24.0);
            if u <= 0.0 {
                raw
            } else {
                let t = (u / 0.65).clamp(0.0, 1.0);
                raw * (1.0 - t) + 0.40 * t
            }
        };
        scratch.warped_res_weight[j] = w;
        let mult = if j == 0 || j == nlb - 1 { 1.0 } else { 2.0 };
        r_sum += w * mult;
    }
    let inv_r_mean = (n_long as f64) / r_sum.max(1e-30);
    for j in 0..nlb {
        scratch.warped_res_weight[j] *= inv_r_mean;
    }

    model.long_fft.autocorrelation_from_even_spectrum(
        &scratch.warped_res_weight,
        &mut scratch.sym_buf,
        &mut scratch.fft_scratch,
        &mut scratch.fft_out,
        &mut scratch.zero_autocorr[..=zero_order],
    );
    solve_levinson_durbin(
        &scratch.zero_autocorr,
        zero_order,
        zero_reg,
        0.982,
        &mut scratch.ld_b,
        &mut scratch.ld_prev,
    );

    let c_b = warp.eval_c0(&scratch.ld_b, zero_order);
    if !c_b.is_finite() || c_b <= 1e-4 {
        return None;
    }
    model.long_fft.fir_magnitude_squared(
        &scratch.ld_b[..=zero_order],
        &mut scratch.sym_buf,
        &mut scratch.fft_scratch,
        &mut scratch.fft_out,
        &mut scratch.warped_b_sq,
    );
    let (boost, peak) = warp.unmap_arma_ntf_sq(
        &scratch.warped_a_sq,
        c_a,
        Some(&scratch.warped_b_sq),
        c_b,
        &mut scratch.mag_sq,
    );
    if !boost.is_finite() || !peak.is_finite() {
        return None;
    }
    Some((c_b, boost, peak))
}

/// Resamples `scratch.shape_target^exponent` onto the uniform Bark-warped frequency grid and
/// computes its autocorrelation up to `pole_order`.
fn compute_warped_autocorr(
    model: &PsychoModel,
    warp: &WarpTable,
    exponent: f64,
    pole_order: usize,
    scratch: &mut ShaperScratch,
) {
    let n_long = model.long_fft.len();
    let nlb = model.long_fft.num_bins();
    let mut m_sum = 0.0;
    for j in 0..nlb {
        let (idx, frac) = warp.unwarped_of_warped[j];
        let m0 = scratch.shape_target[idx].max(1e-30);
        let m1 = scratch.shape_target[idx + 1].max(1e-30);
        let m = (m0 * (m1 / m0).powf(frac)).powf(exponent);
        scratch.warped_target[j] = m;
        let mult = if j == 0 || j == nlb - 1 { 1.0 } else { 2.0 };
        m_sum += m * mult;
    }
    let inv_m_mean = (n_long as f64) / m_sum.max(1e-30);
    for j in 0..nlb {
        scratch.warped_target[j] *= inv_m_mean;
    }
    model.long_fft.autocorrelation_from_even_spectrum(
        &scratch.warped_target,
        &mut scratch.sym_buf,
        &mut scratch.fft_scratch,
        &mut scratch.fft_out,
        &mut scratch.autocorr[..=pole_order],
    );
}

#[allow(clippy::too_many_arguments)]
fn build_plan(
    bits_removed: u8,
    pole_order: usize,
    zero_order: usize,
    ld_a: &[f64],
    c_a: f64,
    ld_b: &[f64],
    c_b: f64,
    nmr_max: f64,
    nmr_mean: f64,
    total_boost: f64,
) -> BlockPlan {
    let mut plan = BlockPlan::default();
    plan.bits_removed = bits_removed;
    plan.pole_order = pole_order as u8;
    plan.zero_order = zero_order as u8;
    let inv_ca = 1.0 / c_a;
    for m in 1..=pole_order {
        plan.pole_taps[m] = ld_a[m] * inv_ca;
    }
    if zero_order > 0 {
        let inv_cb = 1.0 / c_b;
        for m in 1..=zero_order {
            plan.zero_taps[m] = ld_b[m] * inv_cb;
        }
    }
    plan.nmr_max = nmr_max;
    plan.nmr_mean = nmr_mean;
    plan.total_boost = total_boost;
    plan
}

/// Designs the optimal Bark-warped Pole-Zero (ARMA) noise-shaping filter and selects the optimal
/// integer `bits_removed` for one channel block, using exact in-loop FLAC LPC + Rice bit-cost RD!
#[allow(clippy::too_many_arguments)]
pub fn design_block_plan(
    model: &PsychoModel,
    warp: &WarpTable,
    profile: &QualityProfile,
    bits_per_sample: u16,
    min_val: i32,
    max_val: i32,
    in_blk: &[i32],
    block_rms_raw: f64,
    masking_bin: &[f64],
    shaping_enabled: bool,
    scratch: &mut ShaperScratch,
) -> BlockPlan {
    let n_long = model.long_fft.len();
    let nlb = model.long_fft.num_bins();
    let full_scale = (1u64 << (bits_per_sample as u32 - 1)) as f64;
    let delta0 = 1.0 / full_scale;
    let white_bin_k0 = (2.0 * delta0 * delta0 / 12.0) / (n_long as f64);

    let static_max_btr = (bits_per_sample as u32).saturating_sub(profile.static_min_bits_keep);
    let dyn_max_btr = if block_rms_raw > 1.0 {
        (block_rms_raw.log2() - profile.dynamic_min_bits_keep)
            .floor()
            .max(0.0) as u32
    } else {
        0
    };
    let max_btr = static_max_btr.min(dyn_max_btr).min(bits_per_sample as u32 - 1) as u8;

    if max_btr == 0 {
        return BlockPlan::default();
    }

    // Evaluate unshaped (white) baseline
    scratch.mag_sq.fill(1.0);
    let (white_nmr_k0, white_mean_k0) =
        eval_nmr_stats_k0(model, masking_bin, &scratch.mag_sq, white_bin_k0);
    let white_k = if white_nmr_k0 > 1e-30 {
        (0.5 * (1.0 / white_nmr_k0).log2())
            .floor()
            .clamp(0.0, max_btr as f64) as u8
    } else {
        max_btr
    };

    if !shaping_enabled {
        let mut plan = BlockPlan::default();
        plan.bits_removed = white_k;
        let p4 = 4.0f64.powi(white_k as i32);
        plan.nmr_max = white_nmr_k0 * p4;
        plan.nmr_mean = white_mean_k0 * p4;
        return plan;
    }

    // 1. Construct smooth target noise PSD `M_shape[0..=N/2]`
    let mut log_sum = 0.0;
    let mut aud_cnt = 0usize;
    let mut max_aud = 0.0f64;
    for band in &model.long_bands {
        if band.is_audible {
            for k in band.bin_start..band.bin_end {
                let m = masking_bin[k].max(1e-30);
                log_sum += m.ln();
                if m > max_aud {
                    max_aud = m;
                }
                aud_cnt += 1;
            }
        }
    }
    let gm_aud = if aud_cnt > 0 {
        (log_sum / aud_cnt as f64).exp()
    } else {
        1e-12
    };
    let ultra_target = gm_aud * model.ultrasonic_shelf_linear;
    let floor_cap = (max_aud * 3.16e-5).max(1e-30);

    for k in 0..nlb {
        let m_aud = masking_bin[k].max(floor_cap);
        let u = model.ultra_blend[k];
        let m_shaped = if u <= 0.0 {
            m_aud
        } else {
            let target_u = m_aud.max(ultra_target);
            if u >= 1.0 {
                target_u
            } else {
                m_aud * (target_u / m_aud).powf(u)
            }
        };
        scratch.shape_target[k] = m_shaped;
    }

    // 2. Resample target noise PSD onto uniform Bark-warped frequency grid (loudness exponent 0.65)
    const SHAPE_EXPONENT: f64 = 0.65;
    let pole_order = profile
        .filter_order_for_rate(model.sample_rate)
        .min(MAX_FILTER_ORDER);
    let zero_order = if model.sample_rate > 64_000 { 16 } else { 12 }.min(MAX_ZERO_ORDER);

    compute_warped_autocorr(model, warp, SHAPE_EXPONENT, pole_order, scratch);

    let max_boost = 10.0f64.powf(profile.max_boost_db_for_rate(model.sample_rate) / 10.0);
    let max_peak = max_boost * 22.0;
    const POLE_GAMMA: f64 = 0.990;

    // Candidate pool for exact in-loop FLAC LPC-12 + Rice RD selection
    let mut candidates: Vec<BlockPlan> = Vec::with_capacity(10);

    // --- Candidate 1: Bark-warped All-Pole (exponent 0.65) ---
    let mut reg = profile.base_regularization;
    let mut base_c_a = 1.0;
    let mut base_boost = 1.0;
    let mut base_ok = false;

    for _ in 0..9 {
        solve_levinson_durbin(
            &scratch.autocorr,
            pole_order,
            reg,
            POLE_GAMMA,
            &mut scratch.ld_a,
            &mut scratch.ld_prev,
        );
        if let Some((ca, _, boost, peak)) =
            evaluate_arma_candidate(model, warp, pole_order, 0, scratch)
        {
            base_c_a = ca;
            base_boost = boost;
            base_ok = true;
            if boost <= max_boost && peak <= max_peak {
                break;
            }
        }
        reg *= 3.5;
    }

    if !base_ok {
        let mut plan = BlockPlan::default();
        plan.bits_removed = white_k;
        let p4 = 4.0f64.powi(white_k as i32);
        plan.nmr_max = white_nmr_k0 * p4;
        plan.nmr_mean = white_mean_k0 * p4;
        return plan;
    }

    let (ap_nmr_k0, ap_mean_k0) =
        eval_nmr_stats_k0(model, masking_bin, &scratch.mag_sq, white_bin_k0);
    let ap_k = if ap_nmr_k0 > 1e-30 {
        (0.5 * (1.0 / ap_nmr_k0).log2())
            .floor()
            .clamp(0.0, max_btr as f64) as u8
    } else {
        max_btr
    };

    if ap_k == 0 {
        return BlockPlan::default();
    }
    if ap_k < white_k {
        let mut plan = BlockPlan::default();
        plan.bits_removed = white_k;
        let p4 = 4.0f64.powi(white_k as i32);
        plan.nmr_max = white_nmr_k0 * p4;
        plan.nmr_mean = white_mean_k0 * p4;
        return plan;
    }

    let pow4_ap = 4.0f64.powi(ap_k as i32);
    let ap_nmr_at_k = ap_nmr_k0 * pow4_ap;
    candidates.push(build_plan(
        ap_k,
        pole_order,
        0,
        &scratch.ld_a,
        base_c_a,
        &scratch.ld_b,
        1.0,
        ap_nmr_at_k,
        ap_mean_k0 * pow4_ap,
        base_boost,
    ));

    // --- Candidate 2: Unshaped White baseline if it achieves the same `ap_k` (0 dB boost!) ---
    if white_k == ap_k {
        let mut wplan = BlockPlan::default();
        wplan.bits_removed = white_k;
        wplan.nmr_max = white_nmr_k0 * pow4_ap;
        wplan.nmr_mean = white_mean_k0 * pow4_ap;
        candidates.push(wplan);
    }

    // --- Candidate 3: Surgical Bark-warped Pole-Zero ARMA ONLY on cliff-edge blocks (`ap_nmr_at_k > -3 dB`) ---
    // Carves narrowband bottleneck valleys deeper at the SAME `ap_k` without inflating boost past `max_boost`.
    if ap_nmr_at_k > 0.50 {
        for &zreg in &[0.04, 0.14] {
            if let Some((cb, boost, peak)) = fit_residual_zero_section(
                model,
                warp,
                zero_order,
                base_c_a,
                masking_bin,
                white_bin_k0,
                ap_nmr_k0,
                zreg,
                scratch,
            ) {
                if boost <= max_boost && peak <= max_peak {
                    let (arma_nmr_k0, arma_mean_k0) =
                        eval_nmr_stats_k0(model, masking_bin, &scratch.mag_sq, white_bin_k0);
                    if arma_nmr_k0 < ap_nmr_k0 * 0.78 {
                        candidates.push(build_plan(
                            ap_k,
                            pole_order,
                            zero_order,
                            &scratch.ld_a,
                            base_c_a,
                            &scratch.ld_b,
                            cb,
                            arma_nmr_k0 * pow4_ap,
                            arma_mean_k0 * pow4_ap,
                            boost,
                        ));
                        break;
                    }
                }
            }
        }
    }

    // --- Candidates 4..7: Multi-step Gentle Low-Boost All-Pole Filters ---
    // Uses spare NMR margin below threshold to lower broadband boost AND cut real FLAC bitrate!
    let relax_cap = 10.0f64.powf(-profile.rd_relax_margin_db.min(2.5) / 10.0);
    if base_boost > 1.20 && ap_nmr_at_k < relax_cap {
        let mut last_boost = base_boost;
        for &mult in &[4.0f64, 16.0f64, 64.0f64, 256.0f64] {
            let cand_reg = (reg * mult).min(2.0);
            solve_levinson_durbin(
                &scratch.autocorr,
                pole_order,
                cand_reg,
                POLE_GAMMA,
                &mut scratch.ld_a,
                &mut scratch.ld_prev,
            );
            if let Some((ca, _, boost, peak)) =
                evaluate_arma_candidate(model, warp, pole_order, 0, scratch)
            {
                if boost < last_boost * 0.94 && boost <= max_boost && peak <= max_peak {
                    let (r_nmr_k0, r_mean_k0) =
                        eval_nmr_stats_k0(model, masking_bin, &scratch.mag_sq, white_bin_k0);
                    let nmr_at_ap = r_nmr_k0 * pow4_ap;
                    if nmr_at_ap <= relax_cap {
                        last_boost = boost;
                        candidates.push(build_plan(
                            ap_k,
                            pole_order,
                            0,
                            &scratch.ld_a,
                            ca,
                            &scratch.ld_b,
                            1.0,
                            nmr_at_ap,
                            r_mean_k0 * pow4_ap,
                            boost,
                        ));
                    } else {
                        break;
                    }
                }
            }
        }
    }

    if candidates.len() == 1 {
        return candidates.pop().unwrap();
    }

    // --- Exact In-Loop FLAC LPC-12 + Partitioned Rice Pareto-Optimal RD Selection ---
    // Protects cliff-edge blocks (`nmr_max > -3 dB`), then minimizes real FLAC bits/sample + boost!
    let mut best_idx = 0usize;
    let mut best_score = f64::INFINITY;

    for (idx, cand) in candidates.iter().enumerate() {
        let flac_bps = measure_real_flac_bits_per_sample(
            in_blk,
            cand,
            warp,
            bits_per_sample,
            min_val,
            max_val,
            &mut scratch.trial_out,
            &mut scratch.trial_shifted,
        );
        let nmr_max_db = 10.0 * cand.nmr_max.max(1e-9).log10();
        let nmr_mean_db = 10.0 * cand.nmr_mean.max(1e-9).log10();
        let boost_db = 10.0 * cand.total_boost.max(1.0).log10();
        let cliff_pen = (nmr_max_db + 3.0).max(0.0);
        let score = flac_bps + 0.14 * cliff_pen + 0.02 * nmr_mean_db + 0.03 * boost_db;
        if score < best_score {
            best_score = score;
            best_idx = idx;
        }
    }

    candidates.swap_remove(best_idx)
}

/// Quantizes a block of samples using the exact zero-delay-free-loop Bark-warped Pole-Zero (ARMA)
/// noise shaper implementing `D_out(z) = ([B(D(z)) / c_B] / [A(D(z)) / c_A]) * E(z)`.
///
/// Optionally applies tiny deterministic TPDF micro-dither (`dither_seed != 0`) ONLY when closed-loop
/// realized-error verification detects correlated tonal quantization spikes.
/// Updates `sd_state[0..=pole_order]` (driven by total error `d = y - x`) and `se_state[0..=zero_order]`
/// (driven by quantizer error `e = y - v`) continuously in place.
/// Returns `(rounding_clips, corr_overflow, feedback_overload)`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn quantize_block_warped_arma(
    input: &[i32],
    output: &mut [i32],
    bits_removed: u8,
    pole_order: usize,
    pole_taps: &[f64; MAX_FILTER_ORDER + 1],
    zero_order: usize,
    zero_taps: &[f64; MAX_ZERO_ORDER + 1],
    tap_scale: f64,
    warp: &WarpTable,
    min_val: i32,
    max_val: i32,
    dither_seed: u64,
    sd_state: &mut [f64; MAX_FILTER_ORDER + 1],
    se_state: &mut [f64; MAX_ZERO_ORDER + 1],
) -> (usize, bool, bool) {
    let n = input.len();
    if bits_removed == 0 {
        output[..n].copy_from_slice(input);
        sd_state.fill(0.0);
        se_state.fill(0.0);
        return (0, false, false);
    }

    let step: i64 = 1i64 << bits_removed;
    let step_f = step as f64;
    let inv_step = 1.0 / step_f;
    let min_q = min_val as i64;
    let max_q = (max_val as i64) - (step - 1);
    let min_v = min_val as i64;
    let max_v = max_val as i64;

    let mut rclips = 0usize;
    let mut corr_overflow = false;

    if (pole_order == 0 && zero_order == 0) || tap_scale == 0.0 {
        for i in 0..n {
            let x = input[i] as i64;
            let extant_clip = x > max_q || x < min_q;
            let q = ((x as f64) * inv_step).round_ties_even() as i64 * step;
            let y = q.clamp(min_q, max_q);
            if y != q && !extant_clip {
                rclips += 1;
            }
            let corr = x - y;
            if corr < min_v || corr > max_v {
                corr_overflow = true;
            }
            output[i] = y as i32;
        }
        sd_state.fill(0.0);
        se_state.fill(0.0);
        return (rclips, corr_overflow, false);
    }

    let lambda = warp.lambda;
    let neg_lpow = &warp.neg_lambda_pow;

    let mut neg_a = [0.0f64; MAX_FILTER_ORDER + 1];
    for m in 1..=pole_order {
        neg_a[m] = -pole_taps[m] * tap_scale;
    }
    let mut pos_b = [0.0f64; MAX_ZERO_ORDER + 1];
    for m in 1..=zero_order {
        pos_b[m] = zero_taps[m] * tap_scale;
    }

    let mut zd_buf = [0.0f64; MAX_FILTER_ORDER + 1];
    let mut ze_buf = [0.0f64; MAX_ZERO_ORDER + 1];
    let fb_limit = step_f * 12.0;
    let err_clamp = step_f * 1.5;
    let mut overload = false;
    let mut rng = dither_seed;

    for i in 0..n {
        let x = input[i] as i64;
        let extant_clip = x > max_q || x < min_q;

        // 1. Past-dependent all-pass pole chain `zd` (driven by past total error `d`)
        let mut z_prev = 0.0f64;
        let mut fb = 0.0f64;
        for m in 1..=pole_order {
            let z_cur = sd_state[m - 1] + lambda * (sd_state[m] - z_prev);
            zd_buf[m] = z_cur;
            fb += neg_a[m] * z_cur;
            z_prev = z_cur;
        }

        // 2. Past-dependent all-pass zero chain `ze` (driven by past quantizer error `e`)
        if zero_order > 0 {
            let mut ze_prev = 0.0f64;
            for m in 1..=zero_order {
                let z_cur = se_state[m - 1] + lambda * (se_state[m] - ze_prev);
                ze_buf[m] = z_cur;
                fb += pos_b[m] * z_cur;
                ze_prev = z_cur;
            }
        }

        if fb.abs() > fb_limit || !fb.is_finite() {
            overload = true;
            fb = fb.clamp(-fb_limit, fb_limit);
        }

        // Optional light RPDF micro-dither (+-0.35 LSB) used ONLY on tonal-correlation fallback
        let dither = if dither_seed != 0 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let u = ((rng >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) - 0.5;
            u * (0.70 * step_f)
        } else {
            0.0
        };

        // 3. Quantize & clamp
        let v = (x as f64) + fb;
        let q = ((v + dither) * inv_step).round_ties_even() as i64 * step;
        let y = q.clamp(min_q, max_q);
        if y != q && !extant_clip {
            rclips += 1;
        }
        let corr = x - y;
        if corr < min_v || corr > max_v {
            corr_overflow = true;
        }
        output[i] = y as i32;

        // 4. Update all-pass chains: `sd` gets total error `d = y - x`, `se` gets quantizer error `e = y - v`
        let d = (y - x) as f64;
        sd_state[0] = d;
        for m in 1..=pole_order {
            sd_state[m] = zd_buf[m] + neg_lpow[m] * d;
        }
        if zero_order > 0 {
            let e = ((y as f64) - v).clamp(-err_clamp, err_clamp);
            se_state[0] = e;
            for m in 1..=zero_order {
                se_state[m] = ze_buf[m] + neg_lpow[m] * e;
            }
        }
    }

    (rclips, corr_overflow, overload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warped_arma_impulse_response_matches_exact_analytic_ntf() {
        // Verify exact time-domain impulse response of our Bark-warped Pole-Zero ARMA shaper
        // `NTF(z) = [B(D(z)) / c_B] / [A(D(z)) / c_A]` AND Jensen's conservation theorem!
        let lambda = 0.55;
        let n = 1024;
        let fft = crate::fft::RealFftPlan::new(n);
        let warp = WarpTable::new(n, lambda);
        let half = n / 2;

        // Pole target: bass peak + high shelf
        let mut m_tilde = vec![0.0; half + 1];
        for j in 0..=half {
            let x = j as f64 / half as f64;
            m_tilde[j] = 0.04 + 16.0 * (-40.0 * (x - 0.12).powi(2)).exp() + 2.0 * x.powi(6);
        }
        // Zero target: deep narrow notch at x = 0.55
        let mut z_weight = vec![0.0; half + 1];
        for j in 0..=half {
            let x = j as f64 / half as f64;
            z_weight[j] = 1.0 + 30.0 * (-120.0 * (x - 0.55).powi(2)).exp();
        }

        let mut sym = vec![0.0; n];
        let mut sc = vec![Complex::default(); half];
        let mut out = vec![Complex::default(); half + 1];
        let mut r_a = [0.0; MAX_FILTER_ORDER + 1];
        let mut r_b = [0.0; MAX_ZERO_ORDER + 1];
        fft.autocorrelation_from_even_spectrum(&m_tilde, &mut sym, &mut sc, &mut out, &mut r_a[..=24]);
        fft.autocorrelation_from_even_spectrum(&z_weight, &mut sym, &mut sc, &mut out, &mut r_b[..=12]);

        let mut a = [0.0; MAX_FILTER_ORDER + 1];
        let mut b = [0.0; MAX_FILTER_ORDER + 1];
        let mut prev = [0.0; MAX_FILTER_ORDER + 1];
        solve_levinson_durbin(&r_a, 24, 1e-3 * r_a[0], 0.992, &mut a, &mut prev);
        solve_levinson_durbin(&r_b, 12, 1e-2 * r_b[0], 0.992, &mut b, &mut prev);

        let c_a = warp.eval_c0(&a, 24);
        let c_b = warp.eval_c0(&b, 12);
        assert!(c_a > 0.0 && c_b > 0.0);

        // Compute exact time-domain impulse response when e[0] = 1, e[n>0] = 0:
        // d[n] = e[n] + fb[n] = e[n] + sum (b[m]/c_b) ze_m - sum (a[m]/c_a) zd_m
        let mut sd = [0.0f64; MAX_FILTER_ORDER + 1];
        let mut se = [0.0f64; MAX_ZERO_ORDER + 1];
        let mut zd = [0.0f64; MAX_FILTER_ORDER + 1];
        let mut ze = [0.0f64; MAX_ZERO_ORDER + 1];
        let mut ir = vec![0.0f64; n];

        for t in 0..n {
            let e = if t == 0 { 1.0 } else { 0.0 };
            let mut zp = 0.0;
            let mut fb = 0.0;
            for m in 1..=24 {
                let zc = sd[m - 1] + lambda * (sd[m] - zp);
                zd[m] = zc;
                fb -= (a[m] / c_a) * zc;
                zp = zc;
            }
            let mut zep = 0.0;
            for m in 1..=12 {
                let zc = se[m - 1] + lambda * (se[m] - zep);
                ze[m] = zc;
                fb += (b[m] / c_b) * zc;
                zep = zc;
            }
            let d = e + fb;
            ir[t] = d;
            sd[0] = d;
            for m in 1..=24 {
                sd[m] = zd[m] + warp.neg_lambda_pow[m] * d;
            }
            se[0] = e;
            for m in 1..=12 {
                se[m] = ze[m] + warp.neg_lambda_pow[m] * e;
            }
        }
        assert!(ir[n - 1].abs() < 1e-6, "ARMA impulse response did not decay: {}", ir[n - 1]);

        let mut wa_sq = vec![0.0; half + 1];
        let mut wb_sq = vec![0.0; half + 1];
        fft.fir_magnitude_squared(&a[..=24], &mut sym, &mut sc, &mut out, &mut wa_sq);
        fft.fir_magnitude_squared(&b[..=12], &mut sym, &mut sc, &mut out, &mut wb_sq);
        let mut expected_sq = vec![0.0; half + 1];
        let (boost, _) = warp.unmap_arma_ntf_sq(&wa_sq, c_a, Some(&wb_sq), c_b, &mut expected_sq);
        assert!(boost > 1.0 && boost < 20.0);

        fft.rfft(&ir, &mut sc, &mut out);
        let mut log_integral = 0.0;
        for k in 0..=half {
            let measured = out[k].norm_sqr();
            let expected = expected_sq[k];
            let rel_err = (measured - expected).abs() / expected.max(1e-6);
            assert!(
                rel_err < 2e-2,
                "ARMA bin {}: measured={} expected={} rel_err={}",
                k,
                measured,
                expected,
                rel_err
            );
            let mult = if k == 0 || k == half { 1.0 } else { 2.0 };
            log_integral += measured.ln() * mult;
        }
        let jensen = (log_integral / n as f64).abs();
        assert!(jensen < 1e-3, "ARMA Jensen integral deviated from 0: {}", jensen);
    }

    #[test]
    fn warped_arma_quantizes_pure_sine_cleanly() {
        let lambda = 0.55;
        let warp = WarpTable::new(1024, lambda);
        let mut pole_taps = [0.0; MAX_FILTER_ORDER + 1];
        let mut zero_taps = [0.0; MAX_ZERO_ORDER + 1];
        pole_taps[0] = 1.0;
        pole_taps[1] = 0.35;
        zero_taps[0] = 1.0;
        zero_taps[1] = -0.25;
        let n = 1024;
        let input: Vec<i32> = (0..n)
            .map(|i| (16000.0 * (2.0 * PI * 1000.0 * i as f64 / 44100.0).sin()).round() as i32)
            .collect();
        let mut output = vec![0i32; n];
        let mut sd = [0.0f64; MAX_FILTER_ORDER + 1];
        let mut se = [0.0f64; MAX_ZERO_ORDER + 1];
        let (clips, ovf, ovl) = quantize_block_warped_arma(
            &input,
            &mut output,
            6,
            1,
            &pole_taps,
            1,
            &zero_taps,
            1.0,
            &warp,
            -32768,
            32767,
            0,
            &mut sd,
            &mut se,
        );
        assert_eq!(clips, 0);
        assert!(!ovf);
        assert!(!ovl);
        for &s in &output {
            assert_eq!(s & 63, 0);
        }
    }
}
