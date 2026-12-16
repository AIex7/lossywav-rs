use std::sync::Mutex;
use std::time::Instant;

use crate::audio::{default_block_size, AudioBuffer};
use crate::fft::Complex;
use crate::parallel::default_threads;
use crate::presets::QualityProfile;
use crate::psycho::{PsychoModel, PsychoScratch, MAX_VERIFY_BANDS};
use crate::shaper::{
    design_block_plan, quantize_block_warped_arma, BlockPlan, ShaperScratch, WarpTable,
    MAX_FILTER_ORDER, MAX_ZERO_ORDER,
};

#[derive(Debug, Clone)]
pub struct ProcessOptions {
    pub profile: QualityProfile,
    pub block_size: Option<usize>,
    pub shaping: bool,
    pub link_channels: bool,
    pub generate_correction: bool,
    pub num_threads: usize,
}

impl ProcessOptions {
    pub fn with_profile(profile: QualityProfile) -> Self {
        Self {
            profile,
            block_size: None,
            shaping: true,
            link_channels: false,
            generate_correction: false,
            num_threads: default_threads(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProcessStats {
    pub block_size: usize,
    pub num_blocks: usize,
    pub num_channels: usize,
    pub bits_removed_hist: [u64; 32],
    pub mean_bits_removed: f64,
    pub min_bits_removed: u8,
    pub max_bits_removed: u8,
    pub clip_retries: u64,
    pub mean_shaping_boost_db: f64,
    pub dsp_elapsed_secs: f64,
}

pub struct ProcessOutput {
    pub lossy: AudioBuffer,
    pub correction: Option<AudioBuffer>,
    pub stats: ProcessStats,
}

struct AnalysisWorkspace {
    psycho: PsychoScratch,
    shaper: ShaperScratch,
}

/// Processes an `AudioBuffer` through the two-stage parallel psychoacoustic bit-reduction
/// and adaptive noise-shaping engine.
pub fn process_audio(input: &AudioBuffer, opts: &ProcessOptions) -> Result<ProcessOutput, String> {
    let t0 = Instant::now();
    let num_channels = input.num_channels();
    let num_samples = input.num_samples();
    if num_channels == 0 {
        return Err("input audio has 0 channels".to_string());
    }
    if input.bits_per_sample < 8 || input.bits_per_sample > 32 {
        return Err(format!("unsupported bit depth: {}", input.bits_per_sample));
    }

    let block_size = opts
        .block_size
        .unwrap_or_else(|| default_block_size(input.sample_rate));
    if !block_size.is_power_of_two() || block_size < 128 || block_size > 2048 {
        return Err(format!(
            "block size must be a power of 2 in 128..=2048 (got {})",
            block_size
        ));
    }

    let num_blocks = if num_samples == 0 {
        0
    } else {
        (num_samples + block_size - 1) / block_size
    };

    let model = PsychoModel::new(input.sample_rate, block_size, &opts.profile);
    let warp_lambda = QualityProfile::warp_lambda_for_rate(input.sample_rate);
    let warp = WarpTable::new(model.long_fft.len(), warp_lambda);
    let inv_fs = 1.0 / input.full_scale();
    let min_val = input.min_sample();
    let max_val = input.max_sample();

    // =========================================================================
    // STAGE 1: Embarrassingly parallel psychoacoustic analysis & Bark-warped ARMA filter design
    // =========================================================================
    let total_plans = num_blocks * num_channels;
    let mut block_plans: Vec<BlockPlan> = vec![BlockPlan::default(); total_plans];
    let mut verify_thresh: Vec<[f32; MAX_VERIFY_BANDS]> =
        vec![[0.0f32; MAX_VERIFY_BANDS]; total_plans];
    let num_threads = opts.num_threads.max(1);

    if num_blocks > 0 {
        let model_ref = &model;
        let warp_ref = &warp;
        let profile_ref = &opts.profile;
        let blocks_per_worker = (num_blocks + num_threads - 1) / num_threads;
        let worker_stride = blocks_per_worker * num_channels;

        std::thread::scope(|scope| {
            for (worker_idx, (worker_plans, worker_vthresh)) in block_plans
                .chunks_mut(worker_stride)
                .zip(verify_thresh.chunks_mut(worker_stride))
                .enumerate()
            {
                let start_blk = worker_idx * blocks_per_worker;
                let worker_blocks = worker_plans.len() / num_channels;
                scope.spawn(move || {
                    let mut ws = AnalysisWorkspace {
                        psycho: model_ref.make_scratch(),
                        shaper: ShaperScratch::new(model_ref.long_fft.len(), block_size),
                    };

                    for local_b in 0..worker_blocks {
                        let blk = start_blk + local_b;
                        let sample_start = blk * block_size;
                        let sample_end = (sample_start + block_size).min(num_samples);
                        let len = sample_end - sample_start;

                        // Check if stereo block is bit-identical mono (L == R)
                        let exact_mono = num_channels == 2
                            && input.channels[0][sample_start..sample_end]
                                == input.channels[1][sample_start..sample_end];

                        let mut min_k_linked = u8::MAX;

                        for ch in 0..num_channels {
                            if exact_mono && ch == 1 {
                                let cloned = worker_plans[local_b * num_channels].clone();
                                min_k_linked = min_k_linked.min(cloned.bits_removed);
                                worker_plans[local_b * num_channels + ch] = cloned;
                                worker_vthresh[local_b * num_channels + ch] =
                                    worker_vthresh[local_b * num_channels];
                                continue;
                            }
                            let plan_slot = &mut worker_plans[local_b * num_channels + ch];
                            let vthresh_slot = &mut worker_vthresh[local_b * num_channels + ch];

                            let ch_slice = &input.channels[ch];
                            let blk_slice = &ch_slice[sample_start..sample_end];

                            // Compute block RMS and forward-masked sub-block minimum RMS (pre-echo guard)
                            let mut sum_sq = 0.0f64;
                            let mut any_nonzero = false;
                            for &s in blk_slice {
                                if s != 0 {
                                    any_nonzero = true;
                                }
                                let f = s as f64;
                                sum_sq += f * f;
                            }
                            if !any_nonzero {
                                *plan_slot = BlockPlan::default();
                                min_k_linked = 0;
                                continue;
                            }
                            let rms_raw = (sum_sq / (len.max(1) as f64)).sqrt();

                            // Sub-block (~1.45 ms) forward-masked minimum RMS to prevent pre-echo
                            // when a quiet segment precedes a sharp transient inside the same block.
                            let sub_len = (block_size / 8).max(32);
                            let mut eff_rms = rms_raw;
                            if len >= sub_len * 2 {
                                // Seed forward-masking energy from the final sub-block of previous block
                                let mut fwd_e = 0.0f64;
                                if sample_start >= sub_len {
                                    let prev_sub = &ch_slice[sample_start - sub_len..sample_start];
                                    let mut ps = 0.0;
                                    for &v in prev_sub {
                                        let f = v as f64;
                                        ps += f * f;
                                    }
                                    fwd_e = ps / sub_len as f64;
                                }
                                let mut min_sub_e = f64::INFINITY;
                                let mut off = 0;
                                while off + sub_len <= len {
                                    let mut ss = 0.0;
                                    for &v in &blk_slice[off..off + sub_len] {
                                        let f = v as f64;
                                        ss += f * f;
                                    }
                                    let cur_e = ss / sub_len as f64;
                                    // Forward masking decay (~-10 dB per 1.45 ms sub-block)
                                    let masked_e = cur_e.max(fwd_e * 0.10);
                                    fwd_e = masked_e;
                                    if masked_e < min_sub_e {
                                        min_sub_e = masked_e;
                                    }
                                    off += sub_len;
                                }
                                if min_sub_e.is_finite() {
                                    // Tight pre-echo guard (+2 dB tolerance for low-freq zero crossings)
                                    let min_sub_rms = min_sub_e.sqrt();
                                    eff_rms = rms_raw.min(min_sub_rms * 1.25);
                                }
                            }

                            model_ref.analyze_channel_block(
                                ch_slice,
                                sample_start,
                                inv_fs,
                                eff_rms * inv_fs,
                                &mut ws.psycho,
                            );

                            if num_channels == 2 && !exact_mono {
                                model_ref.apply_binaural_mld_protection(
                                    &input.channels[0],
                                    &input.channels[1],
                                    sample_start,
                                    inv_fs,
                                    &mut ws.psycho,
                                );
                            }

                            model_ref.extract_verify_thresholds(
                                &ws.psycho.masking_bin,
                                vthresh_slot,
                            );

                            let plan = design_block_plan(
                                model_ref,
                                warp_ref,
                                profile_ref,
                                input.bits_per_sample,
                                min_val,
                                max_val,
                                blk_slice,
                                eff_rms,
                                &ws.psycho.masking_bin,
                                opts.shaping,
                                &mut ws.shaper,
                            );
                            min_k_linked = min_k_linked.min(plan.bits_removed);
                            *plan_slot = plan;
                        }

                        if opts.link_channels && num_channels > 1 {
                            for ch in 0..num_channels {
                                let p = &mut worker_plans[local_b * num_channels + ch];
                                if p.bits_removed > min_k_linked {
                                    p.bits_removed = min_k_linked;
                                    if min_k_linked == 0 {
                                        p.pole_order = 0;
                                        p.zero_order = 0;
                                        p.total_boost = 1.0;
                                    }
                                }
                            }
                        }
                    }
                });
            }
        });
    }

    // =========================================================================
    // STAGE 2: Chunked parallel noise-shaped quantization with 1-block warmup
    //          (seamless filter state across every block boundary!)
    // =========================================================================
    let mut lossy_channels: Vec<Vec<i32>> = (0..num_channels)
        .map(|_| vec![0i32; num_samples])
        .collect();
    let mut corr_channels: Vec<Vec<i32>> = if opts.generate_correction {
        (0..num_channels)
            .map(|_| vec![0i32; num_samples])
            .collect()
    } else {
        Vec::new()
    };

    let stats_lock = Mutex::new(([0u64; 32], 0u64, 0.0f64, 0u64));

    // Chunk blocks so each chunk is large enough (~64 blocks = 32k samples) that 1-block warmup
    // overhead is < 1.5%, while saturating all cores across channels and chunks!
    let blocks_per_qchunk = (num_blocks / num_threads.max(1)).clamp(32, 256);
    let q_sample_chunk = blocks_per_qchunk * block_size;
    let max_clips = opts.profile.max_clips_per_block;
    let gen_corr = opts.generate_correction;
    let shaping_enabled = opts.shaping;
    let block_plans_ref = &block_plans;
    let verify_thresh_ref = &verify_thresh;
    let model_ref = &model;
    let warp_ref = &warp;

    std::thread::scope(|scope| {
        let mut corr_ch_iter = corr_channels.iter_mut();
        for (ch, out_ch) in lossy_channels.iter_mut().enumerate() {
            let in_ch = &input.channels[ch];
            let mut corr_iter_opt = if gen_corr {
                corr_ch_iter.next().map(|c| c.chunks_mut(q_sample_chunk))
            } else {
                None
            };

            for (chunk_idx, out_chunk) in out_ch.chunks_mut(q_sample_chunk).enumerate() {
                let corr_chunk = corr_iter_opt.as_mut().and_then(|it| it.next());
                let start_blk = chunk_idx * blocks_per_qchunk;
                let chunk_len = out_chunk.len();
                let chunk_blocks = (chunk_len + block_size - 1) / block_size;
                let stats_ref = &stats_lock;

                scope.spawn(move || {
                    let mut sd_state = [0.0f64; MAX_FILTER_ORDER + 1];
                    let mut se_state = [0.0f64; MAX_ZERO_ORDER + 1];
                    let mut prev_k: u8 = 0;
                    let mut prev_pole_taps = [0.0f64; MAX_FILTER_ORDER + 1];
                    let mut prev_zero_taps = [0.0f64; MAX_ZERO_ORDER + 1];
                    let mut prev_pole_order: usize = 0;
                    let mut prev_zero_order: usize = 0;

                    // Reusable scratch buffers for Stage 2 closed-loop realized-error verification
                    let nm = model_ref.mid_fft.len();
                    let nmb = model_ref.mid_fft.num_bins();
                    let mut mid_err = vec![0.0f64; nm];
                    let mut mid_win = vec![0.0f64; nm];
                    let mut mid_scratch = vec![Complex::default(); nm / 2];
                    let mut mid_spec = vec![Complex::default(); nmb];
                    let mut mid_power = vec![0.0f64; nmb];

                    // Pre-roll 1 preceding block to warm up exact ARMA all-pass states seamlessly!
                    if start_blk > 0 {
                        let prev_blk = start_blk - 1;
                        let ps = prev_blk * block_size;
                        let pe = (ps + block_size).min(num_samples);
                        let pplan = &block_plans_ref[prev_blk * num_channels + ch];
                        let mut dummy = [0i32; 2048];
                        let _ = quantize_block_warped_arma(
                            &in_ch[ps..pe],
                            &mut dummy[..(pe - ps)],
                            pplan.bits_removed,
                            pplan.pole_order as usize,
                            &pplan.pole_taps,
                            pplan.zero_order as usize,
                            &pplan.zero_taps,
                            1.0,
                            warp_ref,
                            min_val,
                            max_val,
                            0,
                            &mut sd_state,
                            &mut se_state,
                        );
                        prev_k = pplan.bits_removed;
                        prev_pole_taps = pplan.pole_taps;
                        prev_zero_taps = pplan.zero_taps;
                        prev_pole_order = pplan.pole_order as usize;
                        prev_zero_order = pplan.zero_order as usize;
                    }

                    let mut local_hist = [0u64; 32];
                    let mut local_retries = 0u64;
                    let mut local_boost_db_sum = 0.0f64;
                    let mut local_boost_cnt = 0u64;

                    let mut corr_slice_opt = corr_chunk;

                    for local_b in 0..chunk_blocks {
                        let blk = start_blk + local_b;
                        let local_s = local_b * block_size;
                        let local_e = (local_s + block_size).min(chunk_len);
                        let global_s = blk * block_size;
                        let global_e = global_s + (local_e - local_s);

                        let plan = &block_plans_ref[blk * num_channels + ch];
                        let vthresh = &verify_thresh_ref[blk * num_channels + ch];
                        let mut k = plan.bits_removed;
                        let mut tap_scale = 1.0f64;
                        let mut pole_order = plan.pole_order as usize;
                        let mut zero_order = plan.zero_order as usize;

                        // Spectral-cut damping when the shaping filter jumps abruptly across a
                        // micro-edit/transient boundary (k-step scaling applied inside retry loop).
                        if k == 0 {
                            sd_state.fill(0.0);
                            se_state.fill(0.0);
                        } else {
                            let mut damp = 1.0f64;
                            if prev_pole_order > 0 && pole_order > 0 {
                                let m_max = prev_pole_order.max(pole_order);
                                let mut diff_sq = 0.0f64;
                                for m in 1..=m_max {
                                    let d = plan.pole_taps[m] - prev_pole_taps[m];
                                    diff_sq += d * d;
                                }
                                let z_max = prev_zero_order.max(zero_order);
                                for m in 1..=z_max {
                                    let d = plan.zero_taps[m] - prev_zero_taps[m];
                                    diff_sq += d * d;
                                }
                                if diff_sq > 0.25 {
                                    damp /= 1.0 + 1.5 * (diff_sq - 0.25);
                                }
                            }
                            if damp < 0.999 {
                                for s in &mut sd_state[..=pole_order] {
                                    *s *= damp;
                                }
                                for s in &mut se_state[..=zero_order] {
                                    *s *= damp;
                                }
                            }
                        }

                        let saved_sd = sd_state;
                        let saved_se = se_state;
                        let in_blk = &in_ch[global_s..global_e];
                        let out_blk = &mut out_chunk[local_s..local_e];
                        let mut dither_seed: u64 = 0;
                        let mut tried_dither = false;
                        let mut verify_stepdowns: u8 = 0;

                        loop {
                            sd_state = saved_sd;
                            se_state = saved_se;
                            if k < prev_k && k > 0 {
                                let scale = 2.0f64.powi((k as i32) - (prev_k as i32));
                                for s in &mut sd_state[..=pole_order] {
                                    *s *= scale;
                                }
                                for s in &mut se_state[..=zero_order] {
                                    *s *= scale;
                                }
                            }
                            let (rclips, corr_ovf, overload) = quantize_block_warped_arma(
                                in_blk,
                                out_blk,
                                k,
                                pole_order,
                                &plan.pole_taps,
                                zero_order,
                                &plan.zero_taps,
                                tap_scale,
                                warp_ref,
                                min_val,
                                max_val,
                                dither_seed,
                                &mut sd_state,
                                &mut se_state,
                            );

                            let clip_bad = rclips > max_clips || corr_ovf || overload;
                            if clip_bad {
                                local_retries += 1;
                                if k == 0 {
                                    break;
                                }
                                // Graceful fallback: if shaping caused clipping or feedback overload,
                                // drop zeros or soften shaping first, then step down `k`.
                                if overload && (pole_order > 0 || zero_order > 0) {
                                    if zero_order > 0 {
                                        zero_order = 0;
                                    } else {
                                        pole_order = 0;
                                        tap_scale = 0.0;
                                    }
                                } else if !corr_ovf && (pole_order > 0 || zero_order > 0) && tap_scale > 0.6 {
                                    tap_scale = 0.5;
                                } else {
                                    k -= 1;
                                    tap_scale = 1.0;
                                    dither_seed = 0;
                                    tried_dither = false;
                                    if k == 0 {
                                        pole_order = 0;
                                        zero_order = 0;
                                    }
                                }
                                continue;
                            }

                            // Closed-loop realized-error psychoacoustic verification:
                            // Catches rare correlated tonal/limit-cycle spikes or abrupt boundary
                            // ringing that exceed the analytical white-error NTF prediction.
                            if shaping_enabled
                                && k > 0
                                && in_blk.len() == block_size
                                && verify_stepdowns < 2
                            {
                                for i in 0..block_size {
                                    mid_err[i] = (out_blk[i] - in_blk[i]) as f64 * inv_fs;
                                }
                                model_ref.mid_fft.windowed_power_spectrum(
                                    &mid_err,
                                    false,
                                    &mut mid_win,
                                    &mut mid_scratch,
                                    &mut mid_spec,
                                    &mut mid_power,
                                );
                                let mut violated = false;
                                for (vi, vb) in model_ref.verify_bands.iter().enumerate() {
                                    let limit = vthresh[vi] as f64;
                                    if limit <= 0.0 {
                                        continue;
                                    }
                                    let mut band_err = 0.0f64;
                                    for mk in vb.mid_bin_start..vb.mid_bin_end {
                                        band_err += mid_power[mk];
                                    }
                                    if band_err > limit {
                                        violated = true;
                                        break;
                                    }
                                }
                                if violated {
                                    local_retries += 1;
                                    if !tried_dither {
                                        // Deterministic block-only seed keeps bit-identical mono L==R!
                                        tried_dither = true;
                                        dither_seed = ((blk as u64)
                                            .wrapping_mul(0x9E3779B97F4A7C15)
                                            ^ 0xA0761D6478BD642F)
                                            | 1;
                                        continue;
                                    } else {
                                        k -= 1;
                                        verify_stepdowns += 1;
                                        tap_scale = 1.0;
                                        dither_seed = 0;
                                        tried_dither = false;
                                        if k == 0 {
                                            pole_order = 0;
                                            zero_order = 0;
                                        }
                                        continue;
                                    }
                                }
                            }

                            break;
                        }

                        prev_k = k;
                        prev_pole_taps = plan.pole_taps;
                        prev_zero_taps = plan.zero_taps;
                        prev_pole_order = pole_order;
                        prev_zero_order = zero_order;
                        local_hist[(k as usize).min(31)] += 1;
                        if k > 0 {
                            let eff_boost = if (pole_order == 0 && zero_order == 0) || tap_scale == 0.0 {
                                1.0
                            } else {
                                1.0 + (plan.total_boost - 1.0) * tap_scale * tap_scale
                            };
                            local_boost_db_sum += 10.0 * eff_boost.log10();
                            local_boost_cnt += 1;
                        }

                        if let Some(ref mut corr_buf) = corr_slice_opt {
                            let corr_blk = &mut corr_buf[local_s..local_e];
                            for i in 0..in_blk.len() {
                                corr_blk[i] = in_blk[i] - out_blk[i];
                            }
                        }
                    }

                    let mut g = stats_ref.lock().unwrap();
                    for b in 0..32 {
                        g.0[b] += local_hist[b];
                    }
                    g.1 += local_retries;
                    g.2 += local_boost_db_sum;
                    g.3 += local_boost_cnt;
                });
            }
        }
    });

    let (bits_hist, clip_retries, boost_db_sum, boost_cnt) = stats_lock.into_inner().unwrap();
    let total_cb = (num_blocks * num_channels) as u64;
    let mut sum_bits = 0u64;
    let mut min_b = 31u8;
    let mut max_b = 0u8;
    for b in 0..32 {
        if bits_hist[b] > 0 {
            sum_bits += (b as u64) * bits_hist[b];
            min_b = min_b.min(b as u8);
            max_b = max_b.max(b as u8);
        }
    }
    if total_cb == 0 {
        min_b = 0;
    }

    let stats = ProcessStats {
        block_size,
        num_blocks,
        num_channels,
        bits_removed_hist: bits_hist,
        mean_bits_removed: if total_cb > 0 {
            sum_bits as f64 / total_cb as f64
        } else {
            0.0
        },
        min_bits_removed: min_b,
        max_bits_removed: max_b,
        clip_retries,
        mean_shaping_boost_db: if boost_cnt > 0 {
            boost_db_sum / boost_cnt as f64
        } else {
            0.0
        },
        dsp_elapsed_secs: t0.elapsed().as_secs_f64(),
    };

    let lossy = AudioBuffer {
        sample_rate: input.sample_rate,
        bits_per_sample: input.bits_per_sample,
        channels: lossy_channels,
        flac_meta: input.clone_meta(),
    };

    let correction = if opts.generate_correction {
        Some(AudioBuffer {
            sample_rate: input.sample_rate,
            bits_per_sample: input.bits_per_sample,
            channels: corr_channels,
            flac_meta: None,
        })
    } else {
        None
    };

    Ok(ProcessOutput {
        lossy,
        correction,
        stats,
    })
}

/// Bit-exact reconstruction of the original PCM audio from a lossy output and its correction file.
pub fn merge_hybrid(lossy: &AudioBuffer, correction: &AudioBuffer) -> Result<AudioBuffer, String> {
    if lossy.sample_rate != correction.sample_rate {
        return Err(format!(
            "sample rate mismatch: lossy={} Hz vs correction={} Hz",
            lossy.sample_rate, correction.sample_rate
        ));
    }
    if lossy.bits_per_sample != correction.bits_per_sample {
        return Err(format!(
            "bit depth mismatch: lossy={}-bit vs correction={}-bit",
            lossy.bits_per_sample, correction.bits_per_sample
        ));
    }
    if lossy.num_channels() != correction.num_channels() {
        return Err(format!(
            "channel count mismatch: lossy={} vs correction={}",
            lossy.num_channels(),
            correction.num_channels()
        ));
    }
    if lossy.num_samples() != correction.num_samples() {
        return Err(format!(
            "sample count mismatch: lossy={} vs correction={}",
            lossy.num_samples(),
            correction.num_samples()
        ));
    }

    let min_v = lossy.min_sample() as i64;
    let max_v = lossy.max_sample() as i64;
    let ch = lossy.num_channels();
    let n = lossy.num_samples();
    let mut channels = Vec::with_capacity(ch);

    for c in 0..ch {
        let l = &lossy.channels[c];
        let d = &correction.channels[c];
        let mut out = vec![0i32; n];
        for i in 0..n {
            let s = (l[i] as i64) + (d[i] as i64);
            if s < min_v || s > max_v {
                return Err(format!(
                    "merged sample out of range at ch {} sample {}: {} (allowed {}..={})",
                    c, i, s, min_v, max_v
                ));
            }
            out[i] = s as i32;
        }
        channels.push(out);
    }

    Ok(AudioBuffer {
        sample_rate: lossy.sample_rate,
        bits_per_sample: lossy.bits_per_sample,
        channels,
        flac_meta: lossy.clone_meta(),
    })
}
