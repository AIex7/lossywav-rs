use crate::audio::AudioBuffer;
use crate::fft::{Complex, RealFftPlan};

/// Comprehensive objective and independent perceptual quality metrics comparing a processed
/// audio buffer against a lossless reference.
#[derive(Debug, Clone)]
pub struct QualityReport {
    pub lag_samples: isize,
    pub compared_samples: usize,
    pub fullband_snr_db: f64,
    pub audible_16k_snr_db: f64,
    pub audible_20k_snr_db: f64,
    pub itu468_snr_db: f64,
    pub side_audible_16k_snr_db: f64,
    pub residual_rms_dbfs: f64,
    pub residual_peak_dbfs: f64,
    pub residual_peak_lsb: i64,
    /// Independent Johnston/ISO 24-Bark psychoacoustic NMR metrics (more negative = better).
    pub iso_mean_nmr_db: f64,
    pub iso_maxband_mean_nmr_db: f64,
    pub iso_p99_nmr_db: f64,
    /// Percentage of active 2048-sample frames where any band in 20 Hz–18 kHz has NMR > 0 dB.
    pub iso_audible_frame_pct: f64,
    /// Segmental SNR in the ~5.8 ms window immediately preceding sharp attack transients.
    pub pre_echo_snr_db: f64,
    pub num_transients: usize,
    /// Residual RMS (dBFS) in 7 frequency bands:
    /// `[<200, 200-1k, 1k-5k, 5k-10k, 10k-16k, 16k-20k, >20k]`.
    pub band_residual_dbfs: [f64; 7],
    /// Sub-band SNR (dB) in the same 7 frequency bands.
    pub band_snr_db: [f64; 7],
}

/// Standard ITU-R BS.468-4 weighting magnitude squared at frequency `f` (Hz), normalized so W(1kHz) = 1.
fn itu468_weight_sq(f: f64) -> f64 {
    if f <= 1.0 {
        return 0.0;
    }
    let f2 = f * f;
    let f3 = f2 * f;
    let f4 = f2 * f2;
    let f5 = f4 * f;
    let f6 = f4 * f2;

    let h1 = -4.737338981378384e-24 * f6 + 2.043828333606125e-15 * f4 - 1.363894795463638e-7 * f2 + 1.0;
    let h2 = 1.306612257412824e-19 * f5 - 2.118150887518656e-11 * f3 + 5.559488023498642e-4 * f;
    let r = (1.246332637532143e-4 * f) / (h1 * h1 + h2 * h2).sqrt();
    // Normalize to 1 kHz (where 18.2 * r ~ 1.0)
    let w = 18.2 * r;
    w * w
}

/// Standard Zwicker 24-Bark band edges (Hz) up to 20 kHz.
const ZWICKER_EDGES_HZ: [f64; 26] = [
    20.0, 100.0, 200.0, 300.0, 400.0, 510.0, 630.0, 770.0, 920.0, 1080.0, 1270.0, 1480.0, 1720.0,
    2000.0, 2320.0, 2700.0, 3150.0, 3700.0, 4400.0, 5300.0, 6400.0, 7700.0, 9500.0, 12000.0,
    15500.0, 20000.0,
];

/// Classic Terhardt ATH (dB SPL) used in Johnston / ISO psychoacoustic evaluation.
fn terhardt_ath_spl(f_hz: f64) -> f64 {
    let f = (f_hz * 0.001).clamp(0.02, 22.0);
    (3.64 * f.powf(-0.8) - 6.5 * (-0.6 * (f - 3.3).powi(2)).exp() + 1e-3 * f.powi(4)).min(120.0)
}

/// Classic Schroeder spreading function (Johnston 1988).
fn schroeder_spread_linear(dz_bark: f64) -> f64 {
    let x = dz_bark + 0.474;
    let db = 15.81 + 7.5 * x - 17.5 * (1.0 + x * x).sqrt();
    10.0f64.powf(db / 10.0)
}

/// Finds the optimal integer sample lag `lag` such that `test[i + lag] ≈ reference[i]`.
/// Fast O(1) shortcut when already aligned (lag 0), falling back to cross-correlation search
/// over `-4096..=4096` (essential for AAC encoder priming delay alignment!).
pub fn find_alignment_lag(reference: &AudioBuffer, test: &AudioBuffer) -> isize {
    let n_ref = reference.num_samples();
    let n_test = test.num_samples();
    if n_ref < 4096 || n_test < 4096 {
        return 0;
    }

    let r0 = &reference.channels[0];
    let t0 = &test.channels[0];
    let inv_r = 1.0 / reference.full_scale();
    let inv_t = 1.0 / test.full_scale();

    // Pick a high-energy 16384-sample window near the middle of the track
    let seg_len = 16384usize.min(n_ref / 2).min(n_test / 2);
    let mid = (n_ref.min(n_test) / 2).saturating_sub(seg_len / 2).max(4096);
    if mid + seg_len + 4096 >= n_ref.min(n_test) {
        return 0;
    }

    // Quick check at lag = 0
    let corr_at = |lag: isize| -> f64 {
        let mut dot = 0.0f64;
        let mut er = 0.0f64;
        let mut et = 0.0f64;
        for i in 0..seg_len {
            let rv = r0[mid + i] as f64 * inv_r;
            let tv = t0[(mid as isize + i as isize + lag) as usize] as f64 * inv_t;
            dot += rv * tv;
            er += rv * rv;
            et += tv * tv;
        }
        if er > 1e-18 && et > 1e-18 {
            dot / (er * et).sqrt()
        } else {
            0.0
        }
    };

    if corr_at(0) > 0.995 {
        return 0;
    }

    // Coarse-to-fine search over [-4096, +4096]
    let mut best_lag = 0isize;
    let mut best_c = -2.0f64;
    let mut lag = -4096isize;
    while lag <= 4096 {
        let c = corr_at(lag);
        if c > best_c {
            best_c = c;
            best_lag = lag;
        }
        lag += 8;
    }
    let refine_lo = (best_lag - 16).max(-4096);
    let refine_hi = (best_lag + 16).min(4096);
    for l in refine_lo..=refine_hi {
        let c = corr_at(l);
        if c > best_c {
            best_c = c;
            best_lag = l;
        }
    }
    best_lag
}

/// Evaluates a processed audio buffer against a lossless reference using independent objective
/// and psychoacoustic metrics.
pub fn evaluate_quality(
    reference: &AudioBuffer,
    test: &AudioBuffer,
    auto_align: bool,
) -> Result<QualityReport, String> {
    if reference.sample_rate != test.sample_rate {
        return Err(format!(
            "sample rate mismatch: ref={} vs test={}",
            reference.sample_rate, test.sample_rate
        ));
    }
    if reference.num_channels() != test.num_channels() {
        return Err("channel count mismatch".to_string());
    }

    let lag = if auto_align {
        find_alignment_lag(reference, test)
    } else {
        0
    };

    let ref_start: usize = if lag < 0 { (-lag) as usize } else { 0 };
    let test_start: usize = if lag > 0 { lag as usize } else { 0 };
    let avail_ref = reference.num_samples().saturating_sub(ref_start);
    let avail_test = test.num_samples().saturating_sub(test_start);
    let n = avail_ref.min(avail_test);
    if n < 2048 {
        return Err("audio too short for spectral quality analysis".to_string());
    }

    let ch = reference.num_channels();
    let inv_r = 1.0 / reference.full_scale();
    let inv_t = 1.0 / test.full_scale();
    let ref_fs = reference.full_scale();

    // 1. Time-domain full-band SNR & peak residual
    let mut sig_sq_total = 0.0f64;
    let mut err_sq_total = 0.0f64;
    let mut peak_err_norm = 0.0f64;
    let mut peak_err_lsb = 0i64;

    for c in 0..ch {
        let r = &reference.channels[c][ref_start..ref_start + n];
        let t = &test.channels[c][test_start..test_start + n];
        for i in 0..n {
            let rv = r[i] as f64 * inv_r;
            let tv = t[i] as f64 * inv_t;
            let e = tv - rv;
            sig_sq_total += rv * rv;
            err_sq_total += e * e;
            let ae = e.abs();
            if ae > peak_err_norm {
                peak_err_norm = ae;
            }
            let lsb = (ae * ref_fs).round() as i64;
            if lsb > peak_err_lsb {
                peak_err_lsb = lsb;
            }
        }
    }

    let fullband_snr_db = if err_sq_total > 1e-30 {
        10.0 * (sig_sq_total / err_sq_total).log10()
    } else {
        200.0
    };
    let residual_rms_dbfs = if err_sq_total > 1e-30 {
        10.0 * ((err_sq_total / (n * ch) as f64) / 0.5).log10()
    } else {
        -200.0
    };
    let residual_peak_dbfs = if peak_err_norm > 1e-15 {
        20.0 * peak_err_norm.log10()
    } else {
        -200.0
    };

    // 2. Spectral analysis + ITU-R BS.468 + Independent 24-Bark Johnston/ISO NMR (2048-pt Hann, 50% hop)
    let fft_len = if reference.sample_rate > 64_000 { 4096 } else { 2048 };
    let hop = fft_len / 2;
    let fft = RealFftPlan::new(fft_len);
    let nbins = fft.num_bins();
    let df = reference.sample_rate as f64 / fft_len as f64;

    let itu_w: Vec<f64> = (0..nbins).map(|k| itu468_weight_sq(k as f64 * df)).collect();

    // 7 diagnostic frequency bands
    const DIAG_EDGES: [f64; 8] = [0.0, 200.0, 1000.0, 5000.0, 10000.0, 16000.0, 20000.0, 1e9];
    let mut diag_sig = [0.0f64; 7];
    let mut diag_err = [0.0f64; 7];

    let mut sig_16k = 0.0f64;
    let mut err_16k = 0.0f64;
    let mut sig_20k = 0.0f64;
    let mut err_20k = 0.0f64;
    let mut sig_468 = 0.0f64;
    let mut err_468 = 0.0f64;

    // Precompute independent 25-band Zwicker partition & spreading matrix
    let mut z_bins: Vec<(usize, usize, f64, f64)> = Vec::new(); // (start, end, bark_idx, ath_band_lin)
    const ISO_REF_SPL: f64 = 96.0;
    for b in 0..(ZWICKER_EDGES_HZ.len() - 1) {
        let f_lo = ZWICKER_EDGES_HZ[b];
        let f_hi = ZWICKER_EDGES_HZ[b + 1];
        if f_lo >= 0.49 * reference.sample_rate as f64 {
            break;
        }
        let s = ((f_lo / df).ceil() as usize).max(1);
        let e = (((f_hi / df).ceil() as usize).min(nbins)).max(s + 1);
        if s >= nbins {
            break;
        }
        let fc = 0.5 * (f_lo + f_hi.min(0.5 * reference.sample_rate as f64));
        let ath_dbfs = terhardt_ath_spl(fc) - ISO_REF_SPL;
        let ath_lin = 0.5 * 10.0f64.powf(ath_dbfs / 10.0);
        z_bins.push((s, e.min(nbins), b as f64 + 0.5, ath_lin));
    }
    let nz = z_bins.len();
    let mut z_spread = vec![vec![0.0f64; nz]; nz];
    let mut z_spread_norm = vec![0.0f64; nz];
    for i in 0..nz {
        let mut s = 0.0;
        for j in 0..nz {
            let w = schroeder_spread_linear(z_bins[i].2 - z_bins[j].2);
            z_spread[i][j] = w;
            s += w;
        }
        z_spread_norm[i] = s.max(1e-12);
    }

    let mut r_frame = vec![0.0; fft_len];
    let mut e_frame = vec![0.0; fft_len];
    let mut win_buf = vec![0.0; fft_len];
    let mut sc = vec![Complex::default(); fft_len / 2];
    let mut sp = vec![Complex::default(); nbins];
    let mut p_sig = vec![0.0; nbins];
    let mut p_err = vec![0.0; nbins];

    let mut z_sig = vec![0.0; nz];
    let mut z_err = vec![0.0; nz];

    let mut frame_mean_nmrs_db: Vec<f64> = Vec::new();
    let mut frame_max_nmrs_db: Vec<f64> = Vec::new();
    let mut audible_frames = 0usize;
    let mut active_frames = 0usize;
    let mut total_spec_frames = 0usize;

    let num_frames = (n - fft_len) / hop + 1;
    // Limit frame stride on huge files? No — 2048-pt FFT in Rust is ~40 microseconds/frame,
    // so a 5-minute stereo song (25k frames) takes only ~0.4 seconds! Run ALL frames!
    for c in 0..ch {
        let r = &reference.channels[c][ref_start..ref_start + n];
        let t = &test.channels[c][test_start..test_start + n];
        for f_idx in 0..num_frames {
            let off = f_idx * hop;
            let mut frame_e = 0.0;
            for i in 0..fft_len {
                let rv = r[off + i] as f64 * inv_r;
                let tv = t[off + i] as f64 * inv_t;
                r_frame[i] = rv;
                e_frame[i] = tv - rv;
                frame_e += rv * rv;
            }
            fft.windowed_power_spectrum(&r_frame, false, &mut win_buf, &mut sc, &mut sp, &mut p_sig);
            fft.windowed_power_spectrum(&e_frame, false, &mut win_buf, &mut sc, &mut sp, &mut p_err);
            total_spec_frames += 1;

            // Accumulate band & weighted SNRs
            for k in 1..nbins {
                let freq = k as f64 * df;
                let ps = p_sig[k];
                let pe = p_err[k];
                if freq >= 20.0 && freq <= 16000.0 {
                    sig_16k += ps;
                    err_16k += pe;
                }
                if freq >= 20.0 && freq <= 20000.0 {
                    sig_20k += ps;
                    err_20k += pe;
                }
                sig_468 += ps * itu_w[k];
                err_468 += pe * itu_w[k];

                for b in 0..7 {
                    if freq >= DIAG_EDGES[b] && freq < DIAG_EDGES[b + 1] {
                        diag_sig[b] += ps;
                        diag_err[b] += pe;
                        break;
                    }
                }
            }

            // Skip completely silent frames (<-85 dBFS) from NMR stats
            if frame_e / (fft_len as f64) < 1e-9 {
                continue;
            }
            active_frames += 1;

            // Independent Johnston 24-Bark NMR (bands up to 18 kHz)
            let mut log_sum = 0.0;
            let mut arith_sum = 0.0;
            let mut sfm_cnt = 0usize;
            for k in 1..nbins {
                let freq = k as f64 * df;
                if freq > 18000.0 {
                    break;
                }
                let p = p_sig[k].max(1e-30);
                log_sum += p.ln();
                arith_sum += p;
                sfm_cnt += 1;
            }
            let sfm_db = if sfm_cnt > 0 && arith_sum > 1e-28 {
                4.342944819032518 * (log_sum / sfm_cnt as f64 - (arith_sum / sfm_cnt as f64).ln())
            } else {
                0.0
            };
            let alpha = (sfm_db / -60.0).clamp(0.0, 1.0);

            for b in 0..nz {
                let (s, e, _, _) = z_bins[b];
                let mut es = 0.0;
                let mut ee = 0.0;
                for k in s..e {
                    es += p_sig[k];
                    ee += p_err[k];
                }
                z_sig[b] = es;
                z_err[b] = ee;
            }

            let mut nmr_lin_sum = 0.0;
            let mut nmr_max_lin = 0.0f64;
            let mut audited_bands = 0usize;
            for b in 0..nz {
                // Audit up to 18 kHz (first 24 bands)
                let f_lo = ZWICKER_EDGES_HZ[b];
                if f_lo >= 16000.0 {
                    break;
                }
                let mut c_b = 0.0;
                for j in 0..nz {
                    c_b += z_sig[j] * z_spread[b][j];
                }
                let offset_db = alpha * (14.5 + z_bins[b].2) + (1.0 - alpha) * 5.5;
                let t_mask = (c_b / z_spread_norm[b]) * 10.0f64.powf(-offset_db / 10.0);
                let t_eff = t_mask.max(z_bins[b].3);
                let band_nmr = z_err[b] / t_eff.max(1e-30);
                nmr_lin_sum += band_nmr;
                if band_nmr > nmr_max_lin {
                    nmr_max_lin = band_nmr;
                }
                audited_bands += 1;
            }
            if audited_bands > 0 {
                let mean_nmr = (nmr_lin_sum / audited_bands as f64).max(1e-12);
                let max_nmr = nmr_max_lin.max(1e-12);
                frame_mean_nmrs_db.push(10.0 * mean_nmr.log10());
                frame_max_nmrs_db.push(10.0 * max_nmr.log10());
                if max_nmr > 1.0 {
                    audible_frames += 1;
                }
            }
        }
    }

    // 3. Stereo Side-channel (L - R) audible SNR (20 Hz - 16 kHz)
    let mut side_audible_16k_snr_db = fullband_snr_db;
    if ch == 2 {
        let mut s_sig = 0.0f64;
        let mut s_err = 0.0f64;
        let rl = &reference.channels[0][ref_start..ref_start + n];
        let rr = &reference.channels[1][ref_start..ref_start + n];
        let tl = &test.channels[0][test_start..test_start + n];
        let tr = &test.channels[1][test_start..test_start + n];
        for f_idx in 0..num_frames {
            let off = f_idx * hop;
            for i in 0..fft_len {
                let rs = (rl[off + i] - rr[off + i]) as f64 * inv_r * std::f64::consts::FRAC_1_SQRT_2;
                let ts = (tl[off + i] - tr[off + i]) as f64 * inv_t * std::f64::consts::FRAC_1_SQRT_2;
                r_frame[i] = rs;
                e_frame[i] = ts - rs;
            }
            fft.windowed_power_spectrum(&r_frame, false, &mut win_buf, &mut sc, &mut sp, &mut p_sig);
            fft.windowed_power_spectrum(&e_frame, false, &mut win_buf, &mut sc, &mut sp, &mut p_err);
            for k in 1..nbins {
                let freq = k as f64 * df;
                if freq >= 20.0 && freq <= 16000.0 {
                    s_sig += p_sig[k];
                    s_err += p_err[k];
                }
            }
        }
        side_audible_16k_snr_db = if s_err > 1e-30 {
            10.0 * (s_sig / s_err).log10()
        } else {
            200.0
        };
    }

    // 4. Pre-Echo Transient Segmental SNR (~2.9 ms windows)
    let tr_win = if reference.sample_rate > 64_000 { 256 } else { 128 };
    let num_tr = n / tr_win;
    let mut pre_echo_snr_sum = 0.0f64;
    let mut num_transients = 0usize;
    if num_tr > 4 {
        for c in 0..ch {
            let r = &reference.channels[c][ref_start..ref_start + n];
            let t = &test.channels[c][test_start..test_start + n];
            let mut win_sig = vec![0.0f64; num_tr];
            let mut win_err = vec![0.0f64; num_tr];
            for w in 0..num_tr {
                let s = w * tr_win;
                let mut es = 0.0;
                let mut ee = 0.0;
                for i in s..(s + tr_win) {
                    let rv = r[i] as f64 * inv_r;
                    let tv = t[i] as f64 * inv_t;
                    let d = tv - rv;
                    es += rv * rv;
                    ee += d * d;
                }
                win_sig[w] = es / tr_win as f64;
                win_err[w] = ee / tr_win as f64;
            }
            for w in 2..num_tr {
                let prev_e = 0.5 * (win_sig[w - 2] + win_sig[w - 1]);
                // Sharp attack: >12 dB (16x) power jump and peak above -38 dBFS
                if win_sig[w] > 1.5e-4 && win_sig[w] > prev_e * 16.0 && prev_e > 1e-9 {
                    let pre_err = 0.5 * (win_err[w - 2] + win_err[w - 1]);
                    let snr = if pre_err > 1e-24 {
                        10.0 * (prev_e / pre_err).log10()
                    } else {
                        120.0
                    };
                    pre_echo_snr_sum += snr.clamp(-20.0, 120.0);
                    num_transients += 1;
                }
            }
        }
    }
    let audible_16k_snr_db = if err_16k > 1e-30 {
        10.0 * (sig_16k / err_16k).log10()
    } else {
        200.0
    };
    let audible_20k_snr_db = if err_20k > 1e-30 {
        10.0 * (sig_20k / err_20k).log10()
    } else {
        200.0
    };
    let itu468_snr_db = if err_468 > 1e-30 {
        10.0 * (sig_468 / err_468).log10()
    } else {
        200.0
    };
    let pre_echo_snr_db = if num_transients > 0 {
        pre_echo_snr_sum / num_transients as f64
    } else {
        audible_16k_snr_db
    };

    let iso_mean_nmr_db = if !frame_mean_nmrs_db.is_empty() {
        frame_mean_nmrs_db.iter().sum::<f64>() / frame_mean_nmrs_db.len() as f64
    } else {
        -100.0
    };
    let iso_maxband_mean_nmr_db = if !frame_max_nmrs_db.is_empty() {
        frame_max_nmrs_db.iter().sum::<f64>() / frame_max_nmrs_db.len() as f64
    } else {
        -100.0
    };
    frame_max_nmrs_db.sort_by(|a, b| a.total_cmp(b));
    let iso_p99_nmr_db = if !frame_max_nmrs_db.is_empty() {
        let idx = ((frame_max_nmrs_db.len() as f64 * 0.99) as usize)
            .min(frame_max_nmrs_db.len() - 1);
        frame_max_nmrs_db[idx]
    } else {
        -100.0
    };
    let iso_audible_frame_pct = if active_frames > 0 {
        100.0 * (audible_frames as f64) / (active_frames as f64)
    } else {
        0.0
    };

    let mut band_residual_dbfs = [-200.0f64; 7];
    let mut band_snr_db = [200.0f64; 7];
    let inv_frames = 1.0 / (total_spec_frames.max(1) as f64);
    for b in 0..7 {
        let e_avg = diag_err[b] * inv_frames;
        if e_avg > 1e-30 {
            band_residual_dbfs[b] = 10.0 * (e_avg / 0.5).log10();
        }
        if diag_err[b] > 1e-30 && diag_sig[b] > 1e-30 {
            band_snr_db[b] = 10.0 * (diag_sig[b] / diag_err[b]).log10();
        }
    }

    Ok(QualityReport {
        lag_samples: lag,
        compared_samples: n,
        fullband_snr_db,
        audible_16k_snr_db,
        audible_20k_snr_db,
        itu468_snr_db,
        side_audible_16k_snr_db,
        residual_rms_dbfs,
        residual_peak_dbfs,
        residual_peak_lsb: peak_err_lsb,
        iso_mean_nmr_db,
        iso_maxband_mean_nmr_db,
        iso_p99_nmr_db,
        iso_audible_frame_pct,
        pre_echo_snr_db,
        num_transients,
        band_residual_dbfs,
        band_snr_db,
    })
}
