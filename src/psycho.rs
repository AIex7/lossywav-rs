use crate::fft::{Complex, RealFftPlan};
use crate::presets::QualityProfile;

/// Zwicker / Traunmüller frequency (Hz) to Bark critical band rate.
#[inline]
pub fn hz_to_bark(f: f64) -> f64 {
    13.0 * (0.00076 * f).atan() + 3.5 * (f / 7500.0).powi(2).atan()
}

/// Zwicker critical bandwidth (Hz) at frequency `f` (Hz).
#[inline]
pub fn critical_bandwidth_hz(f: f64) -> f64 {
    let f_khz = f * 0.001;
    25.0 + 75.0 * (1.0 + 1.4 * f_khz * f_khz).powf(0.69)
}

/// Calibrated ISO 226 / Terhardt Absolute Threshold of Hearing (dB SPL per critical band).
/// Uses Terhardt's ear-canal resonance curve up to 12 kHz and a conservative young-listener
/// ISO 226 roll-off above 12 kHz.
#[inline]
pub fn ath_spl_db(freq_hz: f64) -> f64 {
    let f_khz = (freq_hz * 0.001).clamp(0.02, 48.0);
    if f_khz <= 12.0 {
        3.64 * f_khz.powf(-0.8)
            - 6.5 * (-0.6 * (f_khz - 3.3).powi(2)).exp()
            + 1e-3 * f_khz.powi(4)
    } else {
        let base_12 = 3.64 * 12.0f64.powf(-0.8) + 1e-3 * 12.0f64.powi(4);
        let d = f_khz - 12.0;
        let rise = 1.6 * d + 0.35 * d * d + 0.055 * d * d * d;
        (base_12 + rise).min(120.0)
    }
}

/// Binaural Masking Level Difference (dB) for centered/correlated maskers vs. uncorrelated noise.
/// Peaks around 300–800 Hz (~10 dB) and fades smoothly above 1.5–3.0 kHz.
#[inline]
fn binaural_mld_db(freq_hz: f64) -> f64 {
    if freq_hz >= 3000.0 || freq_hz < 30.0 {
        0.0
    } else if freq_hz <= 800.0 {
        let t = ((freq_hz - 30.0) / 400.0).clamp(0.0, 1.0);
        5.0 + 5.0 * t
    } else {
        let t = (freq_hz - 800.0) / (3000.0 - 800.0);
        5.0 * (1.0 + (std::f64::consts::PI * t).cos())
    }
}

#[derive(Debug, Clone)]
pub struct BarkBand {
    pub bin_start: usize,
    pub bin_end: usize, // exclusive
    pub center_hz: f64,
    pub center_bark: f64,
    pub bark_lo: f64,
    pub bark_hi: f64,
    /// Ratio `bin_width_hz / critical_bandwidth_hz(center_hz)` converting 1-Bark threshold to per-bin PSD.
    pub bin_to_bark_ratio: f64,
    /// Tone-masking-noise offset (dB) before preset margin.
    pub tmn_db: f64,
    /// Whether this band lies within the strictly audited audible range `[20 Hz, upper_freq_limit]`.
    pub is_audible: bool,
    /// Precomputed absolute ATH threshold in linear normalized power per FFT bin.
    pub ath_bin_power: f64,
    /// Relative ATH shape (linear ratio >= 1.0 relative to 3.3 kHz sensitivity peak, capped at +28 dB)
    /// for scaling quiet-passage floating ATH ceilings without distorting ear-sensitivity shape.
    pub ath_rel_shape: f64,
    /// Precomputed binaural MLD linear attenuation factor (`<= 1.0`) when Side energy is tiny.
    pub mld_factor: f64,
    /// Index of the coarse short-window band that governs this long-window band's temporal envelope.
    pub coarse_band: usize,
}

pub const MAX_VERIFY_BANDS: usize = 28;

/// ~1-Bark audible band mapping for Stage 2 closed-loop realized-error verification.
#[derive(Debug, Clone, Copy)]
pub struct VerifyBand {
    pub mid_bin_start: usize,
    pub mid_bin_end: usize,
    pub long_bin_start: usize,
    pub long_bin_end: usize,
    /// Chi-squared 99.7th-percentile fluctuation allowance for finite-length white error.
    pub tol_factor: f64,
}

#[derive(Debug, Clone)]
pub struct CoarseBand {
    pub short_bin_start: usize,
    pub short_bin_end: usize,
    pub ath_band_power: f64,
}

#[derive(Debug, Clone, Copy)]
struct SpreadEntry {
    src: usize,
    /// Exact overlap fraction inside `+-0.5` Bark.
    in_frac: f64,
    /// Bark distance outside `+-0.5` Bark (`0.0` if inside or downward).
    up_dist: f64,
    /// Fixed downward spreading weight (`-27 dB/Bark`) when `dz < 0` (unused when `up_dist > 0`).
    down_weight: f64,
}

/// Immutable per-stream psychoacoustic configuration and lookup tables, shared across threads.
pub struct PsychoModel {
    pub sample_rate: u32,
    pub block_size: usize,
    pub long_fft: RealFftPlan,
    /// Strictly in-block `B`-sample FFT (zero leakage from neighboring blocks on fast edits/glitches).
    pub mid_fft: RealFftPlan,
    pub short_fft: RealFftPlan,
    pub upper_freq_limit_hz: f64,
    pub long_bands: Vec<BarkBand>,
    pub coarse_bands: Vec<CoarseBand>,
    pub verify_bands: Vec<VerifyBand>,
    /// Sparse level-dependent spreading weights (loud -14 dB/Bark vs quiet -24 dB/Bark upward).
    spread_rows: Vec<Vec<SpreadEntry>>,
    /// Maps each long FFT bin `0..=long_fft.len()/2` to its `long_bands` index.
    pub bin_to_band: Vec<usize>,
    /// Smooth transition factor in `[0, 1]` from audible (`0.0`) to ultrasonic shelf (`1.0`).
    pub ultra_blend: Vec<f64>,
    pub nmt_db: f64,
    pub masking_margin_db: f64,
    pub quiet_floor_ratio: f64,
    pub ultrasonic_shelf_linear: f64,
    pub pre_echo_strength: f64,
    pub mld_strength: f64,
}

/// Reusable per-thread workspace for zero-allocation psychoacoustic analysis.
pub struct PsychoScratch {
    pub long_input: Vec<f64>,
    pub long_win: Vec<f64>,
    pub long_scratch: Vec<Complex>,
    pub long_spec: Vec<Complex>,
    pub long_power_a: Vec<f64>,
    pub long_power_b: Vec<f64>,
    pub long_power_eff: Vec<f64>,
    pub long_power_mean: Vec<f64>,
    pub mid_input: Vec<f64>,
    pub mid_win: Vec<f64>,
    pub mid_scratch: Vec<Complex>,
    pub mid_spec: Vec<Complex>,
    pub mid_power: Vec<f64>,
    pub short_input: Vec<f64>,
    pub short_win: Vec<f64>,
    pub short_scratch: Vec<Complex>,
    pub short_spec: Vec<Complex>,
    pub short_power: Vec<f64>,
    pub band_energy: Vec<f64>,
    /// Per-band level-dependent upward spreading decay rate in nepers/Bark (`slope_up_db * ln(10)/10`).
    pub band_up_decay: Vec<f64>,
    pub spread_energy: Vec<f64>,
    pub band_tonality: Vec<f64>,
    pub coarse_fwd: Vec<f64>,
    pub coarse_min: Vec<f64>,
    pub coarse_sum: Vec<f64>,
    pub coarse_ratio: Vec<f64>,
    pub masking_bin: Vec<f64>,
    pub side_masking_bin: Vec<f64>,
    pub side_block_buf: Vec<f64>,
}

impl PsychoModel {
    pub fn new(sample_rate: u32, block_size: usize, profile: &QualityProfile) -> Self {
        let long_len = block_size * 2;
        let mid_len = block_size;
        let short_len = (block_size / 4).max(32);
        let long_fft = RealFftPlan::new(long_len);
        let mid_fft = RealFftPlan::new(mid_len);
        let short_fft = RealFftPlan::new(short_len);

        let fs = sample_rate as f64;
        let nyquist = 0.5 * fs;
        let upper_freq_limit_hz = profile.upper_freq_limit_hz.min(0.465 * fs);
        let df_long = fs / (long_len as f64);
        let df_short = fs / (short_len as f64);
        let num_long_bins = long_fft.num_bins();
        let num_short_bins = short_fft.num_bins();

        // 1. Build ~0.5-Bark partitions across long FFT bins 1..num_long_bins
        let mut long_bands = Vec::new();
        let mut bin_to_band = vec![0usize; num_long_bins];
        let mut bin = 1usize;
        while bin < num_long_bins {
            let start = bin;
            let z_start = hz_to_bark(start as f64 * df_long);
            let mut end = start + 1;
            while end < num_long_bins {
                let z_next = hz_to_bark(end as f64 * df_long);
                let step_bark = if (end as f64 * df_long) <= upper_freq_limit_hz + 2000.0 {
                    0.5
                } else {
                    1.0
                };
                if z_next - z_start >= step_bark {
                    break;
                }
                end += 1;
            }
            let f_lo = (start as f64 - 0.5).max(0.5) * df_long;
            let f_hi = (end as f64 - 0.5) * df_long;
            let center_hz = 0.5 * (f_lo + f_hi);
            let center_bark = hz_to_bark(center_hz);
            let cbw = critical_bandwidth_hz(center_hz);
            let bin_to_bark_ratio = (df_long / cbw).min(1.0);

            let ath_db = ath_spl_db(center_hz);
            let ath_1bark_dbfs = ath_db - profile.ath_ref_spl_db;
            let ath_1bark_lin = 0.5 * 10.0f64.powf(ath_1bark_dbfs / 10.0);
            let ath_bin_power = ath_1bark_lin * bin_to_bark_ratio;

            // Relative physiological ATH shape: flat (0 dB) across the sensitive 150 Hz - 12 kHz core
            // so quiet ambient/high-mid passages stay strictly protected, while respecting real ear
            // roll-off below 150 Hz and above 12 kHz so dead >16.5 kHz brickwall roll-offs never
            // hijack block bit depth.
            let edge_db = if center_hz < 150.0 {
                (ath_db - ath_spl_db(150.0)).clamp(0.0, 14.0)
            } else if center_hz > 12000.0 {
                (ath_db - ath_spl_db(12000.0)).clamp(0.0, 28.0)
            } else {
                0.0
            };
            let ath_rel_shape = 10.0f64.powf(edge_db / 10.0);

            let is_audible = center_hz >= 20.0 && f_lo <= upper_freq_limit_hz;
            let tmn_db = (15.5 + 0.55 * center_bark).min(28.0);
            let mld_db = binaural_mld_db(center_hz) * profile.mld_strength;
            let mld_factor = 10.0f64.powf(-mld_db / 10.0);

            let band_idx = long_bands.len();
            for k in start..end {
                bin_to_band[k] = band_idx;
            }
            long_bands.push(BarkBand {
                bin_start: start,
                bin_end: end,
                center_hz,
                center_bark,
                bark_lo: hz_to_bark(f_lo),
                bark_hi: hz_to_bark(f_hi),
                bin_to_bark_ratio,
                tmn_db,
                is_audible,
                ath_bin_power,
                ath_rel_shape,
                mld_factor,
                coarse_band: 0,
            });
            bin = end;
        }
        bin_to_band[0] = 0;

        // 2. Build coarse short-window bands (~1.5 Bark each) for temporal pre-echo analysis
        let mut coarse_bands = Vec::new();
        let mut sb = 1usize;
        while sb < num_short_bins {
            let start = sb;
            let z_start = hz_to_bark(start as f64 * df_short);
            let mut end = start + 1;
            while end < num_short_bins {
                let z_next = hz_to_bark(end as f64 * df_short);
                if z_next - z_start >= 1.5 {
                    break;
                }
                end += 1;
            }
            let center_hz = 0.5 * ((start as f64) + ((end - 1) as f64)) * df_short;
            let ath_dbfs = ath_spl_db(center_hz) - profile.ath_ref_spl_db;
            let ath_1bark = 0.5 * 10.0f64.powf(ath_dbfs / 10.0);
            let bw_ratio =
                (((end - start) as f64 * df_short) / critical_bandwidth_hz(center_hz)).max(0.25);
            coarse_bands.push(CoarseBand {
                short_bin_start: start,
                short_bin_end: end,
                ath_band_power: ath_1bark * bw_ratio,
            });
            sb = end;
        }

        for lb in &mut long_bands {
            let target_sb = ((lb.center_hz / df_short).round() as usize).clamp(1, num_short_bins - 1);
            let mut found = coarse_bands.len().saturating_sub(1);
            for (ci, cb) in coarse_bands.iter().enumerate() {
                if target_sb >= cb.short_bin_start && target_sb < cb.short_bin_end {
                    found = ci;
                    break;
                }
            }
            lb.coarse_band = found;
        }

        // 3. Precompute sparse level-dependent asymmetric critical-band spreading matrix.
        // Inside +-0.5 Bark: exact overlap fraction.
        // Outside +-0.5 Bark: downward -27 dB/Bark; upward level-dependent in exact dB/Bark
        // (-26 dB/Bark quiet .. -17.5 dB/Bark loud) — NEVER linearly blended in power!
        let nb = long_bands.len();
        let mut spread_rows = Vec::with_capacity(nb);
        for dst in 0..nb {
            let z_d = long_bands[dst].center_bark;
            let win_lo = z_d - 0.5;
            let win_hi = z_d + 0.5;
            let mut row = Vec::new();
            for src in 0..nb {
                let s_lo = long_bands[src].bark_lo;
                let s_hi = long_bands[src].bark_hi;
                let s_w = (s_hi - s_lo).max(1e-4);
                let overlap = (s_hi.min(win_hi) - s_lo.max(win_lo)).max(0.0);
                let in_frac = (overlap / s_w).min(1.0);

                let z_s = long_bands[src].center_bark;
                let dz = z_d - z_s;
                if in_frac >= 0.999 {
                    row.push(SpreadEntry {
                        src,
                        in_frac: 1.0,
                        up_dist: 0.0,
                        down_weight: 1.0,
                    });
                } else {
                    let dist = (dz.abs() - 0.5).max(0.0);
                    if dz >= 0.0 {
                        // Keep upward spreaders up to 3.6 Bark (at max loudness -18.5 dB/Bark, 3.6 Bark = -67 dB)
                        if dist <= 3.6 || in_frac > 1e-6 {
                            let fallback_w = if dist <= 0.0 { 1.0 } else { 0.0 };
                            row.push(SpreadEntry {
                                src,
                                in_frac,
                                up_dist: dist,
                                down_weight: fallback_w,
                            });
                        }
                    } else {
                        let t_down = 10.0f64.powf(-2.70 * dist);
                        let w_down = (in_frac + (1.0 - in_frac) * t_down).min(1.0);
                        if w_down >= 1e-6 {
                            row.push(SpreadEntry {
                                src,
                                in_frac: 0.0,
                                up_dist: 0.0,
                                down_weight: w_down,
                            });
                        }
                    }
                }
            }
            spread_rows.push(row);
        }

        // 4. Smooth raised-cosine ultrasonic transition curve starting at upper_freq_limit_hz
        let trans_width = (nyquist - upper_freq_limit_hz).clamp(1200.0, 2800.0);
        let mut ultra_blend = vec![0.0f64; num_long_bins];
        for k in 0..num_long_bins {
            let f = k as f64 * df_long;
            if f <= upper_freq_limit_hz {
                ultra_blend[k] = 0.0;
            } else if f >= upper_freq_limit_hz + trans_width {
                ultra_blend[k] = 1.0;
            } else {
                let t = (f - upper_freq_limit_hz) / trans_width;
                ultra_blend[k] = 0.5 * (1.0 - (std::f64::consts::PI * t).cos());
            }
        }

        // 4b. Build ~1.0-Bark audible verification bands on `mid_fft` for Stage 2 closed-loop check
        let nmb = mid_fft.num_bins();
        let df_mid = fs / (mid_len as f64);
        let mut verify_bands = Vec::with_capacity(MAX_VERIFY_BANDS);
        let mut mb = 1usize;
        while mb < nmb && verify_bands.len() < MAX_VERIFY_BANDS {
            let f_start = mb as f64 * df_mid;
            if f_start > upper_freq_limit_hz {
                break;
            }
            let z_start = hz_to_bark(f_start);
            let mut m_end = mb + 1;
            while m_end < nmb {
                let f_next = m_end as f64 * df_mid;
                if f_next > upper_freq_limit_hz {
                    break;
                }
                if hz_to_bark(f_next) - z_start >= 1.0 {
                    break;
                }
                m_end += 1;
            }
            let m_cnt = (m_end - mb) as f64;
            // Wilson-Hilferty ~98.6th percentile (z=2.2) of chi^2(d)/d for Hann-windowed white error
            let d = (1.5 * m_cnt).max(2.0);
            let wh = 1.0 - 2.0 / (9.0 * d) + 2.2 * (2.0 / (9.0 * d)).sqrt();
            let tol_factor = (wh * wh * wh).clamp(1.45, 3.8);
            let long_bin_start = (mb * 2).min(num_long_bins - 1);
            let long_bin_end = (m_end * 2).min(num_long_bins);
            verify_bands.push(VerifyBand {
                mid_bin_start: mb,
                mid_bin_end: m_end,
                long_bin_start,
                long_bin_end,
                tol_factor,
            });
            mb = m_end;
        }

        // Convert quiet-passage SNR target (dB below block broadband energy, spread over N/2 bins)
        // to per-bin floating ATH cap factor.
        let quiet_floor_ratio =
            10.0f64.powf(-profile.quiet_floor_snr_db / 10.0) / (long_len as f64 * 0.5);

        Self {
            sample_rate,
            block_size,
            long_fft,
            mid_fft,
            short_fft,
            upper_freq_limit_hz,
            long_bands,
            coarse_bands,
            verify_bands,
            spread_rows,
            bin_to_band,
            ultra_blend,
            nmt_db: 7.5,
            masking_margin_db: profile.masking_margin_db,
            quiet_floor_ratio,
            ultrasonic_shelf_linear: 10.0f64.powf(profile.ultrasonic_shelf_db / 10.0),
            pre_echo_strength: profile.pre_echo_strength,
            mld_strength: profile.mld_strength,
        }
    }

    pub fn make_scratch(&self) -> PsychoScratch {
        let nl = self.long_fft.len();
        let nlb = self.long_fft.num_bins();
        let nm = self.mid_fft.len();
        let nmb = self.mid_fft.num_bins();
        let ns = self.short_fft.len();
        let nsb = self.short_fft.num_bins();
        let nb = self.long_bands.len();
        let nc = self.coarse_bands.len();
        PsychoScratch {
            long_input: vec![0.0; nl],
            long_win: vec![0.0; nl],
            long_scratch: vec![Complex::default(); nl / 2],
            long_spec: vec![Complex::default(); nlb],
            long_power_a: vec![0.0; nlb],
            long_power_b: vec![0.0; nlb],
            long_power_eff: vec![0.0; nlb],
            long_power_mean: vec![0.0; nlb],
            mid_input: vec![0.0; nm],
            mid_win: vec![0.0; nm],
            mid_scratch: vec![Complex::default(); nm / 2],
            mid_spec: vec![Complex::default(); nmb],
            mid_power: vec![0.0; nmb],
            short_input: vec![0.0; ns],
            short_win: vec![0.0; ns],
            short_scratch: vec![Complex::default(); ns / 2],
            short_spec: vec![Complex::default(); nsb],
            short_power: vec![0.0; nsb],
            band_energy: vec![0.0; nb],
            band_up_decay: vec![0.0; nb],
            spread_energy: vec![0.0; nb],
            band_tonality: vec![0.0; nb],
            coarse_fwd: vec![0.0; nc],
            coarse_min: vec![0.0; nc],
            coarse_sum: vec![0.0; nc],
            coarse_ratio: vec![1.0; nc],
            masking_bin: vec![0.0; nlb],
            side_masking_bin: vec![0.0; nlb],
            side_block_buf: vec![0.0; nl + self.block_size],
        }
    }

    #[inline]
    fn fill_window_from_i32(channel: &[i32], origin: isize, inv_fs: f64, out: &mut [f64]) {
        let len = channel.len() as isize;
        let n = out.len() as isize;
        if origin >= 0 && origin + n <= len {
            let start = origin as usize;
            let src = &channel[start..start + out.len()];
            for i in 0..out.len() {
                out[i] = src[i] as f64 * inv_fs;
            }
        } else {
            for i in 0..out.len() {
                let idx = origin + i as isize;
                out[i] = if idx >= 0 && idx < len {
                    channel[idx as usize] as f64 * inv_fs
                } else {
                    0.0
                };
            }
        }
    }

    /// Computes per-bin psychoacoustic masking threshold `scratch.masking_bin[0..=N_long/2]`
    /// AND mean signal power spectrum `scratch.long_power_mean[0..=N_long/2]` for a single channel
    /// at block starting at sample `block_start`, with signal-adaptive quiet-passage ATH protection.
    pub fn analyze_channel_block(
        &self,
        channel: &[i32],
        block_start: usize,
        inv_fs: f64,
        eff_rms_norm: f64,
        scratch: &mut PsychoScratch,
    ) {
        let b = self.block_size as isize;
        let bs = block_start as isize;
        let nlb = self.long_fft.num_bins();

        // 1. Two overlapping long FFTs centered at 0.25*B and 0.75*B
        let start_a = bs - (3 * b) / 4;
        let start_b = bs - b / 4;

        Self::fill_window_from_i32(channel, start_a, inv_fs, &mut scratch.long_input);
        self.long_fft.windowed_power_spectrum(
            &scratch.long_input,
            true,
            &mut scratch.long_win,
            &mut scratch.long_scratch,
            &mut scratch.long_spec,
            &mut scratch.long_power_a,
        );

        Self::fill_window_from_i32(channel, start_b, inv_fs, &mut scratch.long_input);
        self.long_fft.windowed_power_spectrum(
            &scratch.long_input,
            true,
            &mut scratch.long_win,
            &mut scratch.long_scratch,
            &mut scratch.long_spec,
            &mut scratch.long_power_b,
        );

        // Conservative min of the two half-block spectra protects narrow half-block dips.
        for k in 0..nlb {
            let pa = scratch.long_power_a[k];
            let pb = scratch.long_power_b[k];
            scratch.long_power_eff[k] = pa.min(pb);
            scratch.long_power_mean[k] = 0.5 * (pa + pb);
        }

        // 1b. Strictly in-block B-sample FFT (zero leakage from neighboring blocks on rapid edits)
        Self::fill_window_from_i32(channel, bs, inv_fs, &mut scratch.mid_input);
        self.mid_fft.windowed_power_spectrum(
            &scratch.mid_input,
            true,
            &mut scratch.mid_win,
            &mut scratch.mid_scratch,
            &mut scratch.mid_spec,
            &mut scratch.mid_power,
        );

        // 2. Short-window temporal envelope (2 lookbehind hops + in-block hops) with forward masking
        let nc = self.coarse_bands.len();
        let hop = (self.short_fft.len() / 2).max(16) as isize;
        let num_in_block = ((b - self.short_fft.len() as isize) / hop + 1).max(1) as usize;

        scratch.coarse_fwd.fill(0.0);
        scratch.coarse_min.fill(f64::INFINITY);
        scratch.coarse_sum.fill(0.0);

        // Floating quiet-passage floor for short windows so pre-transient silence is never masked by a high ATH
        let block_e = eff_rms_norm * eff_rms_norm;
        let short_quiet_floor = (block_e * 1e-6).max(1e-13);

        const FWD_DECAY: f64 = 0.10; // -10 dB per ~1.45 ms hop

        for w in 0..(num_in_block + 2) {
            let w_origin = bs + (w as isize - 2) * hop;
            Self::fill_window_from_i32(channel, w_origin, inv_fs, &mut scratch.short_input);
            self.short_fft.windowed_power_spectrum(
                &scratch.short_input,
                true,
                &mut scratch.short_win,
                &mut scratch.short_scratch,
                &mut scratch.short_spec,
                &mut scratch.short_power,
            );

            for ci in 0..nc {
                let cb = &self.coarse_bands[ci];
                let mut e = 0.0;
                for k in cb.short_bin_start..cb.short_bin_end {
                    e += scratch.short_power[k];
                }
                let fwd = e.max(scratch.coarse_fwd[ci] * FWD_DECAY);
                scratch.coarse_fwd[ci] = fwd;

                if w >= 2 {
                    let band_floor = cb.ath_band_power.min(short_quiet_floor);
                    let eff = fwd.max(band_floor);
                    if eff < scratch.coarse_min[ci] {
                        scratch.coarse_min[ci] = eff;
                    }
                    scratch.coarse_sum[ci] += e.max(band_floor);
                }
            }
        }

        let inv_in_block = 1.0 / (num_in_block as f64);
        for ci in 0..nc {
            let mean_e = scratch.coarse_sum[ci] * inv_in_block;
            let raw_ratio = if mean_e > 1e-30 {
                (scratch.coarse_min[ci] / mean_e).clamp(1e-6, 1.0)
            } else {
                1.0
            };
            scratch.coarse_ratio[ci] = if self.pre_echo_strength >= 0.999 {
                raw_ratio
            } else {
                raw_ratio.powf(self.pre_echo_strength)
            };
        }

        // 3. Per-band energy, local tonality, spreading, and signal-adaptive floating ATH
        self.compute_masking_from_long_power(block_e, scratch);
    }

    fn compute_masking_from_long_power(&self, block_e: f64, scratch: &mut PsychoScratch) {
        let nb = self.long_bands.len();
        let nlb = self.long_fft.num_bins();

        let nmb = self.mid_fft.num_bins();

        for bi in 0..nb {
            let band = &self.long_bands[bi];
            let mut sum_long = 0.0;
            for k in band.bin_start..band.bin_end {
                sum_long += scratch.long_power_eff[k];
            }

            // Strictly in-block B-sample band energy prevents neighboring loud blocks from leaking
            // false masking into this block during rapid micro-edits/glitches (applied above 250 Hz
            // where the B-sample FFT has >= 2 bins per Bark).
            let sum = if band.center_hz >= 250.0 {
                let m_lo = (band.bin_start / 2).max(1).min(nmb - 1);
                let m_hi = ((band.bin_end + 1) / 2).max(m_lo + 1).min(nmb);
                let mut sum_mid = 0.0;
                for mk in m_lo..m_hi {
                    sum_mid += scratch.mid_power[mk];
                }
                // Scale proportionally if `mid` covers slightly wider bin span than `long`
                let span_ratio = ((band.bin_end - band.bin_start) as f64)
                    / (2.0 * (m_hi - m_lo) as f64);
                let mid_adj = sum_mid * span_ratio.min(1.0);
                sum_long.min(mid_adj * 1.15)
            } else {
                sum_long
            };
            scratch.band_energy[bi] = sum;

            // Per-band level-dependent upward spreading slope in EXACT dB/Bark (Terhardt / MPEG):
            // Quiet (<= 45 dB SPL = -51 dBFS): -26.0 dB/Bark;
            // Loud (96 dB SPL = 0 dBFS): -18.5 dB/Bark. Stored as positive nepers/Bark for fast exp().
            let band_dbfs = if sum > 1e-12 {
                10.0 * (sum * 2.0).log10()
            } else {
                -120.0
            };
            let spl_db = band_dbfs + 96.0;
            let slope_up_db = (26.0 - 0.145 * (spl_db - 45.0).max(0.0)).clamp(18.5, 26.0);
            scratch.band_up_decay[bi] = slope_up_db * (std::f64::consts::LN_10 / 10.0);

            // Tonality combining (a) wider-window SFM (>= 11 bins so Hann 3-bin mainlobe doesn't
            // hide low-freq tones) and (b) ISO/MPEG-style Hann-sidelobe-aware peak-to-floor ratio.
            let center = (band.bin_start + band.bin_end) / 2;
            let win_lo = band.bin_start.min(center.saturating_sub(5)).max(1);
            let win_hi = band.bin_end.max((center + 6).min(nlb));
            let cnt = (win_hi - win_lo) as f64;
            let mut arith = 0.0;
            let mut log_sum = 0.0;
            for k in win_lo..win_hi {
                let p = scratch.long_power_eff[k].max(1e-30);
                arith += p;
                log_sum += p.ln();
            }
            arith /= cnt;
            let sfm_db = if arith > 1e-29 {
                4.342944819032518 * (log_sum / cnt - arith.ln())
            } else {
                0.0
            };
            let ton_sfm = ((-sfm_db - 3.5) / 18.0).clamp(0.0, 1.0);

            // Peak-to-surrounding-floor ratio (excluding +-1 Hann mainlobe bins around peak)
            let mut pk_bin = band.bin_start;
            let mut pk_val = 0.0f64;
            for k in band.bin_start..band.bin_end {
                let p = scratch.long_power_eff[k];
                if p > pk_val {
                    pk_val = p;
                    pk_bin = k;
                }
            }
            let mut fl_sum = 0.0;
            let mut fl_cnt = 0usize;
            let left_lo = pk_bin.saturating_sub(6).max(1);
            let left_hi = pk_bin.saturating_sub(2);
            for k in left_lo..left_hi {
                fl_sum += scratch.long_power_eff[k];
                fl_cnt += 1;
            }
            let right_lo = (pk_bin + 2).min(nlb);
            let right_hi = (pk_bin + 7).min(nlb);
            for k in right_lo..right_hi {
                fl_sum += scratch.long_power_eff[k];
                fl_cnt += 1;
            }
            let ton_peak = if fl_cnt > 0 && pk_val > 1e-28 {
                let fl_mean = (fl_sum / fl_cnt as f64).max(1e-30);
                let pfr_db = 10.0 * (pk_val / fl_mean).log10();
                ((pfr_db - 7.5) / 14.0).clamp(0.0, 1.0)
            } else {
                0.0
            };
            scratch.band_tonality[bi] = ton_sfm.max(ton_peak);
        }

        // Floating ATH cap protects active quiet music (e.g. ambient passages at -45..-75 dBFS
        // where a listener may turn up volume) while letting true sub-floor 24-bit noise (<-100 dBFS)
        // still drop to absolute ATH.
        let sub_noise_floor = 1e-11; // ~-107 dBFS broadband power
        let floating_base = (block_e * self.quiet_floor_ratio).max(sub_noise_floor * 1e-3);

        for dst in 0..nb {
            let mut spread_e = 0.0;
            let mut tonality_num = 0.0;
            for entry in &self.spread_rows[dst] {
                let w = if entry.up_dist > 0.0 {
                    let t_up = (-entry.up_dist * scratch.band_up_decay[entry.src]).exp();
                    (entry.in_frac + (1.0 - entry.in_frac) * t_up).min(1.0)
                } else {
                    entry.down_weight
                };
                let contrib = scratch.band_energy[entry.src] * w;
                spread_e += contrib;
                tonality_num += contrib * scratch.band_tonality[entry.src];
            }
            let eff_tonality = if spread_e > 1e-30 {
                (tonality_num / spread_e).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let band = &self.long_bands[dst];
            let offset_db = eff_tonality * band.tmn_db
                + (1.0 - eff_tonality) * self.nmt_db
                + self.masking_margin_db;
            let mask_1bark = spread_e * 10.0f64.powf(-offset_db / 10.0);

            // Effective ATH: flat floating protection across the sensitive 150 Hz - 12 kHz core,
            // with physiological ear roll-off at extreme bass (<150 Hz) and treble (>12 kHz),
            // while 24-bit sub-noise-floor blocks (<-105 dBFS) compress cleanly to absolute ATH.
            let eff_ath = if band.is_audible && block_e > sub_noise_floor {
                band.ath_bin_power.min(floating_base * band.ath_rel_shape)
            } else {
                band.ath_bin_power
            };

            let temp_ratio = scratch.coarse_ratio[band.coarse_band];
            let mask_bin = (mask_1bark * band.bin_to_bark_ratio * temp_ratio).max(eff_ath);

            for k in band.bin_start..band.bin_end {
                scratch.masking_bin[k] = mask_bin;
            }
        }
        scratch.masking_bin[0] = scratch.masking_bin[1] * 4.0;
    }

    /// Applies lightweight Side-channel (`(L - R) / sqrt(2)`) binaural MLD protection below 3 kHz
    /// when Left and Right are strongly correlated (`0.55 < rho < 1.0`).
    pub fn apply_binaural_mld_protection(
        &self,
        left: &[i32],
        right: &[i32],
        block_start: usize,
        inv_fs: f64,
        scratch: &mut PsychoScratch,
    ) {
        if self.mld_strength <= 0.0 {
            return;
        }
        let b = self.block_size;
        let end = (block_start + b).min(left.len()).min(right.len());
        if end <= block_start {
            return;
        }

        let mut e_l = 0.0f64;
        let mut e_r = 0.0f64;
        let mut dot = 0.0f64;
        let mut diff_sq = 0.0f64;
        for i in block_start..end {
            let l = left[i] as f64;
            let r = right[i] as f64;
            e_l += l * l;
            e_r += r * r;
            dot += l * r;
            let d = l - r;
            diff_sq += d * d;
        }
        if diff_sq == 0.0 || e_l <= 0.0 || e_r <= 0.0 {
            return;
        }
        let corr = dot / (e_l * e_r).sqrt();
        if corr <= 0.55 {
            return;
        }

        let nl = self.long_fft.len();
        let origin = block_start as isize - (b as isize) / 2;
        let len = left.len().min(right.len()) as isize;
        let scale = inv_fs * std::f64::consts::FRAC_1_SQRT_2;
        for i in 0..nl {
            let idx = origin + i as isize;
            scratch.long_input[i] = if idx >= 0 && idx < len {
                let u = idx as usize;
                (left[u] - right[u]) as f64 * scale
            } else {
                0.0
            };
        }
        self.long_fft.windowed_power_spectrum(
            &scratch.long_input,
            true,
            &mut scratch.long_win,
            &mut scratch.long_scratch,
            &mut scratch.long_spec,
            &mut scratch.long_power_a,
        );

        let nb = self.long_bands.len();
        for bi in 0..nb {
            let band = &self.long_bands[bi];
            if band.center_hz >= 3000.0 {
                break;
            }
            let mut s_e = 0.0;
            for k in band.bin_start..band.bin_end {
                s_e += scratch.long_power_a[k];
            }
            let side_thresh_bin = (s_e
                * 10.0f64.powf(-(self.nmt_db + self.masking_margin_db) / 10.0)
                * band.bin_to_bark_ratio)
                .max(band.ath_bin_power);

            let corr_blend = ((corr - 0.55) / 0.40).clamp(0.0, 1.0);
            let mld_floor = 1.0 - corr_blend * (1.0 - band.mld_factor);

            for k in band.bin_start..band.bin_end {
                let chan_m = scratch.masking_bin[k];
                let mld_cap = side_thresh_bin.max(chan_m * mld_floor);
                if mld_cap < chan_m {
                    scratch.masking_bin[k] = mld_cap;
                }
            }
        }
    }

    /// Extracts compact per-band allowed noise power ceilings (`verify_bands`) for Stage 2
    /// closed-loop realized-error verification.
    pub fn extract_verify_thresholds(
        &self,
        masking_bin: &[f64],
        out: &mut [f32; MAX_VERIFY_BANDS],
    ) {
        for (vi, vb) in self.verify_bands.iter().enumerate() {
            let mut sum = 0.0f64;
            for k in vb.long_bin_start..vb.long_bin_end {
                sum += masking_bin[k];
            }
            out[vi] = (sum * vb.tol_factor) as f32;
        }
    }
}
