/// Quality presets and continuous `-q` mapping (`-7.5` = mini .. `10.0` = archival).
#[derive(Debug, Clone, Copy)]
pub struct QualityProfile {
    pub name: &'static str,
    pub quality: f64,
    /// Additional safety margin added to psychoacoustic masking offsets (dB).
    /// Higher = stricter masking (lower NMR, higher bitrate).
    pub masking_margin_db: f64,
    /// Assumed playback SPL (dB SPL) of a 0 dBFS full-scale sine wave for absolute ATH calibration.
    pub ath_ref_spl_db: f64,
    /// Minimum quiet-passage SNR headroom (dB) enforced by the floating ATH ceiling on active
    /// quiet music (protects ambient/quiet passages when listeners turn up volume, while still
    /// allowing 24-bit sub-noise-floor reduction below ~-105 dBFS).
    pub quiet_floor_snr_db: f64,
    /// Upper audible frequency limit (Hz) strictly protected by psychoacoustic NMR checks
    /// (automatically clamped to `0.465 * sample_rate`).
    pub upper_freq_limit_hz: f64,
    /// Minimum dynamic bits to keep relative to sub-block RMS (`floor(log2(rms)) - min_bits_keep`).
    pub dynamic_min_bits_keep: f64,
    /// Static minimum bits to retain out of full-scale bit depth.
    pub static_min_bits_keep: u32,
    /// Maximum allowed total broadband noise amplification of the shaping filter (dB).
    pub max_shaping_boost_db: f64,
    /// Ultrasonic shelf cap above in-band masking level (dB) when constructing the shaping target.
    pub ultrasonic_shelf_db: f64,
    /// Base Tikhonov diagonal loading (regularization) for warped Levinson-Durbin filter design.
    pub base_regularization: f64,
    /// Minimum spare NMR headroom (dB) retained when relaxing shaping for FLAC bitrate reduction.
    pub rd_relax_margin_db: f64,
    /// Maximum allowed non-extant rounding clips per channel per block before reducing shaping/bits.
    pub max_clips_per_block: usize,
    /// Binaural MLD protection strength (0.0 = off, 1.0 = full MLD up to 10 dB below 2 kHz).
    pub mld_strength: f64,
    /// Pre-echo temporal protection strength (0.0 = off, 1.0 = full short-window minimum).
    pub pre_echo_strength: f64,
    /// Base Bark-warped FIR filter order at 44.1/48 kHz (scaled gently for 88.2/96+ kHz).
    pub base_filter_order: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PresetName {
    Mini,
    Compact,
    Portable,
    Economic,
    Standard,
    High,
    Transparent,
    Archival,
}

impl PresetName {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "m" | "mini" | "tiny" | "ultracompact" => Some(Self::Mini),
            "x" | "compact" | "extraportable" => Some(Self::Compact),
            "p" | "portable" => Some(Self::Portable),
            "c" | "eco" | "economic" => Some(Self::Economic),
            "s" | "std" | "standard" | "default" => Some(Self::Standard),
            "h" | "high" => Some(Self::High),
            "e" | "t" | "transparent" | "extreme" => Some(Self::Transparent),
            "i" | "a" | "archival" | "insane" => Some(Self::Archival),
            _ => None,
        }
    }

    pub fn quality_value(self) -> f64 {
        match self {
            Self::Mini => -7.5,
            Self::Compact => -5.0,
            Self::Portable => -2.5,
            Self::Economic => 0.0,
            Self::Standard => 2.5,
            Self::High => 5.0,
            Self::Transparent => 7.5,
            Self::Archival => 10.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Mini => "mini",
            Self::Compact => "compact",
            Self::Portable => "portable",
            Self::Economic => "economic",
            Self::Standard => "standard",
            Self::High => "high",
            Self::Transparent => "transparent",
            Self::Archival => "archival",
        }
    }
}

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    a + (b - a) * t
}

/// Anchor table at q = [-7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0].
const ANCHORS_Q: [f64; 8] = [-7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0];

fn interp_table(table: &[f64; 8], q: f64) -> f64 {
    let q = q.clamp(-7.5, 10.0);
    for i in 0..7 {
        if q <= ANCHORS_Q[i + 1] {
            let t = (q - ANCHORS_Q[i]) / (ANCHORS_Q[i + 1] - ANCHORS_Q[i]);
            return lerp(table[i], table[i + 1], t);
        }
    }
    table[7]
}

impl QualityProfile {
    pub fn from_preset(preset: PresetName) -> Self {
        let mut p = Self::from_quality(preset.quality_value());
        p.name = preset.label();
        p
    }

    /// Construct a smoothly interpolated quality profile for any `q` in `-7.5..=10.0`.
    pub fn from_quality(q: f64) -> Self {
        let q = q.clamp(-7.5, 10.0);

        //                           M(-7.5) X(-5)   P(-2.5) C(0)    S(2.5)  H(5)    T(7.5)  A(10)
        const MARGIN_DB: [f64; 8]  = [-13.2, -8.0,   -4.0,   0.0,    4.0,    8.0,    12.0,   16.5];
        const ATH_SPL: [f64; 8]    = [104.0, 110.0,  115.0,  120.0,  125.0,  130.0,  136.0,  142.0];
        const QUIET_SNR: [f64; 8]  = [35.0,  42.0,   48.0,   54.0,   60.0,   66.0,   72.0,   78.0];
        const F_LIMIT: [f64; 8]    = [14600.,15500., 16000., 16500., 17200., 18000., 19000., 19800.];
        const DYN_MIN: [f64; 8]    = [2.6,   3.2,    3.8,    4.4,    5.0,    5.6,    6.2,    6.8];
        const BOOST_DB: [f64; 8]   = [6.0,   5.8,    5.4,    5.0,    4.6,    4.4,    4.2,    4.0];
        const SHELF_DB: [f64; 8]   = [10.5,  10.0,   9.5,    9.0,    8.5,    8.0,    7.5,    7.0];
        const RELAX_DB: [f64; 8]   = [2.0,   2.0,    2.4,    2.8,    3.2,    3.6,    4.0,    4.5];
        const MLD: [f64; 8]        = [0.55,  0.65,   0.80,   0.90,   1.00,   1.00,   1.00,   1.00];
        const PREECHO: [f64; 8]    = [0.92,  0.95,   1.00,   1.00,   1.00,   1.00,   1.00,   1.00];

        let name = if q <= -6.25 {
            "mini"
        } else if q <= -3.75 {
            "compact"
        } else if q <= -1.25 {
            "portable"
        } else if q <= 1.25 {
            "economic"
        } else if q <= 3.75 {
            "standard"
        } else if q <= 6.25 {
            "high"
        } else if q <= 8.75 {
            "transparent"
        } else {
            "archival"
        };

        let max_clips = if q >= 4.5 {
            0
        } else if q >= 0.0 {
            1
        } else if q >= -3.0 {
            2
        } else if q >= -6.0 {
            3
        } else {
            4
        };

        let static_min_bits_keep = if q < -4.0 { 5 } else { 6 };

        Self {
            name,
            quality: q,
            masking_margin_db: interp_table(&MARGIN_DB, q),
            ath_ref_spl_db: interp_table(&ATH_SPL, q),
            quiet_floor_snr_db: interp_table(&QUIET_SNR, q),
            upper_freq_limit_hz: interp_table(&F_LIMIT, q),
            dynamic_min_bits_keep: interp_table(&DYN_MIN, q),
            static_min_bits_keep,
            max_shaping_boost_db: interp_table(&BOOST_DB, q),
            ultrasonic_shelf_db: interp_table(&SHELF_DB, q),
            base_regularization: 5e-5,
            rd_relax_margin_db: interp_table(&RELAX_DB, q),
            max_clips_per_block: max_clips,
            mld_strength: interp_table(&MLD, q),
            pre_echo_strength: interp_table(&PREECHO, q),
            base_filter_order: 32,
        }
    }

    /// Bark-warped all-pole order adapted to sample rate.
    pub fn filter_order_for_rate(&self, sample_rate: u32) -> usize {
        if sample_rate <= 50_000 {
            self.base_filter_order
        } else if sample_rate <= 100_000 {
            40
        } else {
            44
        }
    }

    /// Max broadband boost scales gracefully at high sample rates where ultrasonic bandwidth is vast.
    pub fn max_boost_db_for_rate(&self, sample_rate: u32) -> f64 {
        if sample_rate <= 50_000 {
            self.max_shaping_boost_db
        } else if sample_rate <= 100_000 {
            self.max_shaping_boost_db + 4.5
        } else {
            self.max_shaping_boost_db + 7.5
        }
    }

    /// Bark-matched bilinear all-pass warping coefficient `lambda` for `sample_rate`.
    pub fn warp_lambda_for_rate(sample_rate: u32) -> f64 {
        if sample_rate <= 36_000 {
            0.48
        } else if sample_rate <= 50_000 {
            0.55
        } else if sample_rate <= 100_000 {
            0.72
        } else {
            0.82
        }
    }
}
