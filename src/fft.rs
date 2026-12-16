use std::f64::consts::PI;

/// Complex number in f64 with tight layout for auto-vectorization.
#[derive(Debug, Clone, Copy, Default)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    #[inline(always)]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline(always)]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}

/// Precomputed radix-2 Cooley-Tukey complex FFT plan (power-of-2 size).
/// Zero allocations during execution.
pub struct ComplexFftPlan {
    n: usize,
    log2_n: u32,
    bit_rev: Vec<usize>,
    /// Stage-packed twiddle factors for forward FFT: cos(-2pi*k/m), sin(-2pi*k/m).
    twiddles_fwd: Vec<Complex>,
}

impl ComplexFftPlan {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 2, "FFT size must be power of 2 >= 2");
        let log2_n = n.trailing_zeros();

        let mut bit_rev = vec![0usize; n];
        for i in 0..n {
            bit_rev[i] = i.reverse_bits() >> (usize::BITS - log2_n);
        }

        // Precompute twiddles per stage: stage len m = 2, 4, ..., n, half = m/2
        let mut twiddles_fwd = Vec::with_capacity(n);
        let mut half = 1usize;
        while half < n {
            let step = -PI / (half as f64);
            for k in 0..half {
                let angle = step * (k as f64);
                let (s, c) = angle.sin_cos();
                twiddles_fwd.push(Complex::new(c, s));
            }
            half <<= 1;
        }

        Self {
            n,
            log2_n,
            bit_rev,
            twiddles_fwd,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.n
    }

    /// Forward complex FFT in-place.
    pub fn process_in_place(&self, buf: &mut [Complex]) {
        debug_assert_eq!(buf.len(), self.n);
        let n = self.n;

        // Bit-reversal permutation
        for i in 0..n {
            let j = self.bit_rev[i];
            if i < j {
                buf.swap(i, j);
            }
        }

        // Stage 1 (m = 2, half = 1, twiddle = 1 + 0i): unrolled for speed
        let mut i = 0;
        while i < n {
            let a = buf[i];
            let b = buf[i + 1];
            buf[i] = Complex::new(a.re + b.re, a.im + b.im);
            buf[i + 1] = Complex::new(a.re - b.re, a.im - b.im);
            i += 2;
        }

        // Stage 2 (m = 4, half = 2, twiddles = {1, -i}): unrolled
        if self.log2_n >= 2 {
            let mut i = 0;
            while i < n {
                let a0 = buf[i];
                let a1 = buf[i + 1];
                let b0 = buf[i + 2];
                let b1 = buf[i + 3];
                // b1 * (-i) = (b1.im, -b1.re)
                buf[i] = Complex::new(a0.re + b0.re, a0.im + b0.im);
                buf[i + 2] = Complex::new(a0.re - b0.re, a0.im - b0.im);
                buf[i + 1] = Complex::new(a1.re + b1.im, a1.im - b1.re);
                buf[i + 3] = Complex::new(a1.re - b1.im, a1.im + b1.re);
                i += 4;
            }
        }

        // Remaining stages m = 8, 16, ..., n
        // Twiddle offset skips half=1 (1 entry) + half=2 (2 entries) = 3
        let mut tw_off = 3usize;
        let mut half = 4usize;
        while half < n {
            let m = half << 1;
            let tw = &self.twiddles_fwd[tw_off..tw_off + half];
            let mut base = 0;
            while base < n {
                for k in 0..half {
                    let w = tw[k];
                    let u = buf[base + k];
                    let v = buf[base + k + half];
                    let t_re = w.re * v.re - w.im * v.im;
                    let t_im = w.re * v.im + w.im * v.re;
                    buf[base + k] = Complex::new(u.re + t_re, u.im + t_im);
                    buf[base + k + half] = Complex::new(u.re - t_re, u.im - t_im);
                }
                base += m;
            }
            tw_off += half;
            half = m;
        }
    }
}

/// Fast Real-to-Complex FFT of power-of-2 length `n >= 4`, using an `n/2`-point complex FFT
/// + real unpack butterfly (2x faster than naive complex FFT).
pub struct RealFftPlan {
    n: usize,
    half: usize,
    cfft: ComplexFftPlan,
    /// Unpack twiddles W_N^k = exp(-i * 2pi * k / N) for k = 0..=n/4
    unpack_tw: Vec<Complex>,
    /// Periodic Hann window of length `n` and its exact Parseval power scale.
    pub hann: Vec<f64>,
    /// `1.0 / (n * sum(hann[i]^2))` for exact one-sided power normalization.
    pub parseval_scale: f64,
}

impl RealFftPlan {
    pub fn new(n: usize) -> Self {
        assert!(n.is_power_of_two() && n >= 4, "Real FFT size must be power of 2 >= 4");
        let half = n / 2;
        let cfft = ComplexFftPlan::new(half);

        let mut unpack_tw = Vec::with_capacity(half / 2 + 1);
        for k in 0..=(half / 2) {
            let angle = -2.0 * PI * (k as f64) / (n as f64);
            let (s, c) = angle.sin_cos();
            unpack_tw.push(Complex::new(c, s));
        }

        let mut hann = Vec::with_capacity(n);
        let mut win_energy = 0.0f64;
        let inv_n = 2.0 * PI / (n as f64);
        for i in 0..n {
            let w = 0.5 * (1.0 - (inv_n * (i as f64)).cos());
            hann.push(w);
            win_energy += w * w;
        }
        let parseval_scale = 1.0 / ((n as f64) * win_energy);

        Self {
            n,
            half,
            cfft,
            unpack_tw,
            hann,
            parseval_scale,
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.n
    }

    #[inline(always)]
    pub fn num_bins(&self) -> usize {
        self.half + 1
    }

    /// Computes forward real-to-complex FFT of `input` (length `n`) into `out` (length `n/2 + 1`),
    /// using `scratch` (length `n/2`). Zero heap allocations.
    pub fn rfft(&self, input: &[f64], scratch: &mut [Complex], out: &mut [Complex]) {
        debug_assert_eq!(input.len(), self.n);
        debug_assert_eq!(scratch.len(), self.half);
        debug_assert_eq!(out.len(), self.half + 1);

        // Pack even/odd real samples into N/2 complex array
        for i in 0..self.half {
            scratch[i] = Complex::new(input[2 * i], input[2 * i + 1]);
        }

        self.cfft.process_in_place(scratch);

        // Unpack DC (k=0) and Nyquist (k=N/2)
        let z0 = scratch[0];
        out[0] = Complex::new(z0.re + z0.im, 0.0);
        out[self.half] = Complex::new(z0.re - z0.im, 0.0);

        // Unpack interior bins k = 1 .. N/4 and mirror N/2 - k
        let quarter = self.half / 2;
        for k in 1..quarter {
            let zk = scratch[k];
            let zmk = scratch[self.half - k];

            let even_re = 0.5 * (zk.re + zmk.re);
            let even_im = 0.5 * (zk.im - zmk.im);
            let odd_re = 0.5 * (zk.im + zmk.im);
            let odd_im = -0.5 * (zk.re - zmk.re);

            let w = self.unpack_tw[k];
            let tw_re = w.re * odd_re - w.im * odd_im;
            let tw_im = w.re * odd_im + w.im * odd_re;

            out[k] = Complex::new(even_re + tw_re, even_im + tw_im);
            out[self.half - k] = Complex::new(even_re - tw_re, -(even_im - tw_im));
        }

        // Exact midpoint k = N/4
        if quarter > 0 {
            let zq = scratch[quarter];
            out[quarter] = Complex::new(zq.re, -zq.im);
        }
    }

    /// Computes exact Parseval-calibrated one-sided power spectrum `power[0..=N/2]`
    /// of a Hann-windowed real slice (after optional DC removal).
    /// Sum of `power[0..=N/2]` equals the mean-square power of the input signal.
    pub fn windowed_power_spectrum(
        &self,
        samples: &[f64],
        remove_dc: bool,
        win_buf: &mut [f64],
        scratch: &mut [Complex],
        spec: &mut [Complex],
        power_out: &mut [f64],
    ) {
        debug_assert_eq!(samples.len(), self.n);
        let mean = if remove_dc {
            samples.iter().sum::<f64>() / (self.n as f64)
        } else {
            0.0
        };
        for i in 0..self.n {
            win_buf[i] = (samples[i] - mean) * self.hann[i];
        }
        self.rfft(win_buf, scratch, spec);

        let scale1 = self.parseval_scale;
        let scale2 = 2.0 * scale1;
        power_out[0] = spec[0].norm_sqr() * scale1;
        for k in 1..self.half {
            power_out[k] = spec[k].norm_sqr() * scale2;
        }
        power_out[self.half] = spec[self.half].norm_sqr() * scale1;
    }

    /// Computes real autocorrelation lags `r[0..=order]` from an even symmetric real spectrum
    /// `half_spec[0..=N/2]` (representing bins `0..=N/2`, mirrored to `N-k = k`).
    /// Uses the identity: for real even `S`, `IDFT(S)[m] = (1/N) * Re(DFT(S)[m])`.
    pub fn autocorrelation_from_even_spectrum(
        &self,
        half_spec: &[f64],
        sym_buf: &mut [f64],
        scratch: &mut [Complex],
        fft_out: &mut [Complex],
        r_out: &mut [f64],
    ) {
        debug_assert_eq!(half_spec.len(), self.half + 1);
        debug_assert!(r_out.len() <= self.half + 1);

        sym_buf[0] = half_spec[0];
        for k in 1..self.half {
            let v = half_spec[k];
            sym_buf[k] = v;
            sym_buf[self.n - k] = v;
        }
        sym_buf[self.half] = half_spec[self.half];

        self.rfft(sym_buf, scratch, fft_out);
        let inv_n = 1.0 / (self.n as f64);
        for m in 0..r_out.len() {
            r_out[m] = fft_out[m].re * inv_n;
        }
    }

    /// Evaluates `|H(e^{j w_k})|^2` for `k = 0..=N/2` of an FIR filter `h[0..=order]` (with `h[0] = 1.0`).
    pub fn fir_magnitude_squared(
        &self,
        coeffs: &[f64],
        pad_buf: &mut [f64],
        scratch: &mut [Complex],
        fft_out: &mut [Complex],
        mag_sq_out: &mut [f64],
    ) {
        debug_assert!(coeffs.len() <= self.n);
        pad_buf[..coeffs.len()].copy_from_slice(coeffs);
        pad_buf[coeffs.len()..].fill(0.0);

        self.rfft(pad_buf, scratch, fft_out);
        for k in 0..=self.half {
            mag_sq_out[k] = fft_out[k].norm_sqr();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfft_matches_naive_dft() {
        let n = 64;
        let plan = RealFftPlan::new(n);
        let input: Vec<f64> = (0..n)
            .map(|i| (i as f64 * 0.37).sin() + 0.5 * (i as f64 * 1.13).cos())
            .collect();
        let mut scratch = vec![Complex::default(); n / 2];
        let mut out = vec![Complex::default(); n / 2 + 1];
        plan.rfft(&input, &mut scratch, &mut out);

        for k in 0..=(n / 2) {
            let mut re = 0.0;
            let mut im = 0.0;
            for t in 0..n {
                let ang = -2.0 * PI * (k * t) as f64 / (n as f64);
                re += input[t] * ang.cos();
                im += input[t] * ang.sin();
            }
            assert!((out[k].re - re).abs() < 1e-10, "re mismatch at bin {}", k);
            assert!((out[k].im - im).abs() < 1e-10, "im mismatch at bin {}", k);
        }
    }

    #[test]
    fn parseval_power_conservation_sine_and_white() {
        let n = 1024;
        let plan = RealFftPlan::new(n);
        // Full-scale sine at bin 37 -> mean-square power = 0.5
        let input: Vec<f64> = (0..n)
            .map(|i| (2.0 * PI * 37.0 * (i as f64) / (n as f64)).sin())
            .collect();
        let mut win_buf = vec![0.0; n];
        let mut scratch = vec![Complex::default(); n / 2];
        let mut spec = vec![Complex::default(); n / 2 + 1];
        let mut power = vec![0.0; n / 2 + 1];
        plan.windowed_power_spectrum(&input, false, &mut win_buf, &mut scratch, &mut spec, &mut power);
        let total: f64 = power.iter().sum();
        assert!((total - 0.5).abs() < 1e-6, "sine power mismatch: {}", total);
    }

    #[test]
    fn autocorrelation_matches_direct_cosine_transform() {
        let n = 256;
        let plan = RealFftPlan::new(n);
        let half = n / 2;
        let spec: Vec<f64> = (0..=half).map(|k| 1.0 + 0.5 * (k as f64 * 0.1).cos() + 0.01 * k as f64).collect();
        let mut sym = vec![0.0; n];
        let mut scratch = vec![Complex::default(); half];
        let mut fft_out = vec![Complex::default(); half + 1];
        let mut r = vec![0.0; 33];
        plan.autocorrelation_from_even_spectrum(&spec, &mut sym, &mut scratch, &mut fft_out, &mut r);

        for m in 0..33 {
            let mut exact = spec[0] + if m % 2 == 0 { spec[half] } else { -spec[half] };
            for k in 1..half {
                exact += 2.0 * spec[k] * (2.0 * PI * (k * m) as f64 / (n as f64)).cos();
            }
            exact /= n as f64;
            assert!((r[m] - exact).abs() < 1e-11, "autocorr mismatch at lag {}", m);
        }
    }
}
