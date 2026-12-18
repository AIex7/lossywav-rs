# lossywav-rs

A high-speed Rust psychoacoustic PCM bit-depth reducer and adaptive noise shaper for lossless codecs (especially **FLAC**), featuring optional bit-exact hybrid-lossless correction files (`.lwc`) and native multi-threaded `libFLAC` I/O.

- **Adaptive Bark Psychoacoustics**: Dual overlapping Hann FFTs, level-dependent upward spreading, binaural MLD protection, and short-window pre-echo guarding.
- **Bark-Warped Pole-Zero (ARMA) Shaper**: Causal minimum-phase noise shaping with in-loop FLAC LPC-12 + partitioned Rice rate-distortion selection and closed-loop Stage 2 verification.
- **Native Multi-Threaded `libFLAC`**: Direct FLAC/WAV I/O, tag/artwork preservation, and WAV `stdin`/`stdout` (`-`) piping.

---

## Build

```sh
cargo build --release
```

Binary output: `target/release/lossywav-rs`

---

## Quick Start

```sh
# Standard transparent encode (auto-names track.lossy.flac)
lossywav-rs track.flac

# Choose a preset and FLAC compression level
lossywav-rs track.flac -q portable -l 8 -o out.flac

# Hybrid-lossless: write lossy FLAC + bit-exact correction file (track.lwc.flac)
lossywav-rs track.flac -q standard -C

# Merge lossy + correction back to the bit-exact original
lossywav-rs merge track.lossy.flac track.lwc.flac -o restored.flac

# Batch-convert every FLAC in the current directory in-place (standard, -l 8)
for f in *.flac; do
  ./target/release/lossywav-rs "$f" -q standard -l 8 -o "${f%.flac}.tmp.flac" && mv -f "${f%.flac}.tmp.flac" "$f"
done

# WAV stdin/stdout pipeline
cat in.wav | lossywav-rs - -q portable -o - > out.wav

# Objective & psychoacoustic quality report
lossywav-rs analyze original.flac track.lossy.flac
```

---

## Quality Presets

| Preset | Alias / `-q` | Avg Bitrate* | Audible SNR (<=16k) | Protected Band | Max Clips | Best For |
|---|---|---:|---:|---:|---:|---|
| **`mini`** | `M` · `-7.5` | ~329 kbps | 38.4 dB | 14.6 kHz | 4 | Ultra-compact (~320–330 kbps; smallest files) |
| **`compact`** | `X` · `-5.0` | ~372 kbps | 41.8 dB | 15.5 kHz | 3 | Maximum space savings, small portable players |
| **`portable`** | `P` · `-2.5` | ~416 kbps | 45.7 dB | 16.0 kHz | 2 | Mobile / DAP listening |
| **`economic`** | `C` · `0.0` | ~461 kbps | 49.5 dB | 16.5 kHz | 1 | Efficient everyday listening |
| **`standard`** *(default)* | `S` · `2.5` | ~510 kbps | 53.4 dB | 17.2 kHz | 1 | Transparent daily listening (`0.65%` >0 dB NMR) |
| **`high`** | `H` · `5.0` | ~562 kbps | 57.1 dB | 18.0 kHz | 0 | High headroom, zero rounding clips (`0.04%` >0 dB NMR) |
| **`transparent`** | `T` / `E` · `7.5` | ~617 kbps | 61.4 dB | 19.0 kHz | 0 | Mastering-grade transparency (`0.00%` >0 dB NMR) |
| **`archival`** | `A` / `I` · `10.0` | ~678 kbps | 67.7 dB | 19.8 kHz | 0 | Audiophile maximum margin (`0.00%` >0 dB NMR) |

- **Continuous tuning:** pass any float in `-7.5..10.0` (e.g. `-q 3.5`) to smoothly interpolate all psychoacoustic curves.
- **Max Clips:** maximum new rounding clips allowed per channel per 512-sample block (`0` guarantees zero new clipping).
- *\*Bitrates and SNRs are 6-track corpus averages at FLAC `-l 5` across 44.1/48 kHz 16/24-bit music.*

---

## CLI Options

| Flag | Description |
|---|---|
| `-q, --quality <preset\|num>` | Preset name/alias or numeric quality `-7.5..10.0` (default: `standard` / `2.5`). |
| `-o, --output <path>` | Output path (`.flac`, `.wav`, or `-` for stdout WAV). Auto-named if omitted. |
| `-C, --correction [path]` | Write hybrid-lossless correction file (default: `<stem>.lwc.<ext>`) for bit-exact `merge`. |
| `-b, --block-size <n>` | Codec block size: `256`, `512`, `1024`, or `2048` (default: auto by sample rate — `512` <=64 kHz, `1024` <=128 kHz). |
| `-l, --flac-level <0..8>` | `libFLAC` compression level when writing `.flac` (default: `5`; `8` squeezes slightly more). |
| `-j, --threads <n>` | Worker threads for parallel DSP and `libFLAC` encoding (default: all logical CPUs). |
| `--limit <hz>` | Override upper protected audible frequency limit (`8000..22000` Hz). |
| `--link-channels` | Force identical bits-removed across all channels per block (exact mono blocks always link automatically). |
| `--no-shaping` | Disable adaptive noise shaping (use plain rounding). |
| `--no-metadata` | Do not copy FLAC tags/artwork to output. |
| `-Q, --quiet` | Minimal `stderr` output. |
| `analyze --align --json` | Auto-align lag (for AAC/MP3 comparisons) and emit JSON quality metrics. |
