use std::env;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use lossywav_rs::analyze::evaluate_quality;
use lossywav_rs::audio::{
    default_block_size, detect_format_from_path, read_audio_file, write_audio_file, AudioFormat,
    WriteOptions,
};
use lossywav_rs::engine::{merge_hybrid, process_audio, ProcessOptions};
use lossywav_rs::flac::has_native_libflac;
use lossywav_rs::parallel::default_threads;
use lossywav_rs::presets::{PresetName, QualityProfile};

fn print_usage() {
    eprintln!(
        r#"lossywav-rs 0.1.0 — State-of-the-art psychoacoustic PCM bit-depth reducer & noise shaper
Native libFLAC I/O: {}

USAGE:
  lossywav-rs [encode] <input.(flac|wav|-)> [OPTIONS]
  lossywav-rs merge <lossy.(flac|wav)> <correction.(flac|wav)> -o <restored.(flac|wav)>
  lossywav-rs analyze <reference.(flac|wav)> <test.(flac|wav)> [--align] [--json]

ENCODE OPTIONS:
  -q, --quality <preset|num>   Preset: mini(M), compact(X), portable(P), economic(C),
                                       standard(S), high(H), transparent(T/E), archival(A/I)
                               or numeric quality in -7.5..10.0 (default: standard / 2.5)
  -o, --output <path>          Output file path (.flac, .wav, or '-' for stdout WAV)
  -C, --correction [path]      Also write hybrid-lossless correction file (default: <stem>.lwc.<ext>)
  -b, --block-size <n>         Codec block size: 256, 512, 1024, or 2048 (default: auto by sample rate)
  -l, --flac-level <0..8>      FLAC compression level when writing .flac (default: 5)
  -j, --threads <n>            Worker thread count (default: all logical CPUs)
      --link-channels          Force identical bits-removed across all channels per block
      --no-shaping             Disable adaptive noise shaping (use simple rounding)
      --no-metadata            Do not copy FLAC tags/artwork to output
      --limit <hz>             Override upper psychoacoustic frequency limit (Hz)
  -Q, --quiet                  Minimal stderr output
  -h, --help                   Show this help
"#,
        if has_native_libflac() { "enabled" } else { "fallback (flac CLI)" }
    );
}

fn default_output_paths(input: &Path, wants_wav: bool) -> (PathBuf, PathBuf) {
    let ext = if wants_wav {
        "wav"
    } else if detect_format_from_path(input) == AudioFormat::Flac {
        "flac"
    } else {
        "wav"
    };
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let parent = input.parent().unwrap_or_else(|| Path::new("."));
    let lossy = parent.join(format!("{}.lossy.{}", stem, ext));
    let corr = parent.join(format!("{}.lwc.{}", stem, ext));
    (lossy, corr)
}

fn default_corr_path_from_output(output: &Path) -> PathBuf {
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("flac");
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    parent.join(format!("{}.lwc.{}", stem, ext))
}

fn run_encode(args: &[String]) -> Result<(), String> {
    let mut input_path: Option<PathBuf> = None;
    let mut output_path: Option<PathBuf> = None;
    let mut corr_enabled = false;
    let mut corr_path: Option<PathBuf> = None;
    let mut profile = QualityProfile::from_preset(PresetName::Standard);
    let mut block_size: Option<usize> = None;
    let mut flac_level: u32 = 5;
    let mut threads: usize = default_threads();
    let mut link_channels = false;
    let mut shaping = true;
    let mut preserve_metadata = true;
    let mut limit_override: Option<f64> = None;
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-q" | "--quality" | "--preset" => {
                i += 1;
                let val = args.get(i).ok_or("missing value for --quality")?;
                profile = if let Some(p) = PresetName::parse(val) {
                    QualityProfile::from_preset(p)
                } else if let Ok(num) = val.parse::<f64>() {
                    QualityProfile::from_quality(num)
                } else {
                    return Err(format!("invalid quality preset or number: '{}'", val));
                };
            }
            "-o" | "--output" => {
                i += 1;
                let val = args.get(i).ok_or("missing value for --output")?;
                output_path = Some(PathBuf::from(val));
            }
            "-C" | "--correction" => {
                corr_enabled = true;
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') && (next.ends_with(".flac") || next.ends_with(".wav"))
                    {
                        i += 1;
                        corr_path = Some(PathBuf::from(next));
                    }
                }
            }
            "-b" | "--block-size" => {
                i += 1;
                let val = args.get(i).ok_or("missing value for --block-size")?;
                block_size = Some(
                    val.parse::<usize>()
                        .map_err(|_| format!("invalid block size: {}", val))?,
                );
            }
            "-l" | "--flac-level" => {
                i += 1;
                let val = args.get(i).ok_or("missing value for --flac-level")?;
                flac_level = val
                    .parse::<u32>()
                    .map_err(|_| format!("invalid FLAC level: {}", val))?
                    .min(8);
            }
            "-j" | "--threads" => {
                i += 1;
                let val = args.get(i).ok_or("missing value for --threads")?;
                threads = val
                    .parse::<usize>()
                    .map_err(|_| format!("invalid thread count: {}", val))?
                    .max(1);
            }
            "--link-channels" => link_channels = true,
            "--no-shaping" => shaping = false,
            "--no-metadata" => preserve_metadata = false,
            "--limit" => {
                i += 1;
                let val = args.get(i).ok_or("missing value for --limit")?;
                limit_override = Some(
                    val.parse::<f64>()
                        .map_err(|_| format!("invalid limit Hz: {}", val))?,
                );
            }
            "-Q" | "--quiet" => quiet = true,
            "-" => {
                if input_path.is_none() {
                    input_path = Some(PathBuf::from("-"));
                } else {
                    output_path = Some(PathBuf::from("-"));
                }
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {}", other));
            }
            pos => {
                if input_path.is_none() {
                    input_path = Some(PathBuf::from(pos));
                } else if output_path.is_none() {
                    output_path = Some(PathBuf::from(pos));
                } else {
                    return Err(format!("unexpected positional argument: {}", pos));
                }
            }
        }
        i += 1;
    }

    let in_path = input_path.ok_or("missing input file path (use --help for usage)")?;
    if let Some(lim) = limit_override {
        profile.upper_freq_limit_hz = lim.clamp(8000.0, 22000.0);
    }

    let (default_out, default_corr) = default_output_paths(&in_path, in_path == Path::new("-"));
    let out_path = output_path.unwrap_or(default_out);
    let final_corr_path = if corr_enabled {
        Some(corr_path.unwrap_or_else(|| {
            if out_path == Path::new("-") {
                default_corr
            } else {
                default_corr_path_from_output(&out_path)
            }
        }))
    } else {
        None
    };

    let t_total = Instant::now();
    let audio = read_audio_file(&in_path)?;
    let t_read = t_total.elapsed().as_secs_f64();

    let mut proc_opts = ProcessOptions::with_profile(profile);
    proc_opts.block_size = block_size;
    proc_opts.shaping = shaping;
    proc_opts.link_channels = link_channels;
    proc_opts.generate_correction = corr_enabled;
    proc_opts.num_threads = threads;

    let result = process_audio(&audio, &proc_opts)?;
    let used_bs = result.stats.block_size as u32;

    let out_fmt = if out_path == Path::new("-") {
        AudioFormat::Wav
    } else {
        detect_format_from_path(&out_path)
    };
    let write_opts = WriteOptions {
        format: out_fmt,
        flac_block_size: used_bs,
        flac_compression: flac_level,
        flac_threads: threads as u32,
        preserve_metadata,
    };

    let t_w0 = Instant::now();
    write_audio_file(&out_path, &result.lossy, &write_opts)?;

    if let (Some(cpath), Some(corr_buf)) = (&final_corr_path, &result.correction) {
        let corr_fmt = detect_format_from_path(cpath);
        let corr_opts = WriteOptions {
            format: corr_fmt,
            flac_block_size: used_bs,
            flac_compression: flac_level,
            flac_threads: threads as u32,
            preserve_metadata: false,
        };
        write_audio_file(cpath, corr_buf, &corr_opts)?;
    }
    let t_write = t_w0.elapsed().as_secs_f64();
    let total_secs = t_total.elapsed().as_secs_f64();

    if !quiet {
        let dur = audio.duration_secs();
        let xrt = if total_secs > 0.0 { dur / total_secs } else { 0.0 };
        let dsp_xrt = if result.stats.dsp_elapsed_secs > 0.0 {
            dur / result.stats.dsp_elapsed_secs
        } else {
            0.0
        };
        let out_kbps = std::fs::metadata(&out_path)
            .map(|m| (m.len() as f64 * 8.0) / (dur.max(1e-6) * 1000.0))
            .unwrap_or(0.0);
        eprintln!(
            "lossywav-rs [{} q={:.1}] {}Hz/{}b/{}ch ({:.1}s) | bs={} | avg_btr={:.2} bits (min={}, max={}, retries={}) | boost={:.2} dB | out={:.1} kbps | time={:.3}s ({:.1}x RT; read={:.3}s dsp={:.3}s/{:.1}x write={:.3}s)",
            profile.name,
            profile.quality,
            audio.sample_rate,
            audio.bits_per_sample,
            audio.num_channels(),
            dur,
            used_bs,
            result.stats.mean_bits_removed,
            result.stats.min_bits_removed,
            result.stats.max_bits_removed,
            result.stats.clip_retries,
            result.stats.mean_shaping_boost_db,
            out_kbps,
            total_secs,
            xrt,
            t_read,
            result.stats.dsp_elapsed_secs,
            dsp_xrt,
            t_write
        );
    }

    Ok(())
}

fn run_merge(args: &[String]) -> Result<(), String> {
    let mut lossy_path: Option<PathBuf> = None;
    let mut corr_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut flac_level: u32 = 5;
    let mut threads: usize = default_threads();
    let mut quiet = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).ok_or("missing --output path")?));
            }
            "-l" | "--flac-level" => {
                i += 1;
                flac_level = args
                    .get(i)
                    .ok_or("missing --flac-level")?
                    .parse::<u32>()
                    .map_err(|_| "invalid --flac-level")?
                    .min(8);
            }
            "-j" | "--threads" => {
                i += 1;
                threads = args
                    .get(i)
                    .ok_or("missing --threads")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --threads")?
                    .max(1);
            }
            "-Q" | "--quiet" => quiet = true,
            p if !p.starts_with('-') => {
                if lossy_path.is_none() {
                    lossy_path = Some(PathBuf::from(p));
                } else if corr_path.is_none() {
                    corr_path = Some(PathBuf::from(p));
                } else if out_path.is_none() {
                    out_path = Some(PathBuf::from(p));
                } else {
                    return Err(format!("unexpected argument: {}", p));
                }
            }
            other => return Err(format!("unknown merge option: {}", other)),
        }
        i += 1;
    }

    let lp = lossy_path.ok_or("merge requires <lossy> <correction> -o <output>")?;
    let cp = corr_path.ok_or("merge requires <lossy> <correction> -o <output>")?;
    let op = out_path.ok_or("merge requires -o <output>")?;

    let t0 = Instant::now();
    let lossy = read_audio_file(&lp)?;
    let corr = read_audio_file(&cp)?;
    let restored = merge_hybrid(&lossy, &corr)?;

    let out_fmt = detect_format_from_path(&op);
    let write_opts = WriteOptions {
        format: out_fmt,
        flac_block_size: if out_fmt == AudioFormat::Flac {
            4096.max(default_block_size(restored.sample_rate) as u32)
        } else {
            0
        },
        flac_compression: flac_level,
        flac_threads: threads as u32,
        preserve_metadata: true,
    };
    write_audio_file(&op, &restored, &write_opts)?;

    if !quiet {
        eprintln!(
            "Merged {} + {} -> {} ({}Hz/{}b/{}ch, {} samples, {:.3}s)",
            lp.display(),
            cp.display(),
            op.display(),
            restored.sample_rate,
            restored.bits_per_sample,
            restored.num_channels(),
            restored.num_samples(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

fn run_analyze(args: &[String]) -> Result<(), String> {
    let mut ref_path: Option<PathBuf> = None;
    let mut test_path: Option<PathBuf> = None;
    let mut auto_align = false;
    let mut json = false;

    for a in args {
        match a.as_str() {
            "--align" => auto_align = true,
            "--json" => json = true,
            p if !p.starts_with('-') => {
                if ref_path.is_none() {
                    ref_path = Some(PathBuf::from(p));
                } else if test_path.is_none() {
                    test_path = Some(PathBuf::from(p));
                } else {
                    return Err(format!("unexpected argument: {}", p));
                }
            }
            other => return Err(format!("unknown analyze option: {}", other)),
        }
    }

    let rp = ref_path.ok_or("analyze requires <reference> <test>")?;
    let tp = test_path.ok_or("analyze requires <reference> <test>")?;

    let ref_audio = read_audio_file(&rp)?;
    let test_audio = read_audio_file(&tp)?;
    let rep = evaluate_quality(&ref_audio, &test_audio, auto_align)?;

    if json {
        println!(
            "{{\"lag\":{},\"samples\":{},\"full_snr_db\":{:.3},\"aud16k_snr_db\":{:.3},\"aud20k_snr_db\":{:.3},\"itu468_snr_db\":{:.3},\"side16k_snr_db\":{:.3},\"res_rms_dbfs\":{:.3},\"res_peak_dbfs\":{:.3},\"res_peak_lsb\":{},\"iso_mean_nmr_db\":{:.3},\"iso_maxband_nmr_db\":{:.3},\"iso_p99_nmr_db\":{:.3},\"iso_audible_pct\":{:.3},\"preecho_snr_db\":{:.3},\"transients\":{},\"band_res_dbfs\":[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}],\"band_snr_db\":[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}]}}",
            rep.lag_samples,
            rep.compared_samples,
            rep.fullband_snr_db,
            rep.audible_16k_snr_db,
            rep.audible_20k_snr_db,
            rep.itu468_snr_db,
            rep.side_audible_16k_snr_db,
            rep.residual_rms_dbfs,
            rep.residual_peak_dbfs,
            rep.residual_peak_lsb,
            rep.iso_mean_nmr_db,
            rep.iso_maxband_mean_nmr_db,
            rep.iso_p99_nmr_db,
            rep.iso_audible_frame_pct,
            rep.pre_echo_snr_db,
            rep.num_transients,
            rep.band_residual_dbfs[0],
            rep.band_residual_dbfs[1],
            rep.band_residual_dbfs[2],
            rep.band_residual_dbfs[3],
            rep.band_residual_dbfs[4],
            rep.band_residual_dbfs[5],
            rep.band_residual_dbfs[6],
            rep.band_snr_db[0],
            rep.band_snr_db[1],
            rep.band_snr_db[2],
            rep.band_snr_db[3],
            rep.band_snr_db[4],
            rep.band_snr_db[5],
            rep.band_snr_db[6],
        );
    } else {
        println!("Alignment lag       : {} samples (compared {})", rep.lag_samples, rep.compared_samples);
        println!("Full-band SNR       : {:.2} dB", rep.fullband_snr_db);
        println!("Audible SNR (<=16k) : {:.2} dB", rep.audible_16k_snr_db);
        println!("Audible SNR (<=20k) : {:.2} dB", rep.audible_20k_snr_db);
        println!("ITU-R BS.468 SNR    : {:.2} dB", rep.itu468_snr_db);
        println!("Stereo Side SNR<=16k: {:.2} dB", rep.side_audible_16k_snr_db);
        println!("Pre-Echo SNR        : {:.2} dB ({} transients)", rep.pre_echo_snr_db, rep.num_transients);
        println!(
            "ISO 24-Bark NMR     : mean={:.2} dB | maxband_mean={:.2} dB | p99={:.2} dB | >0dB={:.2}%",
            rep.iso_mean_nmr_db,
            rep.iso_maxband_mean_nmr_db,
            rep.iso_p99_nmr_db,
            rep.iso_audible_frame_pct
        );
        println!(
            "Residual            : RMS={:.2} dBFS | peak={:.2} dBFS ({} LSB)",
            rep.residual_rms_dbfs, rep.residual_peak_dbfs, rep.residual_peak_lsb
        );
        println!(
            "Band SNR (dB)       : <200:{:.1} | 200-1k:{:.1} | 1-5k:{:.1} | 5-10k:{:.1} | 10-16k:{:.1} | 16-20k:{:.1} | >20k:{:.1}",
            rep.band_snr_db[0],
            rep.band_snr_db[1],
            rep.band_snr_db[2],
            rep.band_snr_db[3],
            rep.band_snr_db[4],
            rep.band_snr_db[5],
            rep.band_snr_db[6]
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return;
    }

    let res = match args[0].as_str() {
        "-h" | "--help" => {
            print_usage();
            Ok(())
        }
        "encode" => run_encode(&args[1..]),
        "merge" => run_merge(&args[1..]),
        "analyze" => run_analyze(&args[1..]),
        _ => run_encode(&args),
    };

    if let Err(e) = res {
        eprintln!("error: {}", e);
        process::exit(1);
    }
}
