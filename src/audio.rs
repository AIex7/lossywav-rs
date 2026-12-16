use std::path::Path;

use crate::flac::{self, FlacMetadata};
use crate::wav;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AudioFormat {
    Wav,
    Flac,
}

pub struct AudioBuffer {
    pub sample_rate: u32,
    pub bits_per_sample: u16,
    /// Planar signed PCM samples: `channels[ch][sample]`, right-aligned in `i32`
    /// (e.g. -32768..=32767 for 16-bit, -8388608..=8388607 for 24-bit).
    pub channels: Vec<Vec<i32>>,
    pub flac_meta: Option<FlacMetadata>,
}

impl AudioBuffer {
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    pub fn num_samples(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_samples() as f64 / self.sample_rate as f64
        }
    }

    pub fn full_scale(&self) -> f64 {
        (1u64 << (self.bits_per_sample as u32 - 1)) as f64
    }

    pub fn min_sample(&self) -> i32 {
        -(1i64 << (self.bits_per_sample as u32 - 1)) as i32
    }

    pub fn max_sample(&self) -> i32 {
        ((1i64 << (self.bits_per_sample as u32 - 1)) - 1) as i32
    }

    pub fn clone_meta(&self) -> Option<FlacMetadata> {
        self.flac_meta.as_ref().and_then(FlacMetadata::try_clone)
    }
}

/// Optimal power-of-2 codec block size matching FLAC framing (~10.7–11.6 ms).
pub fn default_block_size(sample_rate: u32) -> usize {
    if sample_rate <= 32_000 {
        256
    } else if sample_rate <= 64_000 {
        512
    } else if sample_rate <= 128_000 {
        1024
    } else {
        2048
    }
}

pub struct WriteOptions {
    pub format: AudioFormat,
    pub flac_block_size: u32,
    pub flac_compression: u32,
    pub flac_threads: u32,
    pub preserve_metadata: bool,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            format: AudioFormat::Flac,
            flac_block_size: 512,
            flac_compression: 5,
            flac_threads: 4,
            preserve_metadata: true,
        }
    }
}

pub fn detect_format_from_path(path: &Path) -> AudioFormat {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("flac") | Some("fla") => AudioFormat::Flac,
        _ => AudioFormat::Wav,
    }
}

pub fn read_audio_file(path: &Path) -> Result<AudioBuffer, String> {
    if path == Path::new("-") {
        return wav::read_wav_stdin();
    }
    // Sniff magic bytes first so misnamed files still decode properly.
    let mut magic = [0u8; 4];
    {
        use std::io::Read;
        let mut f = std::fs::File::open(path)
            .map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
        let _ = f.read(&mut magic);
    }
    if &magic == b"fLaC" {
        flac::read_flac_file(path)
    } else if &magic == b"RIFF" || &magic == b"RF64" {
        wav::read_wav_file(path)
    } else {
        match detect_format_from_path(path) {
            AudioFormat::Flac => flac::read_flac_file(path),
            AudioFormat::Wav => wav::read_wav_file(path),
        }
    }
}

pub fn write_audio_file(
    path: &Path,
    audio: &AudioBuffer,
    opts: &WriteOptions,
) -> Result<(), String> {
    if path == Path::new("-") {
        return wav::write_wav_stdout(audio);
    }
    match opts.format {
        AudioFormat::Wav => wav::write_wav_file(path, audio),
        AudioFormat::Flac => flac::write_flac_file(path, audio, opts),
    }
}
