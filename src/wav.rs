use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::audio::AudioBuffer;

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const KSDATAFORMAT_SUBTYPE_PCM: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

fn read_u16_le<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}

fn read_u32_le<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64_le<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn skip_bytes<R: Read>(r: &mut R, mut n: u64) -> io::Result<()> {
    let mut buf = [0u8; 4096];
    while n > 0 {
        let step = (n as usize).min(buf.len());
        r.read_exact(&mut buf[..step])?;
        n -= step as u64;
    }
    Ok(())
}

pub fn read_wav_reader<R: Read>(mut reader: R) -> Result<AudioBuffer, String> {
    let mut riff = [0u8; 4];
    reader
        .read_exact(&mut riff)
        .map_err(|e| format!("failed to read WAV header: {}", e))?;
    let is_rf64 = match &riff {
        b"RIFF" => false,
        b"RF64" => true,
        _ => return Err(format!("not a RIFF/RF64 WAV stream (magic {:?})", riff)),
    };
    let _riff_size = read_u32_le(&mut reader).map_err(|e| format!("WAV read error: {}", e))?;
    let mut wave = [0u8; 4];
    reader
        .read_exact(&mut wave)
        .map_err(|e| format!("WAV read error: {}", e))?;
    if &wave != b"WAVE" {
        return Err("missing WAVE identifier".to_string());
    }

    let mut rf64_data_size: Option<u64> = None;
    let mut sample_rate: u32 = 0;
    let mut num_channels: usize = 0;
    let mut bits_per_sample: u16 = 0;
    let mut block_align: usize = 0;
    let mut fmt_found = false;

    let mut raw_data: Vec<u8> = Vec::new();
    let mut data_found = false;

    loop {
        let mut chunk_id = [0u8; 4];
        match reader.read_exact(&mut chunk_id) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(format!("WAV chunk read error: {}", e)),
        }
        let chunk_size = read_u32_le(&mut reader).map_err(|e| format!("WAV read error: {}", e))?;

        match &chunk_id {
            b"ds64" if is_rf64 => {
                if chunk_size < 28 {
                    return Err("invalid ds64 chunk".to_string());
                }
                let _riff_sz64 = read_u64_le(&mut reader).map_err(|e| e.to_string())?;
                let data_sz64 = read_u64_le(&mut reader).map_err(|e| e.to_string())?;
                let _sample_cnt64 = read_u64_le(&mut reader).map_err(|e| e.to_string())?;
                let _table_len = read_u32_le(&mut reader).map_err(|e| e.to_string())?;
                rf64_data_size = Some(data_sz64);
                let rem = chunk_size as u64 - 28;
                if rem > 0 {
                    skip_bytes(&mut reader, rem).map_err(|e| e.to_string())?;
                }
                if chunk_size % 2 == 1 {
                    skip_bytes(&mut reader, 1).map_err(|e| e.to_string())?;
                }
            }
            b"fmt " => {
                if chunk_size < 16 {
                    return Err("WAV fmt chunk too small".to_string());
                }
                let audio_format = read_u16_le(&mut reader).map_err(|e| e.to_string())?;
                let ch = read_u16_le(&mut reader).map_err(|e| e.to_string())?;
                let sr = read_u32_le(&mut reader).map_err(|e| e.to_string())?;
                let _byte_rate = read_u32_le(&mut reader).map_err(|e| e.to_string())?;
                let ba = read_u16_le(&mut reader).map_err(|e| e.to_string())?;
                let bps = read_u16_le(&mut reader).map_err(|e| e.to_string())?;
                let mut read_so_far = 16u64;

                let mut valid_bps = bps;
                if audio_format == WAVE_FORMAT_EXTENSIBLE {
                    if chunk_size < 40 {
                        return Err("WAV extensible fmt chunk too small".to_string());
                    }
                    let _cb_size = read_u16_le(&mut reader).map_err(|e| e.to_string())?;
                    valid_bps = read_u16_le(&mut reader).map_err(|e| e.to_string())?;
                    let _ch_mask = read_u32_le(&mut reader).map_err(|e| e.to_string())?;
                    let mut subformat = [0u8; 16];
                    reader.read_exact(&mut subformat).map_err(|e| e.to_string())?;
                    if subformat != KSDATAFORMAT_SUBTYPE_PCM {
                        return Err("unsupported WAVE_FORMAT_EXTENSIBLE subformat (only integer PCM supported)".to_string());
                    }
                    read_so_far = 40;
                } else if audio_format != WAVE_FORMAT_PCM {
                    return Err(format!(
                        "unsupported WAV audio format tag 0x{:04x} (only integer PCM supported)",
                        audio_format
                    ));
                }

                let rem = chunk_size as u64 - read_so_far;
                if rem > 0 {
                    skip_bytes(&mut reader, rem).map_err(|e| e.to_string())?;
                }
                if chunk_size % 2 == 1 {
                    skip_bytes(&mut reader, 1).map_err(|e| e.to_string())?;
                }

                num_channels = ch as usize;
                sample_rate = sr;
                block_align = ba as usize;
                bits_per_sample = if valid_bps > 0 { valid_bps } else { bps };
                fmt_found = true;
            }
            b"data" => {
                if !fmt_found {
                    return Err("WAV data chunk encountered before fmt chunk".to_string());
                }
                let bytes_to_read: Option<u64> = if is_rf64 && chunk_size == 0xFFFF_FFFF {
                    rf64_data_size
                } else if chunk_size == 0xFFFF_FFFF || chunk_size == 0 {
                    // Streaming / unknown length
                    None
                } else {
                    Some(chunk_size as u64)
                };

                match bytes_to_read {
                    Some(n) => {
                        raw_data.resize(n as usize, 0);
                        let mut read_total = 0usize;
                        while read_total < raw_data.len() {
                            match reader.read(&mut raw_data[read_total..]) {
                                Ok(0) => break,
                                Ok(k) => read_total += k,
                                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                                Err(e) => return Err(format!("WAV data read error: {}", e)),
                            }
                        }
                        raw_data.truncate(read_total);
                    }
                    None => {
                        reader
                            .read_to_end(&mut raw_data)
                            .map_err(|e| format!("WAV stream read error: {}", e))?;
                    }
                }
                data_found = true;
                break;
            }
            _ => {
                let pad = (chunk_size as u64) + ((chunk_size & 1) as u64);
                skip_bytes(&mut reader, pad).map_err(|e| format!("WAV skip error: {}", e))?;
            }
        }
    }

    if !fmt_found || !data_found {
        return Err("incomplete WAV file (missing fmt or data chunk)".to_string());
    }
    if num_channels == 0 || num_channels > 8 {
        return Err(format!("unsupported channel count: {}", num_channels));
    }
    if block_align == 0 {
        return Err("invalid WAV block_align = 0".to_string());
    }

    let bytes_per_sample = block_align / num_channels;
    let num_frames = raw_data.len() / block_align;
    let mut channels: Vec<Vec<i32>> = (0..num_channels)
        .map(|_| vec![0i32; num_frames])
        .collect();

    match bytes_per_sample {
        2 => {
            if num_channels == 2 {
                let (left, right) = channels.split_at_mut(1);
                let l = &mut left[0];
                let r = &mut right[0];
                for (i, frame) in raw_data.chunks_exact(4).enumerate().take(num_frames) {
                    l[i] = i16::from_le_bytes([frame[0], frame[1]]) as i32;
                    r[i] = i16::from_le_bytes([frame[2], frame[3]]) as i32;
                }
            } else {
                for (i, frame) in raw_data.chunks_exact(block_align).enumerate().take(num_frames) {
                    for ch in 0..num_channels {
                        let off = ch * 2;
                        channels[ch][i] = i16::from_le_bytes([frame[off], frame[off + 1]]) as i32;
                    }
                }
            }
        }
        3 => {
            if num_channels == 2 {
                let (left, right) = channels.split_at_mut(1);
                let l = &mut left[0];
                let r = &mut right[0];
                for (i, frame) in raw_data.chunks_exact(6).enumerate().take(num_frames) {
                    l[i] = (frame[0] as i32)
                        | ((frame[1] as i32) << 8)
                        | (((frame[2] as i8) as i32) << 16);
                    r[i] = (frame[3] as i32)
                        | ((frame[4] as i32) << 8)
                        | (((frame[5] as i8) as i32) << 16);
                }
            } else {
                for (i, frame) in raw_data.chunks_exact(block_align).enumerate().take(num_frames) {
                    for ch in 0..num_channels {
                        let off = ch * 3;
                        channels[ch][i] = (frame[off] as i32)
                            | ((frame[off + 1] as i32) << 8)
                            | (((frame[off + 2] as i8) as i32) << 16);
                    }
                }
            }
        }
        4 => {
            let shift = 32u32.saturating_sub(bits_per_sample as u32);
            for (i, frame) in raw_data.chunks_exact(block_align).enumerate().take(num_frames) {
                for ch in 0..num_channels {
                    let off = ch * 4;
                    let v = i32::from_le_bytes([
                        frame[off],
                        frame[off + 1],
                        frame[off + 2],
                        frame[off + 3],
                    ]);
                    channels[ch][i] = v >> shift;
                }
            }
        }
        _ => {
            return Err(format!(
                "unsupported WAV sample width: {} bytes/sample ({}-bit)",
                bytes_per_sample, bits_per_sample
            ));
        }
    }

    Ok(AudioBuffer {
        sample_rate,
        bits_per_sample,
        channels,
        flac_meta: None,
    })
}

pub fn read_wav_file(path: &Path) -> Result<AudioBuffer, String> {
    let f = File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
    read_wav_reader(BufReader::with_capacity(256 * 1024, f))
}

pub fn read_wav_stdin() -> Result<AudioBuffer, String> {
    let stdin = io::stdin();
    read_wav_reader(BufReader::with_capacity(256 * 1024, stdin.lock()))
}

pub fn write_wav_writer<W: Write>(mut w: W, audio: &AudioBuffer) -> Result<(), String> {
    let ch = audio.num_channels();
    let num_samples = audio.num_samples();
    let bps = audio.bits_per_sample;
    let bytes_per_sample: usize = match bps {
        1..=16 => 2,
        17..=24 => 3,
        25..=32 => 4,
        _ => return Err(format!("unsupported bit depth for WAV: {}", bps)),
    };
    let container_bps = (bytes_per_sample * 8) as u16;
    let block_align = (ch * bytes_per_sample) as u16;
    let byte_rate = audio.sample_rate * block_align as u32;
    let data_bytes = (num_samples as u64) * (block_align as u64);

    let use_extensible = ch > 2 || bps as usize != bytes_per_sample * 8;
    let fmt_size: u32 = if use_extensible { 40 } else { 16 };
    let use_rf64 = data_bytes + 44 > 0xFFFF_FFFFu64;

    if use_rf64 {
        let riff_size64 = 4 + 36 + (8 + fmt_size as u64) + 8 + data_bytes;
        w.write_all(b"RF64").map_err(|e| e.to_string())?;
        w.write_all(&0xFFFF_FFFFu32.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"WAVE").map_err(|e| e.to_string())?;
        w.write_all(b"ds64").map_err(|e| e.to_string())?;
        w.write_all(&28u32.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&riff_size64.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&data_bytes.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&(num_samples as u64).to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&0u32.to_le_bytes()).map_err(|e| e.to_string())?;
    } else {
        let riff_size = (4 + 8 + fmt_size as u64 + 8 + data_bytes) as u32;
        w.write_all(b"RIFF").map_err(|e| e.to_string())?;
        w.write_all(&riff_size.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(b"WAVE").map_err(|e| e.to_string())?;
    }

    w.write_all(b"fmt ").map_err(|e| e.to_string())?;
    w.write_all(&fmt_size.to_le_bytes()).map_err(|e| e.to_string())?;
    let tag = if use_extensible {
        WAVE_FORMAT_EXTENSIBLE
    } else {
        WAVE_FORMAT_PCM
    };
    w.write_all(&tag.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&(ch as u16).to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&audio.sample_rate.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&byte_rate.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&block_align.to_le_bytes()).map_err(|e| e.to_string())?;
    w.write_all(&container_bps.to_le_bytes()).map_err(|e| e.to_string())?;
    if use_extensible {
        w.write_all(&22u16.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&bps.to_le_bytes()).map_err(|e| e.to_string())?;
        let ch_mask: u32 = match ch {
            1 => 0x04,
            2 => 0x03,
            6 => 0x3F,
            8 => 0x63F,
            _ => 0,
        };
        w.write_all(&ch_mask.to_le_bytes()).map_err(|e| e.to_string())?;
        w.write_all(&KSDATAFORMAT_SUBTYPE_PCM).map_err(|e| e.to_string())?;
    }

    w.write_all(b"data").map_err(|e| e.to_string())?;
    let data_hdr = if use_rf64 { 0xFFFF_FFFFu32 } else { data_bytes as u32 };
    w.write_all(&data_hdr.to_le_bytes()).map_err(|e| e.to_string())?;

    // Write interleaved samples in large chunks
    let chunk_frames = 16384usize;
    let mut out_buf = Vec::with_capacity(chunk_frames * block_align as usize);
    let mut pos = 0usize;
    while pos < num_samples {
        let end = (pos + chunk_frames).min(num_samples);
        out_buf.clear();
        match bytes_per_sample {
            2 => {
                if ch == 2 {
                    let l = &audio.channels[0][pos..end];
                    let r = &audio.channels[1][pos..end];
                    for i in 0..(end - pos) {
                        out_buf.extend_from_slice(&(l[i] as i16).to_le_bytes());
                        out_buf.extend_from_slice(&(r[i] as i16).to_le_bytes());
                    }
                } else {
                    for i in pos..end {
                        for c in 0..ch {
                            out_buf.extend_from_slice(&(audio.channels[c][i] as i16).to_le_bytes());
                        }
                    }
                }
            }
            3 => {
                if ch == 2 {
                    let l = &audio.channels[0][pos..end];
                    let r = &audio.channels[1][pos..end];
                    for i in 0..(end - pos) {
                        let lv = l[i].to_le_bytes();
                        let rv = r[i].to_le_bytes();
                        out_buf.extend_from_slice(&[lv[0], lv[1], lv[2], rv[0], rv[1], rv[2]]);
                    }
                } else {
                    for i in pos..end {
                        for c in 0..ch {
                            let v = audio.channels[c][i].to_le_bytes();
                            out_buf.extend_from_slice(&v[0..3]);
                        }
                    }
                }
            }
            4 => {
                let shift = 32u32.saturating_sub(bps as u32);
                for i in pos..end {
                    for c in 0..ch {
                        out_buf.extend_from_slice(&(audio.channels[c][i] << shift).to_le_bytes());
                    }
                }
            }
            _ => unreachable!(),
        }
        w.write_all(&out_buf).map_err(|e| format!("WAV write error: {}", e))?;
        pos = end;
    }

    if data_bytes % 2 == 1 {
        w.write_all(&[0u8]).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

pub fn write_wav_file(path: &Path, audio: &AudioBuffer) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("failed to create {}: {}", path.display(), e))?;
    write_wav_writer(BufWriter::with_capacity(256 * 1024, f), audio)
}

pub fn write_wav_stdout(audio: &AudioBuffer) -> Result<(), String> {
    let stdout = io::stdout();
    write_wav_writer(BufWriter::with_capacity(256 * 1024, stdout.lock()), audio)
}
