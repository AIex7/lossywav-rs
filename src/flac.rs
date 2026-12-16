#[cfg(has_libflac)]
mod native {
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::os::unix::ffi::OsStrExt;
    use std::path::Path;

    use crate::audio::{AudioBuffer, WriteOptions};

    unsafe extern "C" {
        fn lw_flac_read_file(
            path: *const c_char,
            out_sr: *mut u32,
            out_ch: *mut u32,
            out_bps: *mut u32,
            out_num_samples: *mut u64,
            out_channels: *mut *mut i32,
            out_meta: *mut *mut c_void,
        ) -> c_int;

        fn lw_flac_free_channel_buf(ptr: *mut i32);
        fn lw_flac_free_meta(meta_ptr: *mut c_void);
        fn lw_flac_clone_meta(meta_ptr: *const c_void) -> *mut c_void;

        fn lw_flac_write_file(
            path: *const c_char,
            sample_rate: u32,
            channels: u32,
            bits_per_sample: u32,
            blocksize: u32,
            compression_level: u32,
            num_threads: u32,
            total_samples: u64,
            planar_channels: *const *const i32,
            meta_ptr: *const c_void,
        ) -> c_int;
    }

    pub struct FlacMetadata {
        ptr: *mut c_void,
    }

    // libFLAC metadata blocks are read-only once cloned and safe to transfer across threads.
    unsafe impl Send for FlacMetadata {}
    unsafe impl Sync for FlacMetadata {}

    impl FlacMetadata {
        pub fn try_clone(&self) -> Option<Self> {
            if self.ptr.is_null() {
                return None;
            }
            let cloned = unsafe { lw_flac_clone_meta(self.ptr) };
            if cloned.is_null() {
                None
            } else {
                Some(Self { ptr: cloned })
            }
        }
    }

    impl Drop for FlacMetadata {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe { lw_flac_free_meta(self.ptr) };
                self.ptr = std::ptr::null_mut();
            }
        }
    }

    fn path_to_cstring(path: &Path) -> Result<CString, String> {
        CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("path contains interior NUL byte: {}", path.display()))
    }

    pub fn read_flac_file(path: &Path) -> Result<AudioBuffer, String> {
        let cpath = path_to_cstring(path)?;
        let mut sr = 0u32;
        let mut ch = 0u32;
        let mut bps = 0u32;
        let mut num_samples = 0u64;
        let mut raw_ch: [*mut i32; 8] = [std::ptr::null_mut(); 8];
        let mut meta_ptr: *mut c_void = std::ptr::null_mut();

        let rc = unsafe {
            lw_flac_read_file(
                cpath.as_ptr(),
                &mut sr,
                &mut ch,
                &mut bps,
                &mut num_samples,
                raw_ch.as_mut_ptr(),
                &mut meta_ptr,
            )
        };
        if rc != 0 {
            return Err(format!(
                "libFLAC failed to decode {} (error code {})",
                path.display(),
                rc
            ));
        }

        let n = num_samples as usize;
        let mut channels = Vec::with_capacity(ch as usize);
        for c in 0..(ch as usize) {
            let ptr = raw_ch[c];
            let v = if n > 0 && !ptr.is_null() {
                let slice = unsafe { std::slice::from_raw_parts(ptr, n) };
                slice.to_vec()
            } else {
                Vec::new()
            };
            if !ptr.is_null() {
                unsafe { lw_flac_free_channel_buf(ptr) };
            }
            channels.push(v);
        }

        let flac_meta = if meta_ptr.is_null() {
            None
        } else {
            Some(FlacMetadata { ptr: meta_ptr })
        };

        Ok(AudioBuffer {
            sample_rate: sr,
            bits_per_sample: bps as u16,
            channels,
            flac_meta,
        })
    }

    pub fn write_flac_file(
        path: &Path,
        audio: &AudioBuffer,
        opts: &WriteOptions,
    ) -> Result<(), String> {
        let cpath = path_to_cstring(path)?;
        let ch = audio.num_channels();
        if ch == 0 || ch > 8 {
            return Err(format!("unsupported FLAC channel count: {}", ch));
        }
        let mut ptrs: [*const i32; 8] = [std::ptr::null(); 8];
        for c in 0..ch {
            ptrs[c] = audio.channels[c].as_ptr();
        }
        let meta_ptr = if opts.preserve_metadata {
            audio
                .flac_meta
                .as_ref()
                .map_or(std::ptr::null(), |m| m.ptr as *const c_void)
        } else {
            std::ptr::null()
        };

        let rc = unsafe {
            lw_flac_write_file(
                cpath.as_ptr(),
                audio.sample_rate,
                ch as u32,
                audio.bits_per_sample as u32,
                opts.flac_block_size,
                opts.flac_compression,
                opts.flac_threads,
                audio.num_samples() as u64,
                ptrs.as_ptr(),
                meta_ptr,
            )
        };
        if rc != 0 {
            return Err(format!(
                "libFLAC failed to encode {} (error code {})",
                path.display(),
                rc
            ));
        }
        Ok(())
    }
}

#[cfg(not(has_libflac))]
mod fallback {
    use std::path::Path;
    use std::process::{Command, Stdio};

    use crate::audio::{AudioBuffer, WriteOptions};
    use crate::wav;

    pub struct FlacMetadata;

    impl FlacMetadata {
        pub fn try_clone(&self) -> Option<Self> {
            None
        }
    }

    pub fn read_flac_file(path: &Path) -> Result<AudioBuffer, String> {
        let mut child = Command::new("flac")
            .args(["-d", "-c", "-s", "--"])
            .arg(path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn flac CLI: {}", e))?;

        let stdout = child.stdout.take().ok_or("failed to capture flac stdout")?;
        let audio = wav::read_wav_reader(std::io::BufReader::new(stdout))?;
        let status = child.wait().map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("flac decode failed for {}", path.display()));
        }
        Ok(audio)
    }

    pub fn write_flac_file(
        path: &Path,
        audio: &AudioBuffer,
        opts: &WriteOptions,
    ) -> Result<(), String> {
        let level_flag = format!("-{}", opts.flac_compression.min(8));
        let bs_str = opts.flac_block_size.to_string();
        let mut child = Command::new("flac")
            .args(["-f", "-s", &level_flag, "-b", &bs_str, "-o"])
            .arg(path)
            .arg("-")
            .stdin(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn flac CLI: {}", e))?;

        {
            let stdin = child.stdin.take().ok_or("failed to open flac stdin")?;
            wav::write_wav_writer(std::io::BufWriter::new(stdin), audio)?;
        }
        let status = child.wait().map_err(|e| e.to_string())?;
        if !status.success() {
            return Err(format!("flac encode failed for {}", path.display()));
        }
        Ok(())
    }
}

#[cfg(has_libflac)]
pub use native::{read_flac_file, write_flac_file, FlacMetadata};
#[cfg(not(has_libflac))]
pub use fallback::{read_flac_file, write_flac_file, FlacMetadata};

pub fn has_native_libflac() -> bool {
    cfg!(has_libflac)
}
