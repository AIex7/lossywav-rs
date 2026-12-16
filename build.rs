use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn find_libflac() -> Option<(PathBuf, PathBuf)> {
    // 1. Try pkg-config
    if let Ok(inc_out) = Command::new("pkg-config").args(["--cflags-only-I", "flac"]).output() {
        if inc_out.status.success() {
            if let Ok(lib_out) = Command::new("pkg-config").args(["--libs-only-L", "flac"]).output() {
                if lib_out.status.success() {
                    let inc_str = String::from_utf8_lossy(&inc_out.stdout);
                    let lib_str = String::from_utf8_lossy(&lib_out.stdout);
                    let inc = inc_str
                        .split_whitespace()
                        .find_map(|s| s.strip_prefix("-I"))
                        .map(PathBuf::from);
                    let lib = lib_str
                        .split_whitespace()
                        .find_map(|s| s.strip_prefix("-L"))
                        .map(PathBuf::from);
                    if let (Some(i), Some(l)) = (inc, lib) {
                        if i.join("FLAC/stream_decoder.h").exists() {
                            return Some((i, l));
                        }
                    }
                }
            }
        }
    }

    // 2. Check standard macOS Homebrew / Linux paths
    let candidates = [
        ("/opt/homebrew/include", "/opt/homebrew/lib"),
        ("/usr/local/include", "/usr/local/lib"),
        ("/usr/include", "/usr/lib"),
        ("/usr/include", "/usr/lib/x86_64-linux-gnu"),
        ("/usr/include", "/usr/lib/aarch64-linux-gnu"),
    ];
    for (inc, lib) in candidates {
        let inc_p = Path::new(inc);
        let lib_p = Path::new(lib);
        if inc_p.join("FLAC/stream_decoder.h").exists()
            && (lib_p.join("libFLAC.dylib").exists()
                || lib_p.join("libFLAC.so").exists()
                || lib_p.join("libFLAC.a").exists())
        {
            return Some((inc_p.to_path_buf(), lib_p.to_path_buf()));
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-changed=src/flac_shim.c");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(has_libflac)");

    if let Some((inc_dir, lib_dir)) = find_libflac() {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
        let obj_path = out_dir.join("flac_shim.o");
        let lib_path = out_dir.join("libflac_shim.a");

        let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());
        let status = Command::new(&cc)
            .args([
                "-O3",
                "-c",
                "src/flac_shim.c",
                "-I",
                inc_dir.to_str().unwrap(),
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("failed to invoke C compiler for flac_shim.c");
        assert!(status.success(), "C compilation of flac_shim.c failed");

        let ar_status = Command::new("ar")
            .args(["rcs", lib_path.to_str().unwrap(), obj_path.to_str().unwrap()])
            .status()
            .expect("failed to invoke ar");
        assert!(ar_status.success(), "ar failed for libflac_shim.a");

        println!("cargo:rustc-cfg=has_libflac");
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=flac_shim");
        println!("cargo:rustc-link-search=native={}", lib_dir.display());
        println!("cargo:rustc-link-lib=dylib=FLAC");
    } else {
        println!("cargo:warning=libFLAC not found; FLAC I/O will fall back to flac CLI subprocess");
    }
}
