//! Bake the original BNO logo for the window, navigation and Windows Explorer.
//! Generated files live in Cargo's OUT_DIR. No external artwork tools needed.
#[path = "assets/bno-mark.rs"]
mod mark;
use std::{env, fs, path::Path, process::Command};

/// ICO with 32-bit uncompressed DIBs, BGRA scanlines and padded AND masks.
/// DIBs are bottom-up. The DIB height includes both bitmaps.
fn ico() -> Vec<u8> {
    const SIZES: [usize; 10] = [16, 20, 24, 32, 40, 48, 64, 96, 128, 256];
    let mut bytes = vec![0, 0, 1, 0, SIZES.len() as u8, 0];
    let mut data = Vec::new();
    for side in SIZES {
        let image = mark::render(side, true);
        let stride = side.div_ceil(32) * 4;
        let size = side * side * 4;
        let mut mask = vec![0; side * stride];
        let offset = 6 + 16 * SIZES.len() + data.len();
        bytes.extend_from_slice(&[side as u8, side as u8, 0, 0, 1, 0, 32, 0]);
        bytes.extend_from_slice(&((40 + size + mask.len()) as u32).to_le_bytes());
        bytes.extend_from_slice(&(offset as u32).to_le_bytes());
        for v in [40, side, side * 2, 0x00200001, 0, size, 0, 0, 0, 0] {
            data.extend_from_slice(&(v as u32).to_le_bytes());
        }
        for (y, row) in image.chunks_exact(side * 4).rev().enumerate() {
            for (x, p) in row.chunks_exact(4).enumerate() {
                if p[3] == 0 {
                    mask[y * stride + x / 8] |= 0x80 >> (x % 8);
                }
                data.extend_from_slice(&[p[2], p[1], p[0], p[3]]);
            }
        }
        data.extend_from_slice(&mask);
    }
    bytes.extend_from_slice(&data);
    bytes
}

fn embed(dir: &Path) {
    fs::write(dir.join("bno.ico"), ico()).expect("write BNO icon");
    fs::write(dir.join("bno.rc"), "1 ICON \"bno.ico\"\n").expect("write icon resource definition");
    let msvc = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc");
    let (output, mut compiler) = if msvc {
        let mut cmd = Command::new(env::var_os("RC").unwrap_or_else(|| "rc.exe".into()));
        cmd.args(["/nologo", "/fobno.res", "bno.rc"]);
        ("bno.res", cmd)
    } else {
        let tool = env::var_os("WINDRES").unwrap_or_else(|| {
            if cfg!(windows) {
                "windres".into()
            } else {
                format!(
                    "{}-w64-mingw32-windres",
                    env::var("CARGO_CFG_TARGET_ARCH").unwrap()
                )
                .into()
            }
        });
        let mut cmd = Command::new(tool);
        cmd.args(["-i", "bno.rc", "-O", "coff", "-o", "bno.o"]);
        ("bno.o", cmd)
    };
    let status=compiler.current_dir(dir).status()
        .unwrap_or_else(|e|panic!("Cannot compile the BNO icon with {compiler:?}: {e}. Set RC or WINDRES to your Windows resource compiler."));
    assert!(status.success(), "BNO icon compilation failed");
    println!(
        "cargo:rustc-link-arg-bin=bop-not-slop={}",
        dir.join(output).display()
    );
}

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=assets/bno-mark.rs");
    println!("cargo:rerun-if-env-changed=WINDRES");
    println!("cargo:rerun-if-env-changed=RC");
    let out = env::var_os("OUT_DIR").unwrap();
    let dir = Path::new(&out);
    fs::write(dir.join("bno.rgba"), mark::render(96, true)).expect("write window icon");
    fs::write(dir.join("fox.rgba"), mark::render(96, false)).expect("write navigation icon");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed(dir);
    }
}
