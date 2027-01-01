//! Release metadata comes from the upstream GitHub release, never from a provider.
//! A job only receives a path after every archive passes validation.
use super::RELEASE;
use anyhow::{Context, Result, ensure};
use reqwest::blocking::Client;
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Seek, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};
use zip::ZipArchive;

#[derive(Debug, Clone, Copy)]
struct Package {
    name: &'static str,
    size: u64,
    sha256: &'static str,
}

pub(super) const SEGMENT: crate::tagger::FileSpec = crate::tagger::FileSpec(
    "yolov8n-seg.onnx",
    13_834_790,
    "cb1e689c548b3fa019691c9c1762f38a76276981ce75d31f6c5aae396dbff78b",
);

pub(super) fn runtime_folder(folder: &Path) -> PathBuf {
    folder.join(".bno-person-ort122")
}

const LINUX_CPU: Package = Package {
    name: "sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64.zip",
    size: 35499266,
    sha256: "d4ea6a1a1e3d98ae55efb136ea62c1e86406547896766fc14dd75cc75e9393dd",
};
const LINUX_VULKAN: Package = Package {
    name: "sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip",
    size: 40653433,
    sha256: "62a5d3f3913ec80cda499c2d2bd52e6d2e49eff6aa021dfbb2a5aa2bb8193d61",
};
const LINUX_CUDA: Package = Package {
    name: "sd-master-400a530-bin-Linux-Ubuntu-24.04-x86_64-cuda12.zip",
    size: 1110108999,
    sha256: "371de58a09cde25469771796e8d7fdd49d81d902bd8c722ec7bf110aa2abb4ef",
};
const WIN_CPU: Package = Package {
    name: "sd-master-400a530-bin-win-cpu-x64.zip",
    size: 21088491,
    sha256: "3e33a8c40f7527dcf2a9e0942f44df200529badc1ba7e747c3bc023dcd7e4be0",
};
const WIN_VULKAN: Package = Package {
    name: "sd-master-400a530-bin-win-vulkan-x64.zip",
    size: 23999917,
    sha256: "8deed846e8ca3d3aff009f64bbde37b23719b9484e8fd091382640bfecce694a",
};
const WIN_CUDA: Package = Package {
    name: "sd-master-400a530-bin-win-cuda12-x64.zip",
    size: 469140199,
    sha256: "5418d1f04722f90dcbe6355371769899b677ada42e02af088ad62c6f86093b54",
};
const WIN_CUDART: Package = Package {
    name: "cudart-sd-bin-win-cu12-x64.zip",
    size: 563452046,
    sha256: "fe20366827d357c00797eebb58244dddab7fd9a348d70090c3871004c320f38d",
};
const MAC_METAL: Package = Package {
    name: "sd-master-400a530-bin-Darwin-macOS-26.7.3-arm64.zip",
    size: 49982121,
    sha256: "102e391f5a3cebfba1c31aa78d00bf3f26a6f5fcb013e5100797234af396a904",
};

#[derive(Clone, Debug)]
pub struct Engine {
    pub name: String,
    pub bytes: u64,
    packages: &'static [Package],
}

impl Engine {
    fn new(name: &str, packages: &'static [Package]) -> Self {
        Self {
            name: name.into(),
            bytes: packages.iter().map(|p| p.size).sum(),
            packages,
        }
    }
}

pub fn engines() -> Vec<Engine> {
    for_platform(std::env::consts::OS, std::env::consts::ARCH)
}

fn for_platform(os: &str, arch: &str) -> Vec<Engine> {
    match (os, arch) {
        ("windows", "x86_64") => vec![
            Engine::new("Vulkan · AMD, Intel, NVIDIA", &[WIN_VULKAN]),
            Engine::new("CUDA 12 · NVIDIA", &[WIN_CUDA, WIN_CUDART]),
            Engine::new("CPU · x64", &[WIN_CPU]),
        ],
        ("linux", "x86_64") => vec![
            Engine::new("Vulkan · AMD, Intel, NVIDIA", &[LINUX_VULKAN]),
            Engine::new("CUDA 12 · NVIDIA", &[LINUX_CUDA]),
            Engine::new("CPU · x64", &[LINUX_CPU]),
        ],
        ("macos", "aarch64") => vec![Engine::new("Metal · Apple Silicon", &[MAC_METAL])],
        _ => Vec::new(),
    }
}

fn http() -> Result<Client> {
    let client = Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(3600))
        .user_agent("Bop-Not-Slop/0.1 (+https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen)")
        .build()?;
    Ok(client)
}

fn active(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Installation canceled");
    Ok(())
}

fn download(
    mut source: impl Read,
    target: &mut impl Write,
    package: Package,
    cancel: &AtomicBool,
    mut on_bytes: impl FnMut(u64),
) -> Result<()> {
    let mut buf = vec![0; 256 * 1024];
    let mut hash = Sha256::new();
    let mut received = 0;
    let mut reported = 0;
    loop {
        active(cancel)?;
        let n = source.read(&mut buf)?;
        if n == 0 {
            break;
        }
        received += n as u64;
        ensure!(
            received <= package.size,
            "Download exceeds its published size"
        );
        target.write_all(&buf[..n])?;
        hash.update(&buf[..n]);
        if received - reported >= 256 * 1024 {
            on_bytes(received);
            reported = received;
        }
    }
    ensure!(
        received == package.size,
        "Download incomplete. Retry the installation."
    );
    ensure!(
        format!("{:x}", hash.finalize()) == package.sha256,
        "File checksum mismatch. Nothing was installed."
    );
    on_bytes(received);
    Ok(())
}

// Upstream publishes flat ZIPs. CUDA builds include versioned .so links.
// Never create filesystem symlinks or follow archive-supplied paths.
fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && !name.starts_with('.')
        && !name.ends_with('.')
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"_-+.".contains(&b))
}

fn unpack(archive: File, dir: &Path, cancel: &AtomicBool) -> Result<()> {
    let mut archive = ZipArchive::new(archive)?;
    ensure!(archive.len() <= 256, "Unexpected number of engine files");
    let mut budget = 6 * 1024 * 1024 * 1024u64;
    let mut aliases = Vec::new();
    let mut buf = vec![0u8; 256 * 1024];
    for i in 0..archive.len() {
        active(cancel)?;
        let mut file = archive.by_index(i)?;
        let name = file.name().to_owned();
        ensure!(valid_name(&name), "Unexpected path in engine package");
        // Leave the optional web server, batch files and launcher scripts out.
        if matches!(
            name.as_str(),
            "sd-server" | "sd-server.exe" | "start-server.sh" | "start-server.bat"
        ) {
            continue;
        }
        let dest = dir.join(&name);
        if file.is_symlink() {
            ensure!(file.size() < 256, "Invalid library alias");
            let mut link = String::new();
            file.take(256).read_to_string(&mut link)?;
            let target = link.strip_prefix("./").unwrap_or(&link);
            ensure!(
                valid_name(target)
                    && name.starts_with("lib")
                    && target.starts_with("lib")
                    && name.contains(".so")
                    && target.contains(".so"),
                "Unsafe library alias"
            );
            aliases.push((dest, dir.join(target)));
            continue;
        }
        ensure!(
            file.is_file() && file.size() <= budget,
            "Invalid size or type in engine package"
        );
        let mut out = File::create_new(&dest)?;
        let mut written = 0u64;
        loop {
            active(cancel)?;
            let n = file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            ensure!(n as u64 <= budget, "Engine package exceeds size limit");
            budget -= n as u64;
            written += n as u64;
            out.write_all(&buf[..n])?;
        }
        ensure!(written == file.size(), "Incomplete engine file");
        #[cfg(unix)]
        if name == "sd-cli" {
            use std::os::unix::fs::PermissionsExt;
            out.set_permissions(fs::Permissions::from_mode(0o755))?;
        }
    }
    // Resolve chains with a finite pass count and fail closed on cycles.
    while !aliases.is_empty() {
        let before = aliases.len();
        let mut pending = Vec::new();
        for (alias, target) in aliases {
            if target.is_file() {
                fs::hard_link(target, alias)?;
            } else {
                pending.push((alias, target));
            }
        }
        ensure!(
            pending.len() < before,
            "Unresolved library alias in engine package"
        );
        aliases = pending;
    }
    Ok(())
}

/// Call on a background thread, after a user chooses an engine. Each successful
/// installation has a new directory so a failed upgrade cannot damage older jobs.
pub fn install_engine(
    engine: &Engine,
    root: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    active(cancel)?;
    fs::create_dir_all(root)?;
    let client = http()?;
    let dir = tempfile::Builder::new()
        .prefix(&format!("sd-{RELEASE}-"))
        .tempdir_in(root)?;
    let mut done = 0;
    for &package in engine.packages {
        active(cancel)?;
        let url = format!(
            "https://github.com/leejet/stable-diffusion.cpp/releases/download/{RELEASE}/{}",
            package.name
        );
        let response = client
            .get(url)
            .send()
            .and_then(|r| r.error_for_status())
            .map_err(|e| e.without_url())
            .context("Could not download the engine from GitHub")?;
        ensure!(
            response.content_length().is_none_or(|n| n == package.size),
            "Unexpected engine archive size"
        );
        let mut archive = tempfile::tempfile_in(root)?;
        download(response, &mut archive, package, cancel, |n| {
            progress(done + n, engine.bytes)
        })?;
        done += package.size;
        archive.rewind()?;
        unpack(archive, dir.path(), cancel)?;
    }
    active(cancel)?;
    let exe = dir
        .path()
        .join(format!("sd-cli{}", std::env::consts::EXE_SUFFIX));
    ensure!(
        exe.is_file() && dir.path().join("stable-diffusion.cpp.txt").is_file(),
        "Incomplete engine release"
    );
    let _ = dir.keep();
    Ok(exe)
}

#[derive(Clone, Debug)]
pub struct Starter {
    pub name: String,
    pub bytes: u64,
    pub license: String,
    pub source: String,
    repository: &'static str,
    revision: &'static str,
    file: Package,
}

/// Names, source cards and terms are for display before the user opts in.
/// URLs, sizes and checksums are pinned separately from display information.
pub fn starter_weights() -> Vec<Starter> {
    const DETECTORS: &str = "exe-ai-harness/adetailer-yolov8-safetensors";
    const REV: &str = "07ca0bd47f67955bf49e26c24d5aff8d161d81f2";
    [
        (
            "SDXS · 1 step",
            "OpenRAIL++",
            "concedo/sdxs-512-tinySDdistilled-GGUF",
            "3144d898d61492f8382ffcabec055733fc5b2a0e",
            Package {
                name: "sdxs-512-tinySDdistilled_Q8_0.gguf",
                size: 682847200,
                sha256: "409ab23582ee074c6b9d5395784fc0741b0599fb9d138686c69087c71678eb6a",
            },
        ),
        (
            "Face · YOLOv8n",
            "AGPL-3.0",
            DETECTORS,
            REV,
            Package {
                name: "face_yolov8n.safetensors",
                size: 6033980,
                sha256: "cfa9840e2e6b82a48d644af2924823e5eb26ef4333a90f840cc4f7dc49087fd7",
            },
        ),
        (
            "Hand · YOLOv8n",
            "AGPL-3.0",
            DETECTORS,
            REV,
            Package {
                name: "hand_yolov8n.safetensors",
                size: 6033980,
                sha256: "087a5b5e5560ee71df9d11cf8bdb109f899713ece3964c474df3573fcae6b1e8",
            },
        ),
        (
            "Portrait · YOLOv8s",
            "AGPL-3.0",
            DETECTORS,
            REV,
            Package {
                name: "face_yolov8s.safetensors",
                size: 22_284_028,
                sha256: "62d2e234f6df3c4d72ac9fe2b59c8774eea5c33914a654176a30c004b0977891",
            },
        ),
        (
            "Person · YOLOv8n-seg",
            "AGPL-3.0",
            "mobilint/YOLOv8n-seg",
            "c0a57c1c4851048fe39a0b0d6523e58c3b435953",
            Package {
                name: SEGMENT.0,
                size: SEGMENT.1,
                sha256: SEGMENT.2,
            },
        ),
    ]
    .into_iter()
    .filter(|(_, _, _, _, file)| file.name != SEGMENT.0 || crate::tagger::SUPPORTED)
    .map(|(name, license, repository, revision, file)| Starter {
        name: name.into(),
        license: license.into(),
        source: format!("https://huggingface.co/{repository}/tree/{revision}"),
        bytes: file.size
            + if file.name == SEGMENT.0 {
                crate::tagger::RUNTIME_BYTES
            } else {
                0
            },
        repository,
        revision,
        file,
    })
    .collect()
}

/// Both official repositories call the download pytorch_lora_weights.safetensors.
/// Use distinct disk names to prevent family collisions or accidental replacement.
pub fn lcm_weights() -> [Starter; 2] {
    [
        (
            "LCM · SD 1.5",
            "latent-consistency/lcm-lora-sdv1-5",
            "cf2fced511dbe7e26c8d1d397e728fbab875db4b",
            Package {
                name: "lcm-lora-sdv1-5.safetensors",
                size: 134_621_556,
                sha256: "8f90d840e075ff588a58e22c6586e2ae9a6f7922996ee6649a7f01072333afe4",
            },
        ),
        (
            "LCM · SDXL",
            "latent-consistency/lcm-lora-sdxl",
            "a18548dd4956b174ec5b0d78d340c8dae0a129cd",
            Package {
                name: "lcm-lora-sdxl.safetensors",
                size: 393_855_224,
                sha256: "a764e6859b6e04047cd761c08ff0cee96413a8e004c9f07707530cd776b19141",
            },
        ),
    ]
    .map(|(name, repository, revision, file)| Starter {
        name: name.into(),
        bytes: file.size,
        license: "OpenRAIL++".into(),
        source: format!("https://huggingface.co/{repository}/tree/{revision}"),
        repository,
        revision,
        file,
    })
}

pub fn lcm_weight(family: &str) -> Option<Starter> {
    let index = match family {
        "SD 1.5" => 0,
        "SDXL 1.0" | "SDXL" => 1,
        _ => return None,
    };
    lcm_weights().into_iter().nth(index)
}

pub fn esrgan_weight() -> Starter {
    let repository = "Comfy-Org/Real-ESRGAN";
    let revision = "5fd49b7b278836f48af63ecd314d0f98ab336105";
    let file = Package {
        name: "RealESRGAN_x4plus.safetensors",
        size: 66_857_836,
        sha256: "37f9a931c215f040aa6d50f711f2cb115f713c46df1d0d6469a8bd7bfe9a60bb",
    };
    Starter {
        name: "RealESRGAN · 4×".into(),
        bytes: file.size,
        license: "BSD-3-Clause".into(),
        source: format!("https://huggingface.co/{repository}/tree/{revision}"),
        repository,
        revision,
        file,
    }
}

pub fn canny_weight() -> Starter {
    let repository = "comfyanonymous/ControlNet-v1-1_fp16_safetensors";
    let revision = "ab830a51c5c573a5b85bfdbaa3ae0ab7e1baf5f7";
    let file = Package {
        name: "control_v11p_sd15_canny_fp16.safetensors",
        size: 722_601_100,
        sha256: "8932b66e15aae835b3490dbf989f56c253104cee08a88bf21283762f557c9f10",
    };
    Starter {
        name: "Canny · SD 1.5".into(),
        bytes: file.size,
        license: "Source & terms".into(),
        source: format!("https://huggingface.co/{repository}/tree/{revision}"),
        repository,
        revision,
        file,
    }
}

pub fn character_weight() -> Starter {
    let repository = "h94/IP-Adapter";
    let revision = "018e402774aeeddd60609b4ecdb7e298259dc729";
    let file = Package {
        name: "ip-adapter_sdxl_vit-h.safetensors",
        size: 698_391_064,
        sha256: "ebf05d918348aec7abb02a5e9ecef77e0aaea6914a5c4ea13f50d45eb1681831",
    };
    Starter {
        name: "IP-Adapter · SDXL ViT-H".into(),
        bytes: file.size,
        license: "Apache 2.0".into(),
        source: format!("https://huggingface.co/{repository}/tree/{revision}"),
        repository,
        revision,
        file,
    }
}

pub fn anima_weights() -> [Starter; 2] {
    let repository = "circlestone-labs/Anima";
    let revision = "1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101";
    [
        (
            "Anima · Qwen 3 0.6B Base",
            Package {
                name: "qwen_3_06b_base.safetensors",
                size: 1_192_135_096,
                sha256: "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba",
            },
        ),
        (
            "Anima · Qwen Image VAE",
            Package {
                name: "qwen_image_vae.safetensors",
                size: 253_806_246,
                sha256: "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f",
            },
        ),
    ]
    .map(|(name, file)| Starter {
        name: name.into(),
        bytes: file.size,
        license: "Source & terms".into(),
        source: format!("https://huggingface.co/{repository}/tree/{revision}"),
        repository,
        revision,
        file,
    })
}

impl Starter {
    pub(super) fn filename(&self) -> &'static str {
        self.file.name
    }

    pub(super) fn digest(&self) -> &'static str {
        self.file.sha256
    }

    fn download_url(&self) -> String {
        let remote = match self.repository {
            repo if repo.starts_with("latent-consistency/") => {
                "pytorch_lora_weights.safetensors".into()
            }
            "circlestone-labs/Anima" => {
                let folder = if self.file.name == "qwen_image_vae.safetensors" {
                    "vae"
                } else {
                    "text_encoders"
                };
                format!("split_files/{folder}/{}", self.file.name)
            }
            "h94/IP-Adapter" => format!("sdxl_models/{}", self.file.name),
            _ => self.file.name.into(),
        };
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repository, self.revision, remote
        )
    }
}

pub fn install_weight(
    starter: &Starter,
    root: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    active(cancel)?;
    let file = starter.file;
    fs::create_dir_all(root)?;
    let path = root.join(file.name);
    let runtime = if file.name == SEGMENT.0 {
        crate::tagger::install_runtime(&runtime_folder(root), cancel, |done, _| {
            progress(done, starter.bytes)
        })?;
        crate::tagger::RUNTIME_BYTES
    } else {
        0
    };
    let notify = |n| progress(n + runtime, starter.bytes);
    if path.try_exists()? {
        ensure!(
            path.symlink_metadata()?.is_file(),
            "Weight path is already in use"
        );
        download(
            File::open(&path)?,
            &mut std::io::sink(),
            file,
            cancel,
            notify,
        )
        .context("An existing file has different contents. Choose a different folder.")?;
        return Ok(path);
    }
    let response = http()?
        .get(starter.download_url())
        .send()
        .and_then(|r| r.error_for_status())
        .map_err(|e| e.without_url())
        .context("Could not download the model from Hugging Face")?;
    ensure!(
        response.content_length().is_none_or(|n| n == file.size),
        "Unexpected model file size"
    );
    let mut tmp = tempfile::NamedTempFile::new_in(root)?;
    download(response, tmp.as_file_mut(), file, cancel, notify)?;
    tmp.as_file().sync_all()?;
    active(cancel)?;
    let installed = tmp.persist_noclobber(&path)?;
    if starter.repository == "circlestone-labs/Anima" {
        super::anima::installed(&path, &installed, file.sha256);
    }
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zip::{ZipWriter, write::SimpleFileOptions};

    #[test]
    fn nested_model_assets_stay_in_the_selected_folder() {
        for (asset, folder) in anima_weights().into_iter().zip(["text_encoders", "vae"]) {
            assert!(!asset.file.name.contains('/'));
            assert!(
                asset
                    .download_url()
                    .ends_with(&format!("/split_files/{folder}/{}", asset.file.name))
            );
        }
        let adapter = character_weight();
        assert!(!adapter.file.name.contains(['/', '\\']));
        assert_eq!(
            adapter.download_url(),
            "https://huggingface.co/h94/IP-Adapter/resolve/018e402774aeeddd60609b4ecdb7e298259dc729/sdxl_models/ip-adapter_sdxl_vit-h.safetensors"
        );
        for w in lcm_weights() {
            assert!(
                w.download_url()
                    .ends_with("/pytorch_lora_weights.safetensors")
            );
        }
        for w in starter_weights() {
            assert!(w.download_url().ends_with(w.file.name));
        }
    }

    #[test]
    fn packages_are_pinned_to_platform() {
        let win = for_platform("windows", "x86_64");
        assert_eq!(win[1].packages.len(), 2);
        assert_eq!(win[1].bytes, 1_032_592_245);
        assert_eq!(for_platform("linux", "x86_64").len(), 3);
        assert_eq!(for_platform("macos", "aarch64").len(), 1);
        assert!(for_platform("windows", "aarch64").is_empty());
    }

    #[test]
    fn verify_before_unpacking() -> Result<()> {
        let mut target = tempfile::tempfile()?;
        let pkg = Package {
            name: "fixture",
            size: 3,
            sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        };
        let cancel = AtomicBool::new(false);
        download(&b"abc"[..], &mut target, pkg, &cancel, |_| {})?;
        for data in [b"abcd".as_slice(), b"bad", b"ab"] {
            assert!(download(data, &mut target, pkg, &cancel, |_| {}).is_err());
        }
        cancel.store(true, Ordering::Relaxed);
        assert!(download(&b"abc"[..], &mut target, pkg, &cancel, |_| {}).is_err());
        Ok(())
    }

    fn package(names: &[&str]) -> Result<File> {
        let mut zip = ZipWriter::new(tempfile::tempfile()?);
        for &name in names {
            zip.start_file(name, SimpleFileOptions::default())?;
            zip.write_all(b"test")?;
        }
        let mut file = zip.finish()?;
        file.rewind()?;
        Ok(file)
    }

    #[test]
    fn extraction_is_flat_and_omits_scripts() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cancel = AtomicBool::new(false);
        unpack(
            package(&[
                "sd-cli",
                "sd-server",
                "libggml.so.1",
                "stable-diffusion.cpp.txt",
                "start-server.bat",
            ])?,
            dir.path(),
            &cancel,
        )?;
        assert_eq!(fs::read_dir(dir.path())?.count(), 3);
        for bad in [
            "../escape",
            "/absolute",
            "C:foo",
            r"..\file",
            "..",
            ".hidden",
        ] {
            assert!(unpack(package(&[bad])?, dir.path(), &cancel).is_err());
        }
        Ok(())
    }

    #[test]
    #[ignore = "Downloads the official release and runs --list-devices on a supported platform"]
    fn install_real_engine() -> Result<()> {
        let root = tempfile::tempdir()?;
        let engine = engines().pop().context("Unsupported platform")?;
        let path = install_engine(&engine, root.path(), &AtomicBool::new(false), |_, _| {})?;
        let status = std::process::Command::new(path)
            .arg("--list-devices")
            .status()?;
        ensure!(status.success(), "Installed engine could not list devices");
        Ok(())
    }
}

#[test]
#[ignore = "Downloads verified face, hand and person detectors and an ONNX runtime"]
fn install_detectors() -> Result<()> {
    let root = tempfile::tempdir()?;
    for starter in starter_weights().into_iter().skip(1) {
        let fetch = || install_weight(&starter, root.path(), &AtomicBool::new(false), |_, _| {});
        let path = fetch()?;
        assert_eq!(fetch()?, path);
        assert_eq!(path.metadata()?.len(), starter.file.size);
    }
    Ok(())
}
