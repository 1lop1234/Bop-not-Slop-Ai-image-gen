//! Optional, application-owned training cache. Never edit a user's shared Hub cache.
use anyhow::{Context, Result, ensure};
use reqwest::{
    StatusCode,
    blocking::Client,
    header::{CONTENT_RANGE, RANGE},
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Duration,
};

type Asset = (&'static str, &'static str, &'static str, u64, &'static str);
const SD15: &str = "stable-diffusion-v1-5/stable-diffusion-v1-5";
const REV: &str = "451f4fe16113bff5a5d2269ed5ad43b0592e9a14";
const FILES: [Asset; 4] = [
    (
        "openai/clip-vit-large-patch14",
        "32bd64288804d66eefd0ccbe215aa642df71cc41",
        "tokenizer.json",
        2224003,
        "a83e0809aa4c3af7208b2df632a7a69668c6d48775b3c3fe4e1b1199d1f8b8f4",
    ),
    (
        SD15,
        REV,
        "text_encoder/model.fp16.safetensors",
        246144864,
        "77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e",
    ),
    (
        SD15,
        REV,
        "vae/diffusion_pytorch_model.fp16.safetensors",
        167335342,
        "4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c",
    ),
    (
        SD15,
        REV,
        "unet/diffusion_pytorch_model.fp16.safetensors",
        1719125304,
        "c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21",
    ),
];

fn folder(root: &Path, repo: &str) -> PathBuf {
    root.join(format!("models--{}", repo.replace('/', "--")))
}
fn location(root: &Path, (repo, rev, name, _, _): Asset) -> PathBuf {
    folder(root, repo).join("snapshots").join(rev).join(name)
}

pub fn ready(root: &Path) -> bool {
    FILES.iter().all(|&file| {
        let (repo, rev, _, len, _) = file;
        fs::read_to_string(folder(root, repo).join("refs/main")).is_ok_and(|s| s == rev)
            && location(root, file)
                .symlink_metadata()
                .is_ok_and(|m| m.is_file() && m.len() == len)
    })
}
fn verify(path: &Path, digest: &str, cancel: &AtomicBool) -> Result<()> {
    let mut hash = Sha256::new();
    let mut file = File::open(path)?;
    let mut block = vec![0; 512 * 1024];
    loop {
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let n = file.read(&mut block)?;
        if n == 0 {
            break;
        }
        hash.update(&block[..n]);
    }
    ensure!(
        format!("{:x}", hash.finalize()) == digest,
        "Invalid training component. SHA-256 mismatch."
    );
    Ok(())
}
fn fetch(
    client: &Client,
    root: &Path,
    file: Asset,
    cancel: &AtomicBool,
    mut report: impl FnMut(u64),
) -> Result<()> {
    let (repo, revision, name, size, digest) = file;
    let path = location(root, file);
    let dir = path.parent().context("Missing component folder")?;
    fs::create_dir_all(dir)?;
    if path.try_exists()? {
        ensure!(
            path.symlink_metadata()?.is_file(),
            "Expected a regular cached component"
        );
        verify(&path, digest, cancel)?;
        report(size);
        return Ok(());
    }
    let part = dir.join(format!(".{digest}.part"));
    if part.try_exists()? {
        ensure!(
            part.symlink_metadata()?.is_file(),
            "Invalid partial component"
        );
    }
    let mut out = File::options().create(true).append(true).open(&part)?;
    let mut start = out.metadata()?.len();
    ensure!(start <= size, "Partial training file is oversized");
    ensure!(
        fs2::available_space(root)? >= size - start,
        "Insufficient space for {name}"
    );
    let mut buf = vec![0; 256 * 1024];
    while start < size {
        ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
        let end = (start + 40 * 1024 * 1024).min(size);
        let mut request = client.get(format!(
            "https://huggingface.co/{repo}/resolve/{revision}/{name}"
        ));
        if start != 0 || end != size {
            request = request.header(RANGE, format!("bytes={start}-{}", end - 1));
        }
        let mut response = request.send().map_err(|e| e.without_url())?;
        let limit = match response.status() {
            StatusCode::OK if start == 0 => size,
            StatusCode::PARTIAL_CONTENT => {
                let header = format!("bytes {start}-{}/{size}", end - 1);
                ensure!(
                    response
                        .headers()
                        .get(CONTENT_RANGE)
                        .is_some_and(|v| v == header.as_str()),
                    "Unexpected response range for {name}"
                );
                end
            }
            status => anyhow::bail!(
                "Hugging Face did not return the requested data for {name} ({status}). Retry from Queue."
            ),
        };
        while start < limit {
            ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
            let max = buf.len().min((limit - start) as usize);
            let n = response.read(&mut buf[..max])?;
            ensure!(n != 0, "Transfer interrupted. Retry from Queue to resume.");
            out.write_all(&buf[..n])?;
            start += n as u64;
            report(start);
        }
    }
    out.sync_all()?;
    drop(out);
    if let Err(e) = verify(&part, digest, cancel) {
        if !cancel.load(Ordering::Relaxed) {
            fs::rename(
                &part,
                dir.join(format!(".{digest}-{}.rejected", crate::runtime::stamp())),
            )?;
        }
        return Err(e);
    }
    fs::rename(part, path)?;
    Ok(())
}
// Local SD checkpoints contain the encoders but omit the tokenizer JSON.
// Use the exact tokenizer sources in Plakat 7.21.0, cached independently
// from any model snapshot. No model repository is fetched for a local job.
pub(super) fn tokenizer(root: &Path, second: bool, cancel: &AtomicBool) -> Result<PathBuf> {
    let asset = if second {
        (
            "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k",
            "743c27bd53dfe508a0ade0f50698f99b39d03bec",
            "tokenizer.json",
            2_224_041,
            "b556ac8c99757ffb677208af34bc8c6721572114111a6e0aaf5fa69ff0b8d842",
        )
    } else {
        FILES[0]
    };
    let client = Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(90))
        .build()?;
    fetch(&client, root, asset, cancel, |_| {})
        .context("Cannot prepare the CLIP tokenizer for the local checkpoint")?;
    Ok(location(root, asset))
}

pub fn install(
    root: &Path,
    cancel: &AtomicBool,
    mut report: impl FnMut(u64, u64),
) -> Result<PathBuf> {
    let client = Client::builder()
        .https_only(true)
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(360))
        .user_agent("BopNotSlop/0.1.0")
        .build()?;
    let total = FILES.iter().map(|f| f.3).sum();
    let mut done = 0;
    for file in FILES {
        fetch(&client, root, file, cancel, |n| report(done + n, total))
            .with_context(|| format!("Downloading {}", file.2))?;
        done += file.3;
    }
    for (repo, rev, _, _, _) in [FILES[0], FILES[1]] {
        let refs = folder(root, repo).join("refs");
        fs::create_dir_all(&refs)?;
        crate::runtime::atomic_bytes(&refs.join("main"), rev.as_bytes())?;
    }
    ensure!(ready(root), "Incomplete training components");
    Ok(root.to_owned())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_incomplete_or_corrupt_cache() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let p = location(dir.path(), FILES[0]);
        fs::create_dir_all(p.parent().unwrap())?;
        fs::write(p, b"broken")?;
        assert!(!ready(dir.path()));
        assert!(install(dir.path(), &AtomicBool::new(false), |_, _| {}).is_err());
        Ok(())
    }
    #[test]
    #[ignore = "downloads the full 2.14 GB SD 1.5 training cache from Hugging Face"]
    fn live_cache() -> Result<()> {
        let d = tempfile::tempdir()?;
        let p = std::env::var_os("BOP_TEST_CACHE")
            .map(PathBuf::from)
            .unwrap_or_else(|| d.path().to_owned());
        let mut pos = 0;
        install(&p, &AtomicBool::new(false), |n, _| {
            if n / 100000000 > pos {
                pos = n / 100000000;
                eprintln!("{n}")
            }
        })?;
        assert!(ready(&p));
        Ok(())
    }
}
