//! Split one selected checkpoint into the local component layout that the
//! pinned Plakat trainer reads. The temporary snapshot is private to this job.
//! There is no change to the default bases or the user's Hugging Face cache.
mod layout;
#[cfg(test)]
mod tests;

use super::*;
use layout::{Component, Layout};
use sha2::{Digest, Sha256};
use std::io::Seek;

const MARKER: &str = "training-base.txt";

fn active(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Canceled");
    Ok(())
}

// hf-hub 0.4.3 resolves refs/main before snapshots/<revision>/<filename>.
// These directories live only inside a disposable, job-owned cache root.
fn snapshot(root: &Path, repo: &str) -> Result<PathBuf> {
    let folder = root.join(format!("models--{}", repo.replace('/', "--")));
    fs::create_dir_all(folder.join("refs"))?;
    fs::write(folder.join("refs/main"), "local")?;
    let snapshot = folder.join("snapshots/local");
    fs::create_dir_all(&snapshot)?;
    Ok(snapshot)
}

fn header(component: &Component) -> Result<Vec<u8>> {
    let mut entries: Vec<_> = component.iter().collect();
    entries.sort_by_key(|(_, slice)| slice.info.data_offsets.0);
    let mut end = 0;
    let mut fields = Vec::with_capacity(entries.len());
    for (name, slice) in entries {
        let mut info = slice.info.clone();
        let size = info.data_offsets.1 - info.data_offsets.0;
        info.data_offsets = (end, end + size);
        end += size;
        fields.push((name.clone(), info));
    }
    let mut bytes = serde_json::to_vec(&Metadata::new(None, fields)?)?;
    bytes.resize(bytes.len().next_multiple_of(8), b' ');
    Ok(bytes)
}

// Original OpenCLIP stores x @ P, whereas the Diffusers linear layer uses
// x @ weight.T. Only the small, validated CLIP-G projection needs a copy.
fn transpose(bytes: &[u8], width: usize) -> Result<Vec<u8>> {
    ensure!(
        width > 0 && bytes.len().is_multiple_of(width * width),
        "Invalid projection shape"
    );
    let stride = bytes.len() / (width * width);
    let mut out = vec![0; bytes.len()];
    for row in 0..width {
        for col in 0..width {
            let src = (row * width + col) * stride;
            let dst = (col * width + row) * stride;
            out[dst..dst + stride].copy_from_slice(&bytes[src..src + stride]);
        }
    }
    Ok(out)
}

// One sequential pass over the source, including the header and any skipped
// tensors, computes the exact file digest while copying the selected ranges.
fn split(
    source: &mut File,
    total: u64,
    data_start: u64,
    outputs: &[(&Component, PathBuf)],
    cancel: &AtomicBool,
    report: &mut dyn FnMut(u64, u64),
) -> Result<String> {
    let mut files = Vec::new();
    let mut pieces = Vec::new();
    for (index, (plan, dest)) in outputs.iter().enumerate() {
        fs::create_dir_all(dest.parent().context("Missing component folder")?)?;
        let mut file = File::create_new(dest)?;
        let meta = header(plan)?;
        file.write_all(&(meta.len() as u64).to_le_bytes())?;
        file.write_all(&meta)?;
        files.push(file);
        for slice in plan.values() {
            let (a, b) = slice.info.data_offsets;
            pieces.push((
                data_start + a as u64,
                data_start + b as u64,
                index,
                slice.transpose,
            ));
        }
    }
    pieces.sort_unstable();
    pieces.push((total, total, 0, false));
    source.rewind()?;
    let mut hash = Sha256::new();
    let mut buffer = vec![0; 1024 * 1024];
    let mut cursor = 0;
    report(0, total);
    for (start, end, index, flip) in pieces {
        ensure!(
            start >= cursor && end <= total,
            "Invalid checkpoint tensor ranges"
        );
        for limit in [start, end] {
            while cursor < limit {
                active(cancel)?;
                let n = (limit - cursor).min(buffer.len() as u64) as usize;
                if flip && cursor == start {
                    ensure!(end - start <= 1280 * 1280 * 4, "Invalid CLIP projection");
                    let mut values = vec![0; (end - start) as usize];
                    source.read_exact(&mut values)?;
                    hash.update(&values);
                    files[index].write_all(&transpose(&values, 1280)?)?;
                    cursor = end;
                } else {
                    let part = &mut buffer[..n];
                    source.read_exact(part)?;
                    hash.update(&*part);
                    if cursor >= start {
                        files[index].write_all(part)?;
                    }
                    cursor += n as u64;
                }
                report(cursor, total);
            }
        }
    }
    drop(files);
    for (_, path) in outputs {
        let mut file = File::open(path)?;
        let size = file.metadata()?.len();
        crate::catalog::tensor_header(&mut file, size)
            .context("Incomplete local training component")?;
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn check_resume(resume: Option<&Path>, identity: &str) -> Result<()> {
    if let Some(parent) = resume.and_then(Path::parent) {
        let marker = parent.join(MARKER);
        if marker.try_exists()? {
            let saved = fs::read_to_string(marker)?;
            ensure!(
                saved.trim() == identity,
                "Resume with the original training checkpoint or clear Resume"
            );
        }
    }
    Ok(())
}

pub(super) fn prepare(
    t: &Training,
    dir: &Path,
    command: &mut Command,
    cancel: &AtomicBool,
    report: &mut dyn FnMut(u64, u64),
) -> Result<Option<TempDir>> {
    let Some(path) = &t.checkpoint else {
        let identity = format!("standard:{}", t.base);
        check_resume(t.resume.as_deref(), &identity)?;
        crate::runtime::atomic_bytes(&dir.join(MARKER), identity.as_bytes())?;
        return Ok(None);
    };
    active(cancel)?;
    ensure!(
        path.extension()
            .is_some_and(|v| v.eq_ignore_ascii_case("safetensors")),
        "Local training needs a complete .safetensors checkpoint"
    );
    ensure!(
        path.is_file(),
        "Training checkpoint unavailable. Reconnect the drive or select a new base."
    );
    let mut source = File::open(path).context("Open the selected training checkpoint")?;
    let before = source.metadata()?;
    let total = before.len();
    if let Some(stamp) = &t.checkpoint_stamp {
        ensure!(
            stamp.bytes == total && crate::catalog::modified_ms(&source) == Some(stamp.modified_ms),
            "Training checkpoint changed since indexing. Re-select the file in Train."
        );
    }
    let meta =
        crate::catalog::tensor_header(&mut source, total).context("Invalid training checkpoint")?;
    let plan = Layout::plan(&meta, &t.base)?;
    let data_start = total - meta.data_len() as u64;
    let required = scratch_bytes(total);
    ensure!(
        fs2::available_space(dir)? >= required,
        "Free at least {:.1} GB for temporary training components",
        required as f64 / 1e9
    );
    let root = tempfile::Builder::new()
        .prefix(".local-base-")
        .tempdir_in(dir)?;
    ensure!(
        root.path().to_str().is_some(),
        "Choose a UTF-8 training cache path"
    );
    let repo = match t.base.as_str() {
        "sdxl" => "stabilityai/stable-diffusion-xl-base-1.0",
        "sd15" => "stable-diffusion-v1-5/stable-diffusion-v1-5",
        "sd21" => "nlightcho/stable-diffusion-2-1",
        _ => anyhow::bail!("Unsupported training family"),
    };
    let snap = snapshot(root.path(), repo)?;
    let vae = snap.join("vae/diffusion_pytorch_model.fp16.safetensors");
    let mut files = vec![
        (
            &plan.unet,
            snap.join("unet/diffusion_pytorch_model.fp16.safetensors"),
        ),
        (&plan.vae, vae.clone()),
        (&plan.clip, snap.join("text_encoder/model.fp16.safetensors")),
    ];
    if t.base == "sdxl" {
        files.push((
            &plan.second,
            snap.join("text_encoder_2/model.fp16.safetensors"),
        ));
    }
    let digest = split(&mut source, total, data_start, &files, cancel, report)?;
    let after = source.metadata()?;
    ensure!(
        total == after.len() && before.modified().ok() == after.modified().ok(),
        "Checkpoint changed during preparation. Re-select the file."
    );
    if let Some(expected) = &t.checkpoint_sha256 {
        ensure!(
            digest.eq_ignore_ascii_case(expected),
            "Training checkpoint changed. Check the indexed model and re-select it."
        );
    }
    check_resume(t.resume.as_deref(), &digest)?;
    let assets = dir
        .parent()
        .filter(|p| p.ends_with("runs"))
        .and_then(Path::parent)
        .unwrap_or(dir)
        .join("training-base");
    for (second, folder) in [(false, "tokenizer"), (true, "tokenizer_2")] {
        if second && t.base != "sdxl" {
            continue;
        }
        active(cancel)?;
        let tokenizer = cache::tokenizer(&assets, second, cancel)?;
        fs::create_dir_all(snap.join(folder))?;
        fs::copy(tokenizer, snap.join(folder).join("tokenizer.json"))?;
    }
    // Plakat uses a separate repo alias for its FP16 SDXL VAE on GPUs.
    // Bind that lookup to the same selected VAE, never the stock replacement.
    if t.base == "sdxl" {
        let alias = snapshot(root.path(), "madebyollin/sdxl-vae-fp16-fix")?
            .join("diffusion_pytorch_model.safetensors");
        if fs::hard_link(&vae, &alias).is_err() {
            fs::copy(&vae, &alias)?;
        }
    }
    active(cancel)?;
    command.env("PLAKAT_CACHE_DIR", root.path());
    crate::runtime::atomic_bytes(&dir.join(MARKER), digest.as_bytes())?;
    Ok(Some(root))
}
