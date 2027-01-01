//! Verified, resumable installs. A successful network request alone is
//! insufficient to promote a partial file to the library.
use super::{
    Model,
    local::inspect,
    network::{download_url, request, send},
};
use anyhow::{Context, Result, bail, ensure};
use reqwest::{
    StatusCode,
    header::{CONTENT_RANGE, ETAG, IF_RANGE, RANGE},
};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Seek, Write},
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::{NamedTempFile, TempPath};

pub(super) struct Delivery {
    pub body: Box<dyn Read>,
    pub validator: Option<String>,
    pub partial: bool,
}

fn check(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Installation canceled.");
    Ok(())
}

// Only strong opaque validators can identify the previous representation.
// The signed CDN URL and account token are never stored on disk.
fn strong(s: &str) -> bool {
    s.len() >= 2
        && s.len() <= 512
        && s.starts_with('"')
        && s.ends_with('"')
        && s.as_bytes()[1..s.len() - 1]
            .iter()
            .all(|&b| (33..=126).contains(&b) && b != b'"')
}

fn fetch(
    model: &Model,
    token: Option<&str>,
    offset: u64,
    validator: Option<&str>,
) -> Result<Delivery> {
    let mut req = request(download_url(model)?, token)?;
    if let Some(tag) = validator {
        req = req
            .header(RANGE, format!("bytes={offset}-"))
            .header(IF_RANGE, tag);
    }
    let response = send(req)?;
    let tag = response
        .headers()
        .get(ETAG)
        .and_then(|v| v.to_str().ok())
        .filter(|v| strong(v))
        .map(str::to_owned);
    let partial = response.status() == StatusCode::PARTIAL_CONTENT;
    if partial {
        ensure!(
            validator.is_some() && tag.as_deref() == validator,
            "File changed during transfer. Refresh the catalog."
        );
        let expected = format!("bytes {offset}-{}/{}", model.bytes - 1, model.bytes);
        let range = response
            .headers()
            .get(CONTENT_RANGE)
            .and_then(|v| v.to_str().ok());
        ensure!(
            range == Some(&expected),
            "Provider returned an incorrect byte range."
        );
    }
    if let Some(received) = response.content_length() {
        let expected = if partial {
            model.bytes - offset
        } else {
            model.bytes
        };
        ensure!(
            expected == received,
            "Provider file size changed. Refresh the catalog."
        );
    }
    Ok(Delivery {
        body: Box::new(response),
        validator: tag,
        partial,
    })
}

fn hash_prefix(file: &mut File, len: u64, cancel: &AtomicBool) -> Result<Sha256> {
    let mut hash = Sha256::new();
    let mut buf = vec![0; 256 * 1024];
    let mut done = 0;
    file.rewind()?;
    loop {
        check(cancel)?;
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hash.update(&buf[..n]);
        done += n as u64;
        ensure!(done <= len, "File changed during verification.");
    }
    ensure!(done == len, "File changed during verification.");
    Ok(hash)
}

fn space(dir: &Path, bytes: u64) -> Result<()> {
    let free = fs2::available_space(dir)?;
    ensure!(
        free >= bytes,
        "Not enough storage. Free at least {} more MiB.",
        bytes.saturating_sub(free).div_ceil(1024 * 1024)
    );
    Ok(())
}

fn verify(file: &mut File, model: &Model, hash: Sha256) -> Result<()> {
    ensure!(
        file.metadata()?.len() == model.bytes,
        "File size does not match the catalog."
    );
    ensure!(
        format!("{:x}", hash.finalize()).eq_ignore_ascii_case(&model.sha256),
        "SHA-256 mismatch. The file was not installed."
    );
    let (kind, _) = inspect(file, model.bytes)?;
    ensure!(
        kind == model.kind,
        "The file does not match its advertised model type."
    );
    Ok(())
}

// Provider labels are untrusted. Keep each part bounded in UTF-8 bytes,
// including on filesystems with a 255-byte component limit.
fn label_part(label: &str, limit: usize) -> String {
    let mut part = String::new();
    let mut space = false;
    for c in label.chars() {
        if !c.is_alphanumeric() && !matches!(c, '-' | '_' | '.' | '(' | ')' | '+') {
            space = true;
            continue;
        }
        if space && !part.is_empty() {
            part.push(' ');
        }
        space = false;
        if c == '.' && part.ends_with('.') {
            continue;
        }
        if part.len() + c.len_utf8() > limit {
            break;
        }
        part.push(c);
    }
    part.trim_matches([' ', '.', '-']).to_owned()
}

fn display_stem(model: &Model) -> String {
    let mut title = label_part(&model.name, 80);
    if title.is_empty() {
        title = if model.kind == super::Kind::Lora {
            "LoRA"
        } else {
            "Model"
        }
        .into();
    }
    // Windows also treats device names followed by a period as reserved.
    let first = title
        .split('.')
        .next()
        .unwrap_or_default()
        .trim_end()
        .to_ascii_uppercase();
    if matches!(first.as_str(), "AUX" | "CON" | "NUL" | "PRN")
        || first
            .strip_prefix("LPT")
            .or_else(|| first.strip_prefix("COM"))
            .is_some_and(|s| {
                matches!(
                    s,
                    "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" | "¹" | "²" | "³"
                )
            })
    {
        title.insert(0, '_');
    }
    let version = label_part(&model.version, 36);
    if !version.is_empty() && !version.eq_ignore_ascii_case(&title) {
        title.push_str(" - ");
        title.push_str(&version);
    }
    title
}

// A provider can change titles or mirror a version under a different name.
// The short suffix only narrows the search. Never reuse a file on that basis.
fn find_existing(
    dir: &Path,
    dest: &Path,
    legacy: &Path,
    suffix: &str,
    model: &Model,
    cancel: &AtomicBool,
) -> Result<Option<Model>> {
    let verify_at = |path: &Path| -> Result<Model> {
        let meta = path.symlink_metadata()?;
        ensure!(
            meta.is_file() && meta.len() == model.bytes,
            "Unexpected install target. Check the existing model file."
        );
        let mut file = File::open(path)?;
        let hash = hash_prefix(&mut file, model.bytes, cancel)?;
        verify(&mut file, model, hash)?;
        let mut found = model.clone();
        found.path = Some(path.to_owned());
        found.modified_ms = super::local::modified_ms(&file);
        Ok(found)
    };
    for path in [dest, legacy] {
        match path.symlink_metadata() {
            Ok(_) => return verify_at(path).map(Some),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
            Err(e) => return Err(e.into()),
        }
    }
    for entry in fs::read_dir(dir)? {
        check(cancel)?;
        let entry = entry?;
        if entry
            .file_name()
            .as_encoded_bytes()
            .ends_with(suffix.as_bytes())
            && let Ok(found) = verify_at(&entry.path())
        {
            return Ok(Some(found));
        }
    }
    check(cancel)?;
    Ok(None)
}

/// Installs one public SafeTensor without overwriting an existing file.
/// Send the token only for the exact provider selected by the user.
pub fn install(
    model: &Model,
    dir: &Path,
    token: Option<&str>,
    cancel: &AtomicBool,
    progress: impl FnMut(u64, u64),
) -> Result<Model> {
    install_with(model, dir, cancel, progress, |offset, tag| {
        fetch(model, token, offset, tag)
    })
}

pub(super) fn install_with(
    model: &Model,
    dir: &Path,
    cancel: &AtomicBool,
    mut progress: impl FnMut(u64, u64),
    get: impl FnOnce(u64, Option<&str>) -> Result<Delivery>,
) -> Result<Model> {
    check(cancel)?;
    download_url(model)?;
    fs::create_dir_all(dir)?;
    let dir = dir.canonicalize()?;
    // Preserve the original staging names so interrupted downloads can
    // resume across upgrades and provider title changes.
    let digest = model.sha256.to_ascii_lowercase(); // validated by download_url
    let stem = format!("bns-{digest}");
    let suffix = format!(" [{}].safetensors", &digest[..12]);
    let dest = dir.join(format!("{}{suffix}", display_stem(model)));
    let legacy = dir.join(format!("{stem}.safetensors"));
    if let Some(existing) = find_existing(&dir, &dest, &legacy, &suffix, model, cancel)? {
        progress(model.bytes, model.bytes);
        return Ok(existing);
    }
    let part = dir.join(format!(".{stem}.part"));
    let tagfile = dir.join(format!(".{stem}.etag"));
    let mut installed = model.clone();
    installed.path = Some(dest.clone());
    // Inspect links themselves, including dangling ones. Only create new files
    // with create_new to avoid following links introduced between checks.
    let regular_file = |path: &Path| -> Result<bool> {
        match path.symlink_metadata() {
            Ok(meta) => {
                ensure!(meta.is_file(), "Invalid staging file.");
                Ok(true)
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(false),
            Err(e) => Err(e.into()),
        }
    };
    regular_file(&tagfile)?;
    let new = !regular_file(&part)?;
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .create_new(new)
        .open(&part)?;
    file.try_lock()
        .context("This model is already being installed.")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        ensure!(file.metadata()?.nlink() == 1, "Unexpected staging link.");
    }
    let mut done = file.metadata()?.len();
    ensure!(
        done <= model.bytes,
        "The partial file is unexpectedly large."
    );
    let mut hash = Sha256::new();
    if done == model.bytes {
        hash = hash_prefix(&mut file, done, cancel)?;
    } else {
        let tag = if done > 0 && tagfile.metadata().is_ok_and(|m| m.len() <= 512) {
            fs::read_to_string(&tagfile).ok().filter(|t| strong(t))
        } else {
            None
        };
        if tag.is_none() && done != 0 {
            // Starting from zero releases the unresumable prefix before the
            // free-space check, important on a nearly full volume.
            file.set_len(0)?;
            done = 0;
        }
        space(&dir, model.bytes - done)?;
        let mut delivery = get(done, tag.as_deref())?;
        if delivery.partial {
            ensure!(
                done > 0 && tag == delivery.validator,
                "Unverified partial response."
            );
            hash = hash_prefix(&mut file, done, cancel)?;
        } else {
            file.set_len(0)?;
            file.rewind()?;
            done = 0;
            space(&dir, model.bytes)?;
            let mut meta = NamedTempFile::new_in(&dir)?;
            meta.write_all(delivery.validator.as_deref().unwrap_or_default().as_bytes())?;
            meta.persist(&tagfile)?;
        }
        progress(done, model.bytes);
        let mut buf = vec![0; 256 * 1024];
        loop {
            check(cancel)?;
            let n = delivery
                .body
                .read(&mut buf)
                .map_err(|_| anyhow::anyhow!("Download interrupted. Retry to continue."))?;
            if n == 0 {
                break;
            }
            ensure!(
                done + n as u64 <= model.bytes,
                "Provider sent more data than expected."
            );
            file.write_all(&buf[..n])?;
            hash.update(&buf[..n]);
            done += n as u64;
            if done < model.bytes {
                progress(done, model.bytes);
            }
        }
        file.sync_all()?;
        ensure!(
            done == model.bytes,
            "Download incomplete. Retry to continue."
        );
    }
    check(cancel)?;
    if let Err(error) = verify(&mut file, model, hash) {
        file.set_len(0)?;
        bail!(error)
    }
    check(cancel)?;
    // No expensive copy between verification and promotion. Existing files
    // win any race with another process publishing the same digest.
    TempPath::try_from_path(part)?.persist_noclobber(&dest)?;
    installed.modified_ms = super::local::modified_ms(&file);
    let _ = fs::remove_file(tagfile);
    progress(done, model.bytes);
    Ok(installed)
}

/// Verify an already authorized file in place. Only a version-specific model
/// hash can attach a file to a listing. A filename or matching size alone
/// never suffices. No local name or bytes are sent to the provider.
pub fn attach_file(model: &Model, path: &Path) -> Result<Model> {
    ensure!(
        super::valid_model_url(&model.source, &model.url) && model.kind != super::Kind::Other,
        "Select a provider model."
    );
    ensure!(
        path.to_str().is_some()
            && path
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("safetensors"))
            && path.symlink_metadata()?.is_file(),
        "Choose a regular .safetensors file."
    );
    let path = path.canonicalize()?;
    let mut file = File::open(&path)?;
    let bytes = file.metadata()?.len();
    ensure!(
        (10..=128 * 1024 * 1024 * 1024).contains(&bytes),
        "Unexpected file size."
    );
    let modified = super::local::modified_ms(&file);
    let hashes = if super::tensor::supports(&model.source) {
        super::tensor::details(model, bytes)?
    } else {
        ensure!(
            bytes == model.bytes && model.sha256.len() == 64,
            "No matching provider size or SHA-256. Check the version or import the file separately."
        );
        vec![model.sha256.to_ascii_lowercase()]
    };
    let hash = hash_prefix(&mut file, bytes, &AtomicBool::new(false))?;
    let digest = format!("{:x}", hash.finalize());
    ensure!(
        hashes.contains(&digest),
        "SHA-256 mismatch. Check that the file matches this model version."
    );
    ensure!(
        inspect(&mut file, bytes)?.0 == model.kind,
        "Unexpected model type."
    );
    ensure!(
        super::local::modified_ms(&file) == modified && file.metadata()?.len() == bytes,
        "File changed during verification."
    );
    let mut result = model.clone();
    result.modified_ms = modified;
    result.bytes = bytes;
    result.sha256 = digest;
    result.path = Some(path);
    Ok(result)
}
