use super::{Kind, Model, merge};
use anyhow::{Context, Result, bail, ensure};
use safetensors::tensor::Metadata;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};
use walkdir::WalkDir;

fn family_hint(name: &str) -> Option<&'static str> {
    let name = name.to_ascii_lowercase();
    [
        ("sdxs", "SDXS"),
        ("illustrious", "Illustrious"),
        ("noobai", "NoobAI"),
        ("noob-ai", "NoobAI"),
        ("pony", "Pony"),
        ("sd_xl", "SDXL 1.0"),
        ("sd-xl", "SDXL 1.0"),
        ("sd xl", "SDXL 1.0"),
        ("stable-diffusion-xl", "SDXL 1.0"),
        ("sdxl", "SDXL 1.0"),
        ("stable-diffusion-v1", "SD 1.5"),
        ("sd_v1", "SD 1.5"),
        ("sd1.5", "SD 1.5"),
        ("sd 1.5", "SD 1.5"),
        ("sd-1.5", "SD 1.5"),
        ("sd_1.5", "SD 1.5"),
        ("sd15", "SD 1.5"),
        ("stable-diffusion-v2", "SD 2.1"),
        ("sd_v2", "SD 2.1"),
        ("flux.1-dev", "Flux.1 D"),
        ("flux1-dev", "Flux.1 D"),
        ("flux.1-schnell", "Flux.1 S"),
        ("flux1-schnell", "Flux.1 S"),
        ("z-image-turbo", "ZImageTurbo"),
        ("qwen-image", "Qwen"),
    ]
    .into_iter()
    .find_map(|(key, family)| {
        (name.contains(key) && !(key == "pony" && name.contains("ponytail"))).then_some(family)
    })
}

/// Bound header allocation independently of the weight file size. Safetensors'
/// Metadata deserializer validates contiguous offsets, dtype widths and shapes.
pub(super) fn inspect(file: &mut File, bytes: u64) -> Result<(Kind, Option<&'static str>)> {
    let (kind, family, _) = read_header(file, bytes)?;
    Ok((kind, family))
}

#[derive(Default)]
struct Credits {
    creator: String,
    tags: Vec<String>,
    triggers: Vec<String>,
}

fn labels(raw: Option<&str>) -> Vec<String> {
    let Some(raw) = raw.filter(|t| t.len() <= 16384) else {
        return vec![];
    };
    let raw = raw.trim();
    let input = if raw.starts_with('[') {
        serde_json::from_str::<Vec<String>>(raw).unwrap_or_default()
    } else {
        raw.split([',', ';']).take(128).map(str::to_owned).collect()
    };
    let mut seen = std::collections::HashSet::new();
    input
        .iter()
        .take(128)
        .map(|word| word.trim())
        .filter(|word| {
            !word.is_empty()
                && word.len() <= 256
                && !word.chars().any(char::is_control)
                && seen.insert(word.to_lowercase())
        })
        .map(str::to_owned)
        .collect()
}

pub(crate) fn tensor_header(file: &mut File, bytes: u64) -> Result<Metadata> {
    file.rewind()?;
    let mut len = [0; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    ensure!(
        len > 1 && len <= 64 * 1024 * 1024 && 8 + len < bytes,
        "Invalid safetensors header length."
    );
    let mut buf = vec![0; len as usize];
    file.read_exact(&mut buf)?;
    ensure!(buf.first() == Some(&b'{'), "Invalid safetensors header.");
    let metadata: Metadata = serde_json::from_slice(&buf).context("Invalid tensor metadata.")?;
    ensure!(
        metadata.data_len() as u64 == bytes - len - 8,
        "File length does not match tensor metadata."
    );
    Ok(metadata)
}

// Both the 2B and 2.9B releases have a built-in prompt adapter. It isn't
// the Qwen text encoder. Never infer a split export from a display name.
pub(crate) fn is_anima(metadata: &Metadata) -> bool {
    ["model.diffusion_model.", "diffusion_model.", ""]
        .iter()
        .any(|prefix| {
            [
                "llm_adapter.embed.weight",
                "blocks.0.adaln_modulation_cross_attn.1.weight",
            ]
            .iter()
            .all(|key| metadata.info(&format!("{prefix}{key}")).is_some())
        })
}

fn read_header(file: &mut File, bytes: u64) -> Result<(Kind, Option<&'static str>, Credits)> {
    let metadata = tensor_header(file, bytes)?;
    let get = |key: &str| metadata.metadata().as_ref()?.get(key).map(String::as_str);
    let mut family = [
        "ss_base_model_version",
        "modelspec.architecture",
        "ss_sd_model_name",
    ]
    .into_iter()
    .filter_map(get)
    .find_map(family_hint);
    if is_anima(&metadata) {
        family = Some("Anima");
    }
    let mut lora =
        get("ss_network_module").is_some_and(|s| s.contains("lora") || s.contains("lycoris"));
    let mut checkpoint = family == Some("Anima");
    for (key, info) in metadata.tensors() {
        lora |= key.starts_with("lora_")
            || key.contains(".lora_")
            || key.contains(".lora.")
            || key.contains(".hada_")
            || key.contains(".lokr_");
        checkpoint |= key.starts_with("model.diffusion_model.")
            || key.starts_with("diffusion_model.")
            || key.starts_with("double_blocks.")
            || key.starts_with("transformer_blocks.")
            || key.starts_with("unet.")
            || key.starts_with("down_blocks.");
        if family.is_none() {
            family = if key.starts_with("lora_te2_text_model")
                || key.starts_with("conditioner.embedders.1.")
            {
                Some("SDXL 1.0")
            } else if key.ends_with("attn2.to_k.weight")
                || key.ends_with("attn2.to_v.weight")
                || key.ends_with("attn2_to_k.lora_down.weight")
                || key.ends_with("attn2_to_v.lora_down.weight")
                || key.ends_with("attn2.to_k.lora_A.weight")
                || key.ends_with("attn2.to_v.lora_A.weight")
                || key.ends_with("attn2.to_k.lora_down.weight")
                || key.ends_with("attn2.to_v.lora_down.weight")
            {
                match info.shape.last() {
                    Some(768) => Some("SD 1.5"),
                    Some(1024) => Some("SD 2.1"),
                    Some(2048) => Some("SDXL 1.0"),
                    _ => None,
                }
            } else {
                None
            }
        }
    }
    let kind = if lora {
        Kind::Lora
    } else if checkpoint {
        Kind::Checkpoint
    } else {
        Kind::Other
    };
    // Read explicit catalog metadata only. Training captions, tag frequency
    // tables and other private training metadata never become filter chips.
    let credits = Credits {
        creator: get("modelspec.author")
            .map(str::trim)
            .filter(|v| v.len() <= 256 && !v.chars().any(char::is_control))
            .unwrap_or_default()
            .to_owned(),
        tags: labels(get("modelspec.tags")),
        triggers: labels(get("modelspec.trigger_phrase")),
    };
    Ok((kind, family, credits))
}

/// GGUF weights are accepted as local user files only. Check the fixed header
/// here and let the selected engine perform version-specific validation.
fn gguf(file: &mut File, bytes: u64) -> Result<(Kind, Option<&'static str>)> {
    let mut h = [0; 24];
    file.read_exact(&mut h)?;
    let version = u32::from_le_bytes(h[4..8].try_into()?);
    let count = u64::from_le_bytes(h[8..16].try_into()?);
    ensure!(
        &h[..4] == b"GGUF" && (2..=3).contains(&version) && count > 0 && count <= (bytes - 24) / 24,
        "Invalid GGUF header."
    );
    Ok((Kind::Checkpoint, None))
}

pub(crate) fn modified_ms(file: &File) -> Option<u64> {
    file.metadata()
        .ok()?
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_millis()
        .try_into()
        .ok()
}

fn local(path: &Path) -> Result<Model> {
    ensure!(
        path.to_str().is_some(),
        "The library needs a Unicode file path."
    );
    let mut file = File::open(path)?;
    let bytes = file.metadata()?.len();
    let name = path
        .file_stem()
        .and_then(|s| s.to_str())
        .context("Unsupported filename.")?;
    let (kind, family, credits) = match path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase()
        .as_str()
    {
        "safetensors" => read_header(&mut file, bytes)?,
        "gguf" => {
            let (kind, family) = gguf(&mut file, bytes)?;
            (kind, family, Credits::default())
        }
        _ => bail!("Choose a .safetensors or .gguf model."),
    };
    Ok(Model {
        path: Some(path.to_owned()),
        modified_ms: modified_ms(&file),
        source: "Local".to_owned(),
        creator: credits.creator,
        tags: credits.tags,
        triggers: credits.triggers,
        bytes,
        kind,
        name: name.to_owned(),
        family: family
            .or_else(|| family_hint(name))
            .unwrap_or("Unknown")
            .into(),
        ..Model::default()
    })
}

fn sample(path: &Path, len: u64) -> Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut buf = [0; 4096];
    let count = len.min(4096) as usize;
    let mut hasher = Sha256::new();
    for pos in [0, (len - count as u64) / 2, len - count as u64] {
        file.seek(SeekFrom::Start(pos))?;
        file.read_exact(&mut buf[..count])?;
        hasher.update(&buf[..count]);
    }
    Ok(hasher.finalize().into())
}

fn deduplicate(mut models: Vec<Model>) -> Result<Vec<Model>> {
    let mut sizes: HashMap<u64, Vec<usize>> = HashMap::new();
    for (index, model) in models.iter().enumerate() {
        sizes.entry(model.bytes).or_default().push(index);
    }
    // Most adapters of the same rank have similar sizes. Avoid re-reading
    // multi-GB weights unless three small windows all match another file.
    for (size, indices) in sizes.into_iter().filter(|(_, v)| v.len() > 1) {
        let mut buckets: HashMap<_, Vec<usize>> = HashMap::new();
        for i in indices {
            let key = sample(models[i].path.as_ref().unwrap(), size)?;
            buckets.entry(key).or_default().push(i);
        }
        for group in buckets.into_values().filter(|g| g.len() > 1) {
            for i in group {
                let mut file = File::open(models[i].path.as_ref().unwrap())?;
                let mut hash = Sha256::new();
                ensure!(
                    std::io::copy(&mut file, &mut hash)? == size,
                    "File changed while indexing."
                );
                models[i].sha256 = format!("{:x}", hash.finalize());
            }
        }
    }
    let mut unique = Vec::new();
    merge(&mut unique, models);
    Ok(unique)
}

/// Index in place. Never follow nested symlinks, execute a pickle, unpack a
/// downloaded archive or rename an input file. A bad file cannot block siblings.
pub fn scan(path: &Path) -> Result<Vec<Model>> {
    scan_report(path).map(|(items, _)| items)
}

pub fn scan_report(path: &Path) -> Result<(Vec<Model>, Vec<String>)> {
    let root = path.canonicalize().context("Cannot open model location.")?;
    if root.is_file() {
        return Ok((vec![local(&root)?], vec![]));
    }
    ensure!(root.is_dir(), "Choose a model file or directory.");
    let mut entries = Vec::new();
    let mut warnings = Vec::new();
    let mut count = 0usize;
    let mut warn = |detail: String| {
        count += 1;
        if warnings.len() < 4 {
            warnings.push(detail);
        }
    };
    for entry in WalkDir::new(root).follow_links(false).sort_by_file_name() {
        let e = match entry {
            Ok(e) => e,
            Err(e) => {
                warn(e.to_string());
                continue;
            }
        };
        if !e.file_type().is_file() {
            continue;
        }
        let path = e.path();
        if !path.extension().is_some_and(|ext| {
            ext.eq_ignore_ascii_case("safetensors") || ext.eq_ignore_ascii_case("gguf")
        }) {
            continue;
        }
        match local(path) {
            Ok(model) => entries.push(model),
            Err(e) => {
                warn(format!("{} · {e:#}", path.display()));
            }
        }
    }
    if count > 0 {
        let noun = if count == 1 { "entry" } else { "entries" };
        warnings.insert(0, format!("Skipped {count} unreadable {noun}"));
        if entries.is_empty() {
            bail!("{}", warnings.join("\n"));
        }
    }
    Ok((deduplicate(entries)?, warnings))
}
