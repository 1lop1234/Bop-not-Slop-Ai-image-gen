//! Detect split Anima exports from the tensor directory, never from a name
//! or a provider label. All file access runs off the UI thread.
use super::{Generation, Starter, anima_weights};
use crate::catalog;
use anyhow::{Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    borrow::Cow,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::SystemTime,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    external: [bool; 2], // Qwen 3, Qwen Image VAE
}

impl Layout {
    pub fn inspect(path: &Path) -> Option<Self> {
        if !path.extension()?.eq_ignore_ascii_case("safetensors") {
            return None;
        }
        let mut file = File::open(path).ok()?;
        let bytes = file.metadata().ok()?.len();
        let header = catalog::tensor_header(&mut file, bytes).ok()?;
        if !catalog::is_anima(&header) {
            return None;
        }
        let keys = header.tensors();
        let has = |prefixes: &[&str]| {
            keys.keys()
                .any(|k| prefixes.iter().any(|p| k.starts_with(p)))
        };
        let llm = has(&[
            "text_encoders.",
            "cond_stage_model.",
            "llm.",
            "model.embed_tokens.",
            "text_encoder.",
        ]);
        let vae = has(&["first_stage_model.", "vae.", "decoder.", "encoder."]);
        (!llm || !vae).then_some(Self {
            external: [!llm, !vae],
        })
    }

    /// Check only these known locations. Don't walk a user's drive or
    /// accept an arbitrary file just because its name resembles a match.
    fn locate(
        self,
        model: &Path,
        root: &Path,
        i: usize,
        weight: &Starter,
        cancel: &AtomicBool,
    ) -> Result<Option<PathBuf>> {
        if !self.external[i] {
            return Ok(None);
        }
        let mut folders = vec![root.join("models")];
        if let Some(dir) = model.parent() {
            folders.push(dir.to_owned());
            if let Some(parent) = dir.parent() {
                folders.push(parent.join(["text_encoders", "vae"][i]));
            }
        }
        for folder in folders {
            let path = folder.join(weight.filename());
            if verified(&path, weight.bytes, weight.digest(), cancel)? {
                return Ok(Some(path));
            }
        }
        Ok(None)
    }

    pub fn missing(self, model: &Path, root: &Path) -> [bool; 2] {
        let weights = anima_weights();
        std::array::from_fn(|i| {
            self.external[i]
                && self
                    .locate(model, root, i, &weights[i], &AtomicBool::new(false))
                    .ok()
                    .flatten()
                    .is_none()
        })
    }
}

#[derive(PartialEq, Eq)]
struct Identity {
    path: PathBuf,
    modified: SystemTime,
    digest: &'static str,
}

// Reuse successful checks while the path, size and write time match.
impl Identity {
    fn remember(self) {
        if let Ok(mut cache) = VERIFIED.lock() {
            cache.retain(|entry| entry.path != self.path);
            if cache.len() >= 16 {
                cache.remove(0);
            }
            cache.push(self);
        }
    }
}

/// The installer already streamed and verified the SHA-256. Seed the same
/// cache from the open file handle so setup doesn't read 1.45 GB twice.
pub(super) fn installed(path: &Path, file: &File, digest: &'static str) {
    if let Ok(modified) = file.metadata().and_then(|m| m.modified()) {
        Identity {
            path: path.to_owned(),
            modified,
            digest,
        }
        .remember();
    }
}

static VERIFIED: Mutex<Vec<Identity>> = Mutex::new(Vec::new());

fn verified(path: &Path, bytes: u64, digest: &'static str, cancel: &AtomicBool) -> Result<bool> {
    let Ok(meta) = path.symlink_metadata() else {
        return Ok(false);
    };
    if !meta.is_file() || meta.len() != bytes {
        return Ok(false);
    }
    let identity = meta.modified().ok().map(|modified| Identity {
        path: path.to_owned(),
        modified,
        digest,
    });
    if let Some(id) = &identity
        && VERIFIED.lock().is_ok_and(|cache| cache.contains(id))
    {
        return Ok(true);
    }
    let Ok(mut file) = File::open(path) else {
        return Ok(false);
    };
    let mut hash = Sha256::new();
    let mut buf = vec![0; 256 * 1024];
    let mut remaining = bytes;
    while remaining > 0 {
        ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
        let size = remaining.min(buf.len() as u64) as usize;
        if file.read_exact(&mut buf[..size]).is_err() {
            return Ok(false);
        }
        hash.update(&buf[..size]);
        remaining -= size as u64;
    }
    if format!("{:x}", hash.finalize()) != digest || file.metadata()?.len() != bytes {
        return Ok(false);
    }
    if let Some(id) = identity {
        if file.metadata()?.modified()? != id.modified {
            return Ok(false);
        }
        id.remember();
    }
    Ok(true)
}

/// Derive a temporary rendering recipe. A manually chosen encoder or VAE
/// always wins. Never attach these files to the next model, or to a LoRA.
pub(crate) fn resolve<'a>(
    g: &'a Generation,
    root: &Path,
    cancel: &AtomicBool,
) -> Result<Cow<'a, Generation>> {
    let Some(layout) = Layout::inspect(&g.model) else {
        return Ok(Cow::Borrowed(g));
    };
    let mut ready = g.clone();
    if layout.external == [true, true] {
        ready.split_model = true;
    }
    let weights = anima_weights();
    let mut missing = Vec::new();
    for (i, slot) in [&mut ready.llm, &mut ready.vae].into_iter().enumerate() {
        if layout.external[i] && slot.is_none() {
            *slot = layout.locate(&g.model, root, i, &weights[i], cancel)?;
            if slot.is_none() {
                missing.push(["Qwen 3 0.6B Base (LLM)", "Qwen Image VAE"][i]);
            }
        }
    }
    ensure!(
        missing.is_empty(),
        "Anima needs {}. Choose Set up Anima under Base model or select your own files in Separate weights.",
        missing.join(" and ")
    );
    Ok(Cow::Owned(ready))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::Lora;
    use serde_json::json;
    use std::fs;

    fn fixture(path: &Path, extra: &[&str]) -> Result<()> {
        let mut header = json!({});
        let mut offset = 0;
        for key in [
            "model.diffusion_model.llm_adapter.embed.weight",
            "model.diffusion_model.blocks.0.adaln_modulation_cross_attn.1.weight",
        ]
        .into_iter()
        .chain(extra.iter().copied())
        {
            header[key] = json!({"dtype":"F32","shape":[1],"data_offsets":[offset,offset+4]});
            offset += 4;
        }
        let mut header = serde_json::to_vec(&header)?;
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header);
        data.resize(data.len() + offset, 0);
        fs::write(path, data)?;
        Ok(())
    }

    #[test]
    fn detect_the_contents_and_only_ask_for_the_absent_parts() -> Result<()> {
        let root = tempfile::tempdir()?;
        let model = root.path().join("untitled.safetensors");
        let llm = "text_encoders.llm.model.embed_tokens.weight";
        let vae = "first_stage_model.decoder.conv_in.weight";
        for (parts, expected) in [
            (vec![], Some([true, true])),
            (vec![llm], Some([false, true])),
            (vec![vae], Some([true, false])),
            (vec![llm, vae], None),
        ] {
            fixture(&model, &parts)?;
            assert_eq!(catalog::scan(&model)?[0].family, "Anima");
            assert_eq!(
                Layout::inspect(&model).map(|l| l.missing(&model, root.path())),
                expected
            );
        }
        let g = Generation {
            model,
            ..Default::default()
        };
        assert!(matches!(
            resolve(&g, root.path(), &AtomicBool::new(false))?,
            Cow::Borrowed(_)
        ));
        fs::write(&g.model, b"unrecognized")?;
        assert_eq!(Layout::inspect(&g.model), None);
        Ok(())
    }

    #[test]
    fn manual_files_win_and_the_temporary_recipe_preserves_user_choices() -> Result<()> {
        let root = tempfile::tempdir()?;
        let mut g = Generation {
            model: root.path().join("no-name.safetensors"),
            prompt: "blue teapot".into(),
            loras: vec![Lora {
                path: root.path().join("test.safetensors"),
                weight: 0.8,
            }],
            ..Default::default()
        };
        fixture(&g.model, &[])?;
        let cancel = AtomicBool::new(false);
        let missing = resolve(&g, root.path(), &cancel).unwrap_err().to_string();
        assert!(missing.contains("LLM") && missing.contains("VAE"));
        g.llm = Some(root.path().join("user.gguf"));
        let missing = resolve(&g, root.path(), &cancel).unwrap_err().to_string();
        assert!(missing.contains("VAE") && !missing.contains("LLM"));
        g.vae = Some(root.path().join("user.safetensors"));
        for file in [
            g.llm.as_ref().unwrap(),
            g.vae.as_ref().unwrap(),
            &g.loras[0].path,
        ] {
            fs::write(file, b"test")?;
        }
        let ready = resolve(&g, root.path(), &cancel)?;
        assert!(ready.split_model && !g.split_model);
        assert_eq!(ready.loras, g.loras);
        let prepared = ready.prepare(&g.model, &root.path().join("result.png"))?;
        let args: Vec<_> = prepared.command.get_args().collect();
        for (flag, path) in [
            ("--llm", g.llm.unwrap()),
            ("--vae", g.vae.unwrap()),
            ("--diffusion-model", g.model),
        ] {
            assert!(
                args.windows(2)
                    .any(|p| p[0] == flag && p[1] == path.as_os_str())
            );
        }
        Ok(())
    }

    #[test]
    fn local_companions_require_verified_contents_and_support_cancellation() -> Result<()> {
        const DIGEST: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let root = tempfile::tempdir()?;
        let path = root.path().join("qwen_image_vae.safetensors");
        fs::write(&path, b"abc")?;
        assert!(verified(&path, 3, DIGEST, &AtomicBool::new(true)).is_err());
        let cancel = AtomicBool::new(false);
        assert!(!verified(&path, 3, "untrusted", &cancel)?);
        assert!(verified(&path, 3, DIGEST, &cancel)?);
        let freshly_installed = root.path().join("new.safetensors");
        fs::write(&freshly_installed, b"abc")?;
        installed(&freshly_installed, &File::open(&freshly_installed)?, DIGEST);
        assert!(
            VERIFIED
                .lock()
                .unwrap()
                .iter()
                .any(|id| id.path == freshly_installed && id.digest == DIGEST)
        );
        fs::write(&path, b"partial")?;
        assert!(!verified(&path, 3, DIGEST, &cancel)?);
        Ok(())
    }

    #[test]
    #[ignore = "needs BOP_SD_CLI, BNO_ANIMA and its verified companion files"]
    fn render_anima_with_automatic_files() -> Result<()> {
        let root = tempfile::tempdir()?;
        let engine = PathBuf::from(std::env::var("BOP_SD_CLI")?);
        let g = Generation {
            model: PathBuf::from(std::env::var("BNO_ANIMA")?),
            width: 256,
            height: 256,
            steps: 3,
            cfg: 4.,
            threads: 4,
            prompt: "blue ceramic teapot on a wooden table, watercolor illustration".into(),
            ..Default::default()
        };
        let cancel = AtomicBool::new(false);
        let layout = Layout::inspect(&g.model).unwrap();
        assert_eq!(layout.missing(&g.model, root.path()), [false, false]);
        let output = root.path().join("test.png");
        crate::runtime::render(
            &g,
            &engine,
            &root.path().join("engines"),
            &output,
            &cancel,
            &mut |_, _| {},
        )?;
        let img = image::open(output)?.into_rgb8();
        assert!(img.dimensions() == (256, 256) && img.pixels().any(|p| p != img.get_pixel(0, 0)));
        assert!(!g.split_model && g.llm.is_none() && g.vae.is_none());
        Ok(())
    }
}
