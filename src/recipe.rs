//! A portable subset of a render. Never interpret imported strings as file paths.
pub mod png;
use crate::{
    catalog::{Kind, Model},
    generation::{self, Generation, Lora},
};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Weight {
    file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    format: u8,
    renderer: String,
    prompt: String,
    negative: String,
    seed: u32,
    width: u32,
    height: u32,
    steps: u32,
    cfg: f32,
    sampler: String,
    scheduler: String,
    cache: String,
    base: Weight,
    adapters: Vec<(Weight, f32)>,
    needs_source: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    needs_character: bool,
    needs_components: bool,
}
impl Weight {
    fn describe(p: &Path, models: &[Model]) -> Result<Self> {
        let file = p
            .file_name()
            .and_then(|f| f.to_str())
            .context("Missing model filename")?
            .to_owned();
        let sha256 = models
            .iter()
            .find(|m| m.path.as_deref() == Some(p) && !m.sha256.is_empty())
            .map(|m| m.sha256.clone());
        Ok(Self { file, sha256 })
    }
    fn resolve(&self, models: &[Model], lora: bool) -> Result<PathBuf> {
        ensure!(
            !self.file.contains(['/', '\\', ':']) && !self.file.is_empty(),
            "Expected a filename without a path"
        );
        let mut found = models
            .iter()
            .filter(|m| m.kind == if lora { Kind::Lora } else { Kind::Checkpoint })
            .filter_map(|m| {
                let p = m.path.as_ref()?;
                let yes = if let Some(h) = &self.sha256 {
                    h.len() == 64 && m.sha256.eq_ignore_ascii_case(h)
                } else {
                    p.file_name()?.to_str()? == self.file
                };
                yes.then_some(p)
            });
        let path = found
            .next()
            .with_context(|| format!("Add the matching {} to Library first.", self.file))?;
        ensure!(
            found.next().is_none(),
            "More than one local file named {}. Choose the exact version first.",
            self.file
        );
        Ok(path.clone())
    }
}
impl Recipe {
    pub fn from_run(g: &Generation, models: &[Model]) -> Result<Self> {
        g.validate()?;
        Ok(Self {
            format: 1,
            renderer: generation::RELEASE.into(),
            prompt: g.prompt.clone(),
            negative: g.negative.clone(),
            seed: g.seed,
            width: g.width,
            height: g.height,
            steps: g.steps,
            cfg: g.cfg,
            sampler: g.sampler.clone(),
            scheduler: g.scheduler.clone(),
            cache: g.cache.clone(),
            base: Weight::describe(&g.model, models)?,
            adapters: g
                .loras
                .iter()
                .map(|l| Ok((Weight::describe(&l.path, models)?, l.weight)))
                .collect::<Result<_>>()?,
            needs_source: g.init.is_some(),
            needs_character: g.character.is_some(),
            needs_components: g.effects.enhanced()
                || g.split_model
                || g.vae.is_some()
                || g.clip_l.is_some()
                || g.clip_g.is_some()
                || g.llm.is_some()
                || g.t5xxl.is_some(),
        })
    }
    pub fn read(path: &Path) -> Result<Self> {
        let mut buf = Vec::new();
        std::fs::File::open(path)?
            .take(1_048_577)
            .read_to_end(&mut buf)?;
        ensure!(buf.len() <= 1_048_576, "Recipe exceeds 1 MiB.");
        Ok(serde_json::from_slice(&buf)?)
    }
    pub fn resolve(&self, models: &[Model]) -> Result<(Generation, String)> {
        ensure!(self.format == 1, "Unsupported recipe version");
        ensure!(self.adapters.len() <= 32, "Too many adapters");
        let g = Generation {
            model: self.base.resolve(models, false)?,
            prompt: self.prompt.clone(),
            negative: self.negative.clone(),
            seed: self.seed,
            width: self.width,
            height: self.height,
            steps: self.steps,
            cfg: self.cfg,
            sampler: self.sampler.clone(),
            scheduler: self.scheduler.clone(),
            cache: self.cache.clone(),
            loras: self
                .adapters
                .iter()
                .map(|(w, weight)| {
                    Ok(Lora {
                        path: w.resolve(models, true)?,
                        weight: *weight,
                    })
                })
                .collect::<Result<_>>()?,
            ..Default::default()
        };
        g.validate()?;
        let mut note = "Recipe loaded. Check the model and settings before generating.".to_owned();
        if self.needs_source {
            note.push_str(" Reattach your source and mask.");
        }
        if self.needs_character {
            note.push_str(
                " The original reference requires a supported BNO model and was skipped.",
            );
        }
        if self.needs_components {
            note.push_str(" Review separate encoders, VAE and refinement settings.");
        }
        if self.renderer != generation::RELEASE {
            note.push_str(" Renderer version differs.");
        }
        Ok((g, note))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn a_shared_recipe_never_exposes_the_character_or_its_paths() -> Result<()> {
        let mut model = Model::default();
        model.kind = Kind::Checkpoint;
        model.path = Some("private/models/base.safetensors".into());
        let g = Generation {
            model: model.path.clone().unwrap(),
            prompt: "on a train".into(),
            character: Some(generation::Character {
                profile: "private/Neri.bno-character".into(),
                adapter: "private/ip-adapter.safetensors".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let models = [model];
        let recipe = Recipe::from_run(&g, &models)?;
        let text = serde_json::to_string(&recipe)?;
        for secret in ["private", "Neri", "ip-adapter"] {
            assert!(!text.contains(secret));
        }
        let restored: Recipe = serde_json::from_str(&text)?;
        let (decoded, note) = restored.resolve(&models)?;
        assert!(decoded.character.is_none());
        assert!(note.contains("requires a supported BNO model"));
        Ok(())
    }

    #[test]
    fn no_paths_no_implicit_downloads() -> Result<()> {
        let mut m = Model::default();
        m.path = Some("private/data/base.safetensors".into());
        m.kind = Kind::Checkpoint;
        let g = Generation {
            model: m.path.clone().unwrap(),
            prompt: "leaves".into(),
            init: Some("private/photo.png".into()),
            ..Default::default()
        };
        let r = Recipe::from_run(&g, std::slice::from_ref(&m))?;
        let bytes = serde_json::to_string(&r)?;
        assert!(!bytes.contains("private"));
        let mut r: Recipe = serde_json::from_str(&bytes)?;
        assert!(r.resolve(&[]).is_err());
        let (decoded, note) = r.resolve(std::slice::from_ref(&m))?;
        assert_eq!(decoded.model, g.model);
        assert!(decoded.init.is_none());
        assert!(note.contains("Reattach"));
        r.base.file = "../base.safetensors".into();
        assert!(r.resolve(&[m]).is_err());
        Ok(())
    }
}
