//! Local ADetailer configuration. Only paths chosen via the app are allowed.
//! Keep old single-pass projects readable, including jobs and history snapshots.
use super::{CONTROL_TYPES, Effects, SAMPLERS, SCHEDULERS, image_size, weight};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Debug, Copy, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DetailSlot {
    Detector,
    RestoreDetector,
    Checkpoint,
    Vae,
    ClipL,
    ClipG,
    T5xxl,
    Network,
    Guide,
    Directory,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct DetailPass {
    pub enabled: bool,
    pub detector: Option<PathBuf>,
    pub classes: String,
    pub hd: bool,
    pub prompt: String,
    pub negative: String,
    pub confidence: f32,
    pub by_confidence: bool,
    pub top_k: u32,
    pub min_ratio: f32,
    pub max_ratio: f32,
    pub dilate: i32,
    pub offset_x: i32,
    pub offset_y: i32,
    pub merge: String,
    pub blur: u32,
    pub strength: f32,
    pub only_masked: bool,
    pub padding: u32,
    pub use_size: bool,
    pub width: u32,
    pub height: u32,
    pub use_steps: bool,
    pub steps: u32,
    pub use_cfg: bool,
    pub cfg: f32,
    pub use_checkpoint: bool,
    pub checkpoint: Option<PathBuf>,
    pub use_vae: bool,
    pub vae: Option<PathBuf>,
    pub use_modules: bool,
    pub clip_l: Option<PathBuf>,
    pub clip_g: Option<PathBuf>,
    pub t5xxl: Option<PathBuf>,
    pub use_sampler: bool,
    pub sampler: String,
    pub scheduler: String,
    pub use_noise: bool,
    pub noise: f32,
    pub restore_face: bool,
    pub restore_detector: Option<PathBuf>,
    pub control: String,
    pub control_model: Option<PathBuf>,
    pub control_type: String,
    pub control_image: Option<PathBuf>,
    pub control_strength: f32,
    pub control_start: f32,
    pub control_end: f32,
    pub sort: String,
    pub power: f32,
    pub match_size: String,
}

impl Default for DetailPass {
    fn default() -> Self {
        Self {
            enabled: false,
            detector: None,
            classes: String::new(),
            hd: false,
            prompt: String::new(),
            negative: String::new(),
            confidence: 0.3,
            by_confidence: false,
            top_k: 0,
            min_ratio: 0.,
            max_ratio: 1.,
            dilate: 4,
            offset_x: 0,
            offset_y: 0,
            merge: "None".into(),
            blur: 4,
            strength: 0.4,
            only_masked: true,
            padding: 32,
            use_size: false,
            width: 512,
            height: 512,
            use_steps: false,
            steps: 20,
            use_cfg: false,
            cfg: 4.,
            use_checkpoint: false,
            checkpoint: None,
            use_vae: false,
            vae: None,
            use_modules: false,
            clip_l: None,
            clip_g: None,
            t5xxl: None,
            use_sampler: false,
            sampler: String::new(),
            scheduler: String::new(),
            use_noise: false,
            noise: 1.,
            restore_face: false,
            restore_detector: None,
            control: "None".into(),
            control_model: None,
            control_type: "canny".into(),
            control_image: None,
            control_strength: 1.,
            control_start: 0.,
            control_end: 1.,
            sort: "None".into(),
            power: 0.,
            match_size: "Off".into(),
        }
    }
}

pub(super) fn defaults() -> Vec<DetailPass> {
    let mut passes = vec![DetailPass::default(); 4];
    passes[0].enabled = true;
    passes
}

pub(super) mod saved {
    use super::*;
    #[derive(Deserialize, Default)]
    #[serde(default)]
    struct Stored {
        passes: Option<Vec<DetailPass>>,
        detector: Option<PathBuf>,
        detail_prompt: String,
        detail_negative: String,
        confidence: Option<f32>,
        detail_strength: Option<f32>,
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<DetailPass>, D::Error> {
        let old = Stored::deserialize(d)?;
        if let Some(passes) = old.passes
            && !passes.is_empty()
        {
            return Ok(passes);
        }
        let mut passes = defaults();
        let p = &mut passes[0];
        if old.detector.is_some()
            || !old.detail_prompt.is_empty()
            || !old.detail_negative.is_empty()
        {
            p.detector = old.detector;
            p.prompt = old.detail_prompt;
            p.negative = old.detail_negative;
            p.strength = old.detail_strength.unwrap_or(0.38);
            p.confidence = old.confidence.unwrap_or(0.3);
            p.only_masked = false;
            p.merge = "Merge".into();
            p.dilate = 0;
        }
        Ok(passes)
    }
    pub fn serialize<S: serde::Serializer>(passes: &[DetailPass], s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        // Omit untouched defaults to keep normal jobs and history small.
        let mut map = s.serialize_map(None)?;
        if passes != defaults() {
            map.serialize_entry("passes", passes)?;
        }
        map.end()
    }
}

impl Effects {
    pub fn select_detail_file(&mut self, index: usize, slot: DetailSlot, path: PathBuf) {
        use DetailSlot::*;
        let Some(p) = self.passes.get_mut(index) else {
            return;
        };
        let target = match slot {
            Detector => {
                if path
                    .extension()
                    .is_some_and(|s| s.eq_ignore_ascii_case("onnx"))
                {
                    p.hd = false;
                }
                &mut p.detector
            }
            RestoreDetector => &mut p.restore_detector,
            Checkpoint => &mut p.checkpoint,
            Vae => &mut p.vae,
            ClipL => &mut p.clip_l,
            ClipG => &mut p.clip_g,
            T5xxl => &mut p.t5xxl,
            Network => &mut p.control_model,
            Guide => &mut p.control_image,
            Directory => &mut self.detail_dir,
        };
        *target = Some(path);
    }
    pub(super) fn validate_detail(&self) -> Result<()> {
        ensure!(
            (1..=8).contains(&self.passes.len()),
            "ADetailer supports up to eight passes."
        );
        ensure!(
            self.passes.iter().any(|p| p.enabled),
            "Enable an ADetailer tab or turn ADetailer off."
        );
        if (self.save_before || self.save_masks)
            && let Some(dir) = &self.detail_dir
        {
            ensure!(dir.is_dir(), "Choose an existing ADetailer output folder.");
        }
        for (i, p) in self.passes.iter().enumerate().filter(|(_, p)| p.enabled) {
            p.validate(self)
                .map_err(|err| anyhow::anyhow!("ADetailer {} · {err:#}", i + 1))?;
        }
        Ok(())
    }
}

fn detector_path(path: Option<&Path>) -> Result<()> {
    let file = path.context("Select a detector first.")?;
    ensure!(
        file.is_file()
            && file.extension().is_some_and(
                |s| s.eq_ignore_ascii_case("safetensors") || s.eq_ignore_ascii_case("onnx")
            ),
        "Choose a local YOLO SafeTensors or supported ONNX detector."
    );
    Ok(())
}

impl DetailPass {
    fn validate(&self, parent: &Effects) -> Result<()> {
        detector_path(self.detector.as_deref())?;
        ensure!(
            self.classes.len() <= 4096
                && (0.01..=1.).contains(&self.confidence)
                && (0.0..=1.).contains(&self.strength)
                && (-10.0..=10.).contains(&self.power),
            "Check confidence and denoising."
        );
        ensure!(
            (0.0..=1.).contains(&self.min_ratio)
                && (self.min_ratio..=1.).contains(&self.max_ratio)
                && self.top_k <= 32
                && self.blur <= 64
                && self.padding <= 4096
                && (-4096..=4096).contains(&self.offset_x)
                && (-4096..=4096).contains(&self.offset_y)
                && (-256..=256).contains(&self.dilate)
                && matches!(self.merge.as_str(), "None" | "Merge" | "Merge and Invert")
                && matches!(
                    self.sort.as_str(),
                    "None" | "Left to right" | "Center to edge" | "Largest first"
                )
                && matches!(self.match_size.as_str(), "Off" | "Strict" | "Free"),
            "Check the mask size, filter and order."
        );
        if self.use_size {
            ensure!(
                [self.width, self.height]
                    .iter()
                    .all(|v| (64..=4096).contains(v) && v.is_multiple_of(64)),
                "Use inpaint dimensions in steps of 64 up to 4096."
            );
        }
        ensure!(
            !self.use_steps || (1..=250).contains(&self.steps),
            "Choose 1 to 250 steps."
        );
        ensure!(
            !self.use_cfg || (0.0..=100.).contains(&self.cfg),
            "Check the CFG scale."
        );
        ensure!(
            !self.use_noise || (0.5..=1.5).contains(&self.noise),
            "Set noise between 0.5 and 1.5."
        );
        if self.use_sampler {
            ensure!(
                (self.sampler.is_empty() || SAMPLERS.contains(&self.sampler.as_str()))
                    && (self.scheduler.is_empty() || SCHEDULERS.contains(&self.scheduler.as_str())),
                "Choose a supported sampler and schedule."
            );
        }
        if self.use_checkpoint {
            weight(self.checkpoint.as_deref().context("Select a checkpoint.")?)?;
        }
        if self.use_vae {
            weight(self.vae.as_deref().context("Select a VAE.")?)?;
        }
        if self.use_modules {
            let modules = [&self.clip_l, &self.clip_g, &self.t5xxl];
            ensure!(
                modules.iter().any(|path| path.is_some()),
                "Select at least one text encoder."
            );
            for path in modules.into_iter().flatten() {
                weight(path)?;
            }
        }
        if self.restore_face {
            detector_path(self.restore_detector.as_deref())?;
        }
        match self.control.as_str() {
            "None" => return Ok(()),
            "Inherit" => ensure!(
                parent.control,
                "Enable ControlNet in Create to inherit its settings."
            ),
            "Custom" => {
                super::effects::safe_model(
                    self.control_model
                        .as_deref()
                        .context("Choose a ControlNet model.")?,
                )?;
                if let Some(path) = &self.control_image {
                    image_size(path)?;
                } else {
                    ensure!(
                        matches!(self.control_type.as_str(), "canny" | "tile" | "repaint"),
                        "Choose a prepared {} guide image.",
                        self.control_type
                    );
                }
                ensure!(
                    CONTROL_TYPES.contains(&self.control_type.as_str())
                        && (0.0..=2.).contains(&self.control_strength),
                    "Check ControlNet type and weight."
                );
            }
            _ => anyhow::bail!("Choose how to apply ControlNet."),
        }
        ensure!(
            (0.0..=1.).contains(&self.control_start)
                && (self.control_start..=1.).contains(&self.control_end)
                && self.control_start < self.control_end,
            "Start ControlNet before its end."
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generation::Generation;

    #[test]
    fn migrate_single_pass_and_round_trip_settings() -> Result<()> {
        let mut g: Generation = serde_json::from_str(
            r#"{"effects":{"detail":true,"detector":"face.safetensors","confidence":0.47,"detail_prompt":"eyes","detail_negative":"blur","detail_strength":0.54}}"#,
        )?;
        assert_eq!(g.effects.passes.len(), 4);
        let first = &g.effects.passes[0];
        assert!(first.enabled);
        assert_eq!(
            first.detector.as_deref(),
            Some(Path::new("face.safetensors"))
        );
        assert_eq!(first.confidence, 0.47);
        assert_eq!(first.prompt, "eyes");
        assert_eq!(first.negative, "blur");
        assert_eq!(first.strength, 0.54);
        assert_eq!(first.merge, "Merge");
        assert!(!first.only_masked);
        g.effects.passes[2].enabled = true;
        g.effects
            .select_detail_file(2, DetailSlot::Detector, "hand.safetensors".into());
        let data = serde_json::to_string(&g)?;
        assert!(!data.contains("detail_prompt"));
        assert_eq!(serde_json::from_str::<Generation>(&data)?, g);
        let defaults = Generation::default();
        assert_eq!(
            serde_json::from_str::<Generation>(&serde_json::to_string(&defaults)?)?,
            defaults
        );
        Ok(())
    }

    #[test]
    fn validate_each_tab_before_rendering() -> Result<()> {
        let file = tempfile::Builder::new().suffix(".safetensors").tempfile()?;
        let mut g = Generation {
            prompt: "maple tree".into(),
            ..Default::default()
        };
        g.effects.detail = true;
        let d = Some(file.path().into());
        g.effects.passes[0].detector = d.clone();
        g.validate()?;
        g.effects.passes[2].enabled = true;
        assert!(
            g.validate()
                .unwrap_err()
                .to_string()
                .contains("ADetailer 3")
        );
        g.effects.passes[2].detector = d;
        g.effects.passes[2].prompt = "<lora:test:1>".into();
        assert!(g.validate().is_err());
        g.effects.passes[2].prompt.clear();
        g.effects.passes[2].min_ratio = 0.9;
        g.effects.passes[2].max_ratio = 0.1;
        assert!(g.validate().is_err());
        g.effects.passes[2].enabled = false;
        g.validate()?;
        g.effects.passes.resize(9, DetailPass::default());
        assert!(g.validate().is_err());
        Ok(())
    }
}
