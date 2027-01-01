//! Optional final-render stages. Only approved, local model and image paths
//! reach the command builder. Live Canvas supplies a separate, plain recipe.
use super::{Generation, StepPreviews, detail, image_size, persistent, progress, weight};
use crate::runtime::run;
use anyhow::{Context, Result, ensure};
use image::{GrayImage, imageops::FilterType};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::atomic::{AtomicBool, Ordering},
};
use tempfile::TempPath;

mod canny;
mod detail_graph;
mod detail_render;

pub const CONTROL_TYPES: &[&str] = &[
    "openpose", "depth", "scribble", "canny", "normal", "segment", "tile", "repaint",
];
pub const UPSCALERS: &[&str] = &["Lanczos 2×", "Lanczos 4×", "ESRGAN 2×", "ESRGAN 4×"];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PromptRegion {
    pub rect: [f32; 4],
    pub prompt: String,
    pub strength: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Effects {
    pub regional: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub regions: Vec<PromptRegion>,
    pub hires: bool,
    pub percent: u32,
    pub second_steps: u32,
    pub denoise: f32,
    pub control: bool,
    pub control_family: String,
    pub control_model: Option<PathBuf>,
    pub control_image: Option<PathBuf>,
    pub control_type: String,
    pub control_strength: f32,
    pub detail: bool,
    #[serde(flatten, with = "detail::saved")]
    pub passes: Vec<super::DetailPass>,
    pub skip_img2img: bool,
    pub same_seed: bool,
    pub save_before: bool,
    pub save_masks: bool,
    pub detail_dir: Option<PathBuf>,
    pub upscale: bool,
    pub upscaler: String,
    pub upscaler_model: Option<PathBuf>,
}
impl Default for Effects {
    fn default() -> Self {
        Self {
            regional: false,
            regions: vec![],
            hires: false,
            percent: 150,
            second_steps: 8,
            denoise: 0.35,
            control: false,
            control_family: String::new(),
            control_model: None,
            control_image: None,
            control_type: "canny".into(),
            control_strength: 0.8,
            detail: false,
            passes: detail::defaults(),
            skip_img2img: false,
            same_seed: false,
            save_before: false,
            save_masks: false,
            detail_dir: None,
            upscale: false,
            upscaler: UPSCALERS[0].to_owned(),
            upscaler_model: None,
        }
    }
}

fn supported(family: &str) -> bool {
    matches!(
        family,
        "SD 1.5" | "SDXL" | "SDXL 1.0" | "Pony" | "Illustrious" | "NoobAI"
    )
}

pub(super) fn safe_model(path: &Path) -> Result<PathBuf> {
    ensure!(
        path.extension()
            .is_some_and(|s| s.eq_ignore_ascii_case("safetensors")),
        "Select a SafeTensors model"
    );
    weight(path)
}

impl Effects {
    pub fn enhanced(&self) -> bool {
        self.hires || self.control || self.detail || self.upscale || self.regional
    }
    pub fn check_family(&self, family: &str) -> Result<()> {
        ensure!(
            !self.control || (supported(family) && family == self.control_family),
            "Select a matching SD 1.5 or SDXL ControlNet for this checkpoint."
        );
        ensure!(
            !(self.hires || self.detail || self.regional)
                || supported(family)
                || family == "SD 2.1",
            "High resolution, regions and auto detail need a standard SD or SDXL checkpoint."
        );
        Ok(())
    }
    pub fn render_size(&self, g: &Generation) -> (u32, u32) {
        let scale = |v: u32| {
            if self.hires {
                // Keep hires targets aligned before the engine rounds them.
                v.saturating_mul(self.percent).div_ceil(6400) * 64
            } else {
                v
            }
        };
        (scale(g.width), scale(g.height))
    }
    pub fn output_size(&self, g: &Generation) -> (u32, u32) {
        let (w, h) = self.render_size(g);
        let factor = if !self.upscale {
            1
        } else if self.upscaler.ends_with("4×") {
            4
        } else {
            2
        };
        (w.saturating_mul(factor), h.saturating_mul(factor))
    }
    pub(super) fn validate(&self, g: &Generation) -> Result<()> {
        if self.regional {
            ensure!(
                (1..=4).contains(&self.regions.len()),
                "Draw between one and four prompt regions."
            );
            ensure!(
                g.mask.is_none(),
                "Clear the source mask before adding prompt regions."
            );
            for r in &self.regions {
                let [x, y, x1, y1] = r.rect;
                ensure!(
                    r.rect.iter().all(|n| (0.0..=1.0).contains(n))
                        && x1 - x >= 0.02
                        && y1 - y >= 0.02,
                    "Choose a larger region within the canvas."
                );
                ensure!(
                    !r.prompt.trim().is_empty() && (0.05..=1.).contains(&r.strength),
                    "Give each region a prompt and a strength."
                );
            }
        }
        if self.hires {
            ensure!(
                (110..=300).contains(&self.percent)
                    && (1..=100).contains(&self.second_steps)
                    && (0.05..=1.).contains(&self.denoise),
                "Check the high resolution scale, steps and strength."
            );
        }
        if self.control {
            ensure!(
                supported(&self.control_family)
                    && self.control_image.is_some()
                    && self.control_model.is_some(),
                "Choose a ControlNet and its prepared guide image."
            );
            ensure!(
                CONTROL_TYPES.contains(&self.control_type.as_str())
                    && (0.01..=2.).contains(&self.control_strength),
                "Check your ControlNet settings."
            );
        }
        if self.detail {
            self.validate_detail()?;
            if let Some(mask) = &g.mask {
                let dim = image_size(mask)?;
                ensure!(
                    dim == (g.width, g.height)
                        || dim
                            == image_size(
                                g.init.as_deref().context("A mask needs a source image")?
                            )?,
                    "Mask dimensions must match the source image or the output canvas"
                );
            }
        }
        if self.upscale {
            ensure!(
                UPSCALERS.contains(&self.upscaler.as_str()),
                "Choose a supported upscaler."
            );
            ensure!(
                !self.upscaler.starts_with("ESRGAN") || self.upscaler_model.is_some(),
                "Select a matching ESRGAN upscaler model."
            );
        }
        let (w, h) = self.output_size(g);
        ensure!(
            w <= 4096 && h <= 4096,
            "Reduce the canvas or scale. The final image exceeds 4096 pixels on one side."
        );
        Ok(())
    }

    pub(super) fn add_args(&self, cmd: &mut Command, g: &Generation) -> Result<()> {
        if self.hires {
            let (w, h) = self.render_size(g);
            cmd.args(["--hires", "--hires-upscaler", "Latent"])
                .arg("--hires-width")
                .arg(w.to_string())
                .arg("--hires-height")
                .arg(h.to_string())
                .arg("--hires-steps")
                .arg(self.second_steps.to_string())
                .arg("--hires-denoising-strength")
                .arg(self.denoise.to_string());
        }
        if self.control {
            let guide = self
                .control_image
                .as_ref()
                .context("Missing control image")?;
            image_size(guide)?;
            let model = safe_model(self.control_model.as_ref().context("Missing ControlNet")?)?;
            cmd.arg("--control-net")
                .arg(model)
                .arg("--control-image")
                .arg(std::path::absolute(guide)?)
                .arg("--control-type")
                .arg(&self.control_type)
                .arg("--control-strength")
                .arg(self.control_strength.to_string());
        }
        Ok(())
    }
}

fn active(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::Relaxed), "Cancelled");
    Ok(())
}

fn single(
    g: &Generation,
    renderer: &Path,
    engines: &Path,
    output: &Path,
    cancel: &AtomicBool,
    report: &mut impl FnMut(u64, u64),
    previews: Option<&StepPreviews>,
) -> Result<()> {
    active(cancel)?;
    let mut prepared = g.prepare(renderer, output)?;
    report(0, g.steps.into());
    if !persistent::try_render_preview(g, renderer, engines, &prepared, cancel, report, previews)? {
        if let Some(previews) = previews {
            let path = prepared.work.path().join("draft.png");
            prepared.command.args([
                "--preview",
                "proj",
                "--preview-path",
                "draft.png",
                "--preview-interval",
                "1",
            ]);
            crate::runtime::run_with_tick(
                &mut prepared.command,
                cancel,
                progress,
                report,
                previews.watch(&path),
            )?;
        } else {
            run(&mut prepared.command, cancel, progress, report)?;
        }
    }
    active(cancel)?;
    // An empty progress range marks the switch from sampling to saving.
    report(0, 0);
    prepared.finish()
}

fn feather(w: u32, h: u32, boxes: &[[f32; 4]]) -> Result<GrayImage> {
    let data = crate::region_mask::region_mask(w, h, boxes).map_err(anyhow::Error::msg)?;
    let hard = GrayImage::from_raw(w, h, data).context("Invalid region mask")?;
    // Preserve pixels outside each detection exactly. Only blend inward.
    let mut soft = image::imageops::blur(&hard, (w.min(h) as f32 / 220.).clamp(1., 5.));
    for (value, raw) in soft.iter_mut().zip(hard.iter()) {
        if *raw == 0 {
            *value = 0;
        }
    }
    Ok(soft)
}

fn upscale(
    g: &Generation,
    renderer: &Path,
    input: &Path,
    output: &Path,
    cancel: &AtomicBool,
    report: &mut impl FnMut(u64, u64),
) -> Result<()> {
    active(cancel)?;
    let (w, h) = g.effects.output_size(g);
    if g.effects.upscaler.starts_with("ESRGAN") {
        let model = g
            .effects
            .upscaler_model
            .as_deref()
            .context("Missing ESRGAN upscaler")?;
        persistent::release();
        let mut cmd = Command::new(std::path::absolute(renderer)?);
        cmd.current_dir(output.parent().context("Missing upscaler folder")?)
            .args([
                "-M",
                "upscale",
                "--disable-image-metadata",
                "--upscale-model",
            ])
            .arg(safe_model(model)?)
            .arg("-i")
            .arg(std::path::absolute(input)?)
            .args([
                "-o",
                "upscaled.png",
                "--upscale-tile-size",
                if g.low_memory { "64" } else { "128" },
            ]);
        if g.threads > 0 {
            cmd.arg("--threads").arg(g.threads.to_string());
        }
        if g.backend != "auto" {
            cmd.arg("--backend").arg(&g.backend);
        }
        if g.vram_gb > 0 {
            cmd.arg("--max-vram").arg(g.vram_gb.to_string());
        }
        run(&mut cmd, cancel, progress, report)?;
        ensure!(
            output.symlink_metadata().is_ok_and(|m| m.is_file()) && image_size(output)? == (w, h),
            "Upscaler returned unexpected dimensions. Select its native scale."
        );
        image::open(output).context("Incomplete enlarged PNG")?;
    } else {
        let resized = image::open(input)?.resize_exact(w, h, FilterType::Lanczos3);
        active(cancel)?;
        resized.save(output)?;
    }
    Ok(())
}

/// All postprocessing stays in a private folder until the last operation
/// succeeds. Detectors run after the high resolution pass. A miss keeps the
/// initial render unchanged. A second pass never inherits earlier controls.
pub fn render(
    g: &Generation,
    renderer: &Path,
    engines: &Path,
    output: &Path,
    cancel: &AtomicBool,
    report: &mut impl FnMut(u64, u64),
) -> Result<()> {
    render_with_previews(g, renderer, engines, output, cancel, report, None)
}

pub(crate) fn render_with_previews(
    g: &Generation,
    renderer: &Path,
    engines: &Path,
    output: &Path,
    cancel: &AtomicBool,
    report: &mut impl FnMut(u64, u64),
    previews: Option<&StepPreviews>,
) -> Result<()> {
    let e = &g.effects;
    active(cancel)?;
    if !e.detail && !e.upscale && !e.regional {
        return single(g, renderer, engines, output, cancel, report, previews);
    }
    g.validate()?;
    if e.upscale && e.upscaler.starts_with("ESRGAN") {
        safe_model(e.upscaler_model.as_deref().context("Missing ESRGAN")?)?;
    }
    let output = std::path::absolute(output)?;
    ensure!(!output.try_exists()?, "Choose a new output filename.");
    let folder = output.parent().context("Missing output folder")?;
    fs::create_dir_all(folder)?;
    let work = tempfile::Builder::new()
        .prefix(".finish-")
        .tempdir_in(folder)?;
    let initial = work.path().join("original.png");
    let mut source = initial.clone();
    if e.detail
        && e.skip_img2img
        && let Some(init) = &g.init
    {
        image_size(init)?;
        let (w, h) = e.render_size(g);
        image::open(init)?
            .resize_exact(w, h, FilterType::Lanczos3)
            .save(&initial)?;
    } else {
        single(g, renderer, engines, &initial, cancel, report, previews)?;
    }
    active(cancel)?;
    if e.regional {
        let (width, height) = e.render_size(g);
        persistent::release();
        for (i, r) in e.regions.iter().enumerate() {
            active(cancel)?;
            let mask = work.path().join(format!("area-{i}.png"));
            feather(width, height, &[r.rect])?.save(&mask)?;
            let edit = Generation {
                effects: Effects::default(),
                init: Some(source),
                mask: Some(mask),
                prompt: r.prompt.clone(),
                width,
                height,
                strength: r.strength,
                ..g.clone()
            };
            source = work.path().join(format!("layer-{i}.png"));
            single(&edit, renderer, engines, &source, cancel, report, previews)?;
        }
    }
    let mut extras = Vec::new();
    if e.detail {
        persistent::release();
        let mut runner = detail_render::Runner {
            g,
            renderer,
            cancel,
            report,
            previews,
            folder: work.path(),
        };
        source = runner.refine(&source, &mut extras)?;
    }
    if e.upscale {
        let final_path = work.path().join("upscaled.png");
        upscale(g, renderer, &source, &final_path, cancel, report)?;
        source = final_path;
    }
    active(cancel)?;
    detail_render::save_extras(&output, e, extras, cancel)?;
    if source != initial {
        TempPath::try_from_path(initial)?
            .persist_noclobber(output.with_extension("original.png"))
            .context("Could not preserve the unrefined image.")?;
    }
    TempPath::try_from_path(source)?
        .persist_noclobber(output)
        .context("Could not save the final image.")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::RgbImage;

    fn local(root: &Path) -> Result<Generation> {
        let model = root.join("base.safetensors");
        fs::write(&model, b"base")?;
        Ok(Generation {
            model,
            prompt: "white mountain".into(),
            width: 128,
            height: 128,
            steps: 2,
            cfg: 1.,
            ..Default::default()
        })
    }

    #[test]
    fn bounded_regional_prompts_are_isolated() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut g = local(dir.path())?;
        g.effects.regional = true;
        assert!(g.validate().is_err());
        let r = PromptRegion {
            rect: [0., 0., 0.5, 1.],
            prompt: "sparkles".into(),
            strength: 0.6,
        };
        g.effects.regions.push(r.clone());
        g.validate()?;
        g.effects.regions[0].prompt = "<lora:local:1>".into();
        assert!(g.validate().is_err());
        g.effects.regions = vec![r.clone(); 5];
        assert!(g.validate().is_err());
        g.effects.regions = vec![r];
        g.effects.regions[0].rect[0] = 0.6;
        assert!(g.validate().is_err());
        Ok(())
    }

    #[test]
    #[ignore = "Requires BOP_SD_CLI and BOP_SD15"]
    fn live_regional_edit_preserves_other_pixels() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut g = local(dir.path())?;
        g.model = std::env::var("BOP_SD15")?.into();
        g.threads = 2;
        g.backend = "cpu".into();
        g.effects.regional = true;
        g.effects.regions = vec![
            PromptRegion {
                rect: [0., 0., 0.25, 1.],
                prompt: "an orange tree".into(),
                strength: 0.8,
            },
            PromptRegion {
                rect: [0.75, 0., 1., 1.],
                prompt: "a blue river".into(),
                strength: 0.8,
            },
        ];
        let output = dir.path().join("out.png");
        render(
            &g,
            Path::new(&std::env::var("BOP_SD_CLI")?),
            dir.path(),
            &output,
            &AtomicBool::new(false),
            &mut |_, _| {},
        )?;
        let before = image::open(output.with_extension("original.png"))?.into_rgb8();
        let after = image::open(output)?.into_rgb8();
        for x in 32..96 {
            for y in 0..128 {
                assert_eq!(before[(x, y)], after[(x, y)]);
            }
        }
        assert!((0..32).any(|x| before[(x, 50)] != after[(x, 50)]));
        assert!((96..128).any(|x| before[(x, 50)] != after[(x, 50)]));
        Ok(())
    }

    #[test]
    fn control_maps_and_second_pass_use_real_cli_options() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut g = local(dir.path())?;
        let guide = dir.path().join("edges.png");
        let control = dir.path().join("edges.safetensors");
        RgbImage::new(128, 128).save(&guide)?;
        fs::write(&control, b"control")?;
        g.effects = Effects {
            control: true,
            control_family: "SD 1.5".into(),
            control_image: Some(guide),
            control_model: Some(control),
            hires: true,
            ..Default::default()
        };
        assert!(g.effects.check_family("SDXL").is_err());
        g.effects.check_family("SD 1.5")?;
        let out = dir.path().join("out.png");
        let p = g.prepare(&g.model, &out)?;
        let args: Vec<_> = p.command.get_args().map(|a| a.to_string_lossy()).collect();
        for (arg, value) in [
            ("--hires-width", "192"),
            ("--hires-height", "192"),
            ("--hires-steps", "8"),
            ("--hires-denoising-strength", "0.35"),
            ("--control-type", "canny"),
            ("--control-strength", "0.8"),
        ] {
            assert!(args.windows(2).any(|a| a == [arg, value]));
        }
        assert!(
            args.iter().any(|a| a == "--control-net")
                && args.iter().any(|a| a == "--control-image")
        );
        assert_eq!(p.dimensions, (192, 192));
        g.effects.percent = 137;
        assert_eq!(g.effects.render_size(&g), (192, 192));
        RgbImage::new(128, 128).save(p.work.path().join("result.png"))?;
        assert!(p.finish().is_err());
        assert!(!out.exists());
        g.effects.control_image = None;
        assert!(g.validate().is_err());
        g.effects.control = false;
        g.effects.denoise = f32::NAN;
        assert!(g.validate().is_err());
        g.effects.hires = false;
        g.effects.detail = true;
        g.effects.passes[0].detector = Some(g.model.clone());
        g.effects.passes[0].prompt = "<lora:secret>".into();
        assert!(g.validate().is_err());
        g.effects.passes[0].prompt.clear();
        g.effects.passes[0].negative = "<lora:secret>".into();
        assert!(g.validate().is_err());
        Ok(())
    }
    #[test]
    fn no_unsafe_ranges_or_conflicting_masks() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut g = local(dir.path())?;
        g.effects.upscale = true;
        g.effects.upscaler = "ESRGAN 4×".into();
        assert!(g.validate().is_err());
        g.effects.upscaler_model = Some(g.model.clone());
        g.validate()?;
        g.width = 2048;
        assert!(g.validate().is_err());
        g.width = 512;
        g.effects.detail = true;
        g.init = Some("source.png".into());
        g.mask = Some("mask.png".into());
        g.effects.passes[0].detector = Some(g.model.clone());
        assert!(g.validate().is_err());
        g.mask = None;
        g.validate()?;
        assert!(g.effects.check_family("SDXS").is_err());
        g.effects.passes[0].confidence = 0.;
        assert!(g.validate().is_err());
        Ok(())
    }

    #[test]
    fn feather_and_local_upscale_protect_pixels() -> Result<()> {
        let mask = feather(128, 128, &[[0.25, 0.25, 0.75, 0.75]])?;
        assert_eq!(mask[(31, 64)][0], 0);
        assert!(mask[(32, 64)][0] > 0 && mask[(32, 64)][0] < 255);
        assert_eq!(mask[(64, 64)][0], 255);
        let dir = tempfile::tempdir()?;
        let mut g = local(dir.path())?;
        g.effects.upscale = true;
        let original = dir.path().join("original.png");
        mask.save(&original)?;
        let output = dir.path().join("upscaled.png");
        let cancel = AtomicBool::new(true);
        assert!(upscale(&g, &g.model, &original, &output, &cancel, &mut |_, _| {}).is_err());
        assert!(!output.exists());
        cancel.store(false, Ordering::Relaxed);
        upscale(&g, &g.model, &original, &output, &cancel, &mut |_, _| {})?;
        assert_eq!(image_size(&output)?, (256, 256));
        assert_eq!(image::open(original)?.into_luma8(), mask);
        Ok(())
    }

    #[test]
    fn legacy_jobs_and_cancellation_stay_safe() -> Result<()> {
        let g: Generation = serde_json::from_str(r#"{"prompt":"old recipe"}"#)?;
        assert_eq!(g.effects, Effects::default());
        let dir = tempfile::tempdir()?;
        let renderer = dir.path().join("unavailable");
        let result = dir.path().join("out.png");
        assert!(
            render(
                &g,
                &renderer,
                dir.path(),
                &result,
                &AtomicBool::new(true),
                &mut |_, _| {}
            )
            .unwrap_err()
            .to_string()
            .contains("Cancelled")
        );
        assert!(!result.exists());
        Ok(())
    }

    #[test]
    #[ignore = "Needs BOP_SD_CLI, BOP_SD15, BOP_PORTRAIT and BOP_DETECTOR"]
    fn face_after_render_and_preserve_original() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cli = PathBuf::from(std::env::var("BOP_SD_CLI")?);
        let mut g = Generation {
            model: std::env::var("BOP_SD15")?.into(),
            init: Some(std::env::var("BOP_PORTRAIT")?.into()),
            width: 256,
            height: 256,
            threads: 2,
            steps: 4,
            cfg: 1.,
            strength: 0.25,
            prompt: "portrait of an adult".into(),
            ..Default::default()
        };
        g.effects.detail = true;
        g.effects.passes[0].detector = Some(std::env::var("BOP_DETECTOR")?.into());
        g.effects.passes[0].confidence = 0.08;
        g.effects.passes[0].negative = "blurry".into();
        let output = dir.path().join("output.png");
        let previews = StepPreviews::default();
        render_with_previews(
            &g,
            &cli,
            dir.path(),
            &output,
            &AtomicBool::new(false),
            &mut |_, _| {},
            Some(&previews),
        )?;
        assert!(previews.take().is_some());
        let before = image::open(output.with_extension("original.png"))?.into_rgb8();
        let after = image::open(output)?.into_rgb8();
        assert_eq!(before.dimensions(), (256, 256));
        assert_eq!(before[(0, 0)], after[(0, 0)]);
        assert!(before != after);
        Ok(())
    }
}
