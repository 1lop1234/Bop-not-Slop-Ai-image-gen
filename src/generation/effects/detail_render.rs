//! Masked inpainting in source order. Every crop uses the latest pixels.
//! Recompose once in the original coordinate space, including manual masks.
use super::{Effects, Generation, StepPreviews, active, detail_graph, progress, run};
use crate::generation::{DetailPass, detail_masks, detection};
use anyhow::{Context, Result, ensure};
use image::{
    GrayImage, RgbaImage,
    imageops::{self, FilterType::Lanczos3},
};
use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

pub(super) struct Runner<'a, F> {
    pub g: &'a Generation,
    pub renderer: &'a Path,
    pub cancel: &'a AtomicBool,
    pub report: &'a mut F,
    pub previews: Option<&'a StepPreviews>,
    pub folder: &'a Path,
}

fn prompt(input: &str, original: &str, index: usize) -> Result<String> {
    let mut parts = input.split("[SEP]");
    let mut part = parts.next().unwrap_or_default();
    for p in parts.take(index) {
        part = p;
    }
    let part = part.trim();
    if part.is_empty() {
        return Ok(original.into());
    }
    let count = part.matches("[PROMPT]").count();
    ensure!(
        part.len() + count * original.len().saturating_sub(8) <= 65_536,
        "Expanded ADetailer prompt is too long."
    );
    Ok(part.replace("[PROMPT]", original))
}

fn recipe(g: &Generation, p: &DetailPass, index: usize) -> Result<Generation> {
    let mut edit = Generation {
        effects: Effects::default(),
        prompt: prompt(&p.prompt, &g.prompt, index)?,
        negative: prompt(&p.negative, &g.negative, index)?,
        seed: if g.effects.same_seed {
            g.seed
        } else {
            g.seed.wrapping_add(index as u32)
        },
        character: None,
        ..g.clone()
    };
    if p.use_steps {
        edit.steps = p.steps;
    }
    if p.use_cfg {
        edit.cfg = p.cfg;
    }
    if p.use_sampler {
        if !p.sampler.is_empty() {
            edit.sampler.clone_from(&p.sampler);
        }
        if !p.scheduler.is_empty() {
            edit.scheduler.clone_from(&p.scheduler);
        }
    }
    if p.use_checkpoint {
        edit.model = p.checkpoint.clone().context("Missing pass checkpoint")?;
        edit.split_model = false;
        edit.vae = None;
        edit.clip_l = None;
        edit.clip_g = None;
        edit.t5xxl = None;
        edit.llm = None;
    }
    if p.use_vae {
        edit.vae.clone_from(&p.vae);
    }
    if p.use_modules {
        edit.clip_l.clone_from(&p.clip_l);
        edit.clip_g.clone_from(&p.clip_g);
        edit.t5xxl.clone_from(&p.t5xxl);
    }
    Ok(edit)
}

type Rect = (u32, u32, u32, u32);

fn blend(canvas: &mut RgbaImage, rect: Rect, pixels: &RgbaImage, alpha: &GrayImage) {
    let (x, y, w, h) = rect;
    let resized = imageops::resize(pixels, w, h, Lanczos3);
    for (dx, dy, pixel) in resized.enumerate_pixels() {
        let a = u32::from(alpha[(dx + x, dy + y)][0]);
        if a == 0 {
            continue;
        }
        let original = &mut canvas[(dx + x, dy + y)];
        for c in 0..3 {
            original[c] =
                ((a * u32::from(pixel[c]) + (255 - a) * u32::from(original[c]) + 127) / 255) as u8;
        }
    }
}

impl<F: FnMut(u64, u64)> Runner<'_, F> {
    pub fn refine(&mut self, input: &Path, extras: &mut Vec<(String, PathBuf)>) -> Result<PathBuf> {
        let e = &self.g.effects;
        let mut path = input.to_path_buf();
        if e.save_before {
            extras.push(("before".into(), path.clone()));
        }
        let mut canvas = image::open(input)?.into_rgba8();
        let (w, h) = canvas.dimensions();
        let manual = self
            .g
            .mask
            .as_ref()
            .map(|m| {
                image::open(m).map(|img| {
                    img.resize_exact(w, h, imageops::FilterType::Triangle)
                        .into_luma8()
                })
            })
            .transpose()?;
        for (i, p) in e.passes.iter().enumerate().filter(|(_, p)| p.enabled) {
            active(self.cancel)?;
            let label = format!("ADetailer {}", i + 1);
            let mut area = GrayImage::new(w, h);
            let changed = self
                .pass(&path, p, &mut canvas, manual.as_ref(), &mut area)
                .with_context(|| label.clone())?;
            if e.save_masks && area.iter().any(|&v| v != 0) {
                let dest = self.folder.join(format!("mask-{}.png", i + 1));
                area.save(&dest)?;
                extras.push((format!("mask-{}", i + 1), dest));
            }
            if !changed {
                continue;
            }
            let dest = self.folder.join(format!("detail-{i}.png"));
            canvas.save(&dest)?;
            if p.restore_face {
                // A separate low-strength face pass, only inside the prior edit.
                let restore = DetailPass {
                    detector: p.restore_detector.clone(),
                    restore_face: false,
                    classes: String::new(),
                    hd: false,
                    dilate: 4,
                    offset_x: 0,
                    offset_y: 0,
                    merge: "None".into(),
                    strength: p.strength.min(0.25),
                    power: 0.,
                    only_masked: true,
                    padding: 32,
                    top_k: 0,
                    min_ratio: 0.,
                    max_ratio: 1.,
                    control: "None".into(),
                    ..p.clone()
                };
                if self
                    .pass(
                        &dest,
                        &restore,
                        &mut canvas,
                        Some(&area),
                        &mut GrayImage::new(w, h),
                    )
                    .with_context(|| format!("{label} · Restore faces"))?
                {
                    canvas.save(&dest)?;
                }
            }
            if path != input {
                std::fs::remove_file(&path)?;
            }
            path = dest;
        }
        Ok(path)
    }

    fn pass(
        &mut self,
        source: &Path,
        p: &DetailPass,
        canvas: &mut RgbaImage,
        manual: Option<&GrayImage>,
        area: &mut GrayImage,
    ) -> Result<bool> {
        let hits = detection::detect_at_size(
            self.renderer,
            p.detector.as_deref().context("Missing detector")?,
            source,
            p.confidence,
            &p.classes,
            if p.hd { 1024 } else { 640 },
            self.cancel,
        )?;
        let size = canvas.dimensions();
        let mut changed = false;
        let masks = detail_masks::prepare(size, hits, p, manual)?;
        for (j, mut target) in masks.enumerate() {
            active(self.cancel)?;
            let mut edit = recipe(self.g, p, j)?;
            if edit.prompt.trim() == "[SKIP]" {
                continue;
            }
            if let Some(manual) = manual {
                for (a, &b) in target.mask.iter_mut().zip(manual.iter()) {
                    *a = (*a).min(b);
                }
            }
            if !target.mask.iter().any(|&v| v != 0) {
                continue;
            }
            for (a, &b) in area.iter_mut().zip(target.mask.iter()) {
                *a = (*a).max(b);
            }
            edit.strength = detail_masks::strength(p, target.bbox);
            if edit.strength == 0. {
                continue;
            }
            let dims = detail_masks::dimensions(p, target.bbox, size);
            let rect = if p.only_masked {
                detail_masks::crop(&target.mask, p.padding, dims)
            } else {
                (0, 0, size.0, size.1)
            };
            let (x, y, w, h) = rect;
            let (width, height) = dims;
            edit.width = width;
            edit.height = height;
            let dir = tempfile::Builder::new()
                .prefix("crop-")
                .tempdir_in(self.folder)?;
            let init = dir.path().join("input.png");
            let mask = dir.path().join("mask.png");
            let result = dir.path().join("result.png");
            let crop = imageops::crop_imm(canvas, x, y, w, h).to_image();
            imageops::resize(&crop, width, height, Lanczos3).save(&init)?;
            let opacity = imageops::crop_imm(&target.mask, x, y, w, h).to_image();
            imageops::resize(&opacity, width, height, imageops::FilterType::Triangle)
                .save(&mask)?;
            edit.init = Some(init);
            edit.mask = Some(mask);
            self.inpaint(&edit, p, rect, &result)
                .with_context(|| format!("Region {}", j + 1))?;
            active(self.cancel)?;
            blend(
                canvas,
                rect,
                &image::open(result)?.into_rgba8(),
                &target.mask,
            );
            changed = true;
        }
        Ok(changed)
    }

    fn inpaint(&mut self, g: &Generation, p: &DetailPass, rect: Rect, result: &Path) -> Result<()> {
        active(self.cancel)?;
        let mut prepared = g.prepare(self.renderer, result)?;
        // Blending happens after resizing back, once, on the original pixels.
        prepared.region = None;
        let graph = p.use_noise || p.control != "None";
        if graph {
            detail_graph::configure(
                &mut prepared,
                self.renderer,
                self.g,
                g,
                p,
                rect,
                self.previews.is_some(),
            )?;
        }
        (self.report)(0, g.steps.into());
        if let Some(previews) = self.previews {
            let file = prepared.work.path().join("draft.png");
            prepared.command.args([
                "--preview",
                if graph { "on" } else { "proj" },
                "--preview-path",
                "draft.png",
                "--preview-interval",
                "1",
            ]);
            crate::runtime::run_with_tick(
                &mut prepared.command,
                self.cancel,
                progress,
                self.report,
                previews.watch(&file),
            )?;
        } else {
            run(&mut prepared.command, self.cancel, progress, self.report)?;
        }
        active(self.cancel)?;
        (self.report)(0, 0);
        prepared.finish()
    }
}

pub(super) fn save_extras(
    output: &Path,
    e: &Effects,
    extras: Vec<(String, PathBuf)>,
    cancel: &AtomicBool,
) -> Result<()> {
    for (name, src) in extras {
        active(cancel)?;
        let dir = e
            .detail_dir
            .as_deref()
            .unwrap_or(output.parent().context("Missing output folder")?);
        let mut dst = dir.join(output.file_name().context("Missing output name")?);
        dst.set_extension(format!("adetailer-{name}.png"));
        let mut tmp = tempfile::NamedTempFile::new_in(dir)?;
        std::io::copy(&mut std::fs::File::open(src)?, &mut tmp)?;
        tmp.persist_noclobber(&dst)
            .with_context(|| format!("Could not save {}", dst.display()))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn inherit_reuse_or_skip_per_region() -> Result<()> {
        let mut g = Generation {
            prompt: "adult portrait".into(),
            negative: "blur".into(),
            seed: 42,
            ..Default::default()
        };
        let p = DetailPass {
            prompt: "[SKIP] [SEP] oil [PROMPT] [SEP] ".into(),
            negative: "[SEP] [PROMPT], dots".into(),
            use_steps: true,
            steps: 13,
            use_sampler: true,
            sampler: "euler".into(),
            use_cfg: true,
            cfg: 5.,
            ..Default::default()
        };
        let first = recipe(&g, &p, 0)?;
        assert_eq!(first.prompt, "[SKIP]");
        assert_eq!(first.negative, "blur");
        let second = recipe(&g, &p, 1)?;
        assert_eq!(second.seed, 43);
        assert_eq!(second.steps, 13);
        assert_eq!(second.cfg, 5.);
        assert_eq!(second.sampler, "euler");
        assert_eq!(second.scheduler, g.scheduler);
        assert_eq!(second.prompt, "oil adult portrait");
        assert_eq!(second.negative, "blur, dots");
        g.effects.same_seed = true;
        assert_eq!(recipe(&g, &p, 7)?.seed, 42);
        assert_eq!(recipe(&g, &p, 7)?.prompt, g.prompt);
        assert!(prompt("[PROMPT][PROMPT]", &"x".repeat(36000), 0).is_err());
        Ok(())
    }
    #[test]
    fn restore_outside_and_preserve_original_alpha() {
        let mut canvas = RgbaImage::from_pixel(7, 9, Rgba([0, 0, 0, 201]));
        let crop = RgbaImage::from_pixel(128, 128, Rgba([255, 255, 255, 255]));
        let mut mask = GrayImage::new(7, 9);
        mask[(3, 5)][0] = 128;
        blend(&mut canvas, (1, 2, 5, 6), &crop, &mask);
        assert_eq!(canvas[(3, 5)], Rgba([128, 128, 128, 201]));
        assert_eq!(canvas.pixels().filter(|p| p[0] > 0).count(), 1);
    }

    #[test]
    #[ignore = "Local SD1.5, portrait, face and person detectors, and Canny ControlNet"]
    fn person_and_face_with_guidance() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let cli = PathBuf::from(std::env::var("BOP_SD_CLI")?);
        let mut g = Generation {
            model: std::env::var("BOP_SD15")?.into(),
            init: Some(std::env::var("BOP_PORTRAIT")?.into()),
            width: 256,
            height: 256,
            backend: "cpu".into(),
            threads: 2,
            steps: 4,
            cfg: 2.,
            prompt: "studio portrait of an adult".into(),
            ..Default::default()
        };
        let e = &mut g.effects;
        e.detail = true;
        e.skip_img2img = true;
        e.save_before = true;
        e.save_masks = true;
        e.passes[0] = DetailPass {
            enabled: true,
            detector: Some(std::env::var("BOP_PERSON")?.into()),
            classes: "person".into(),
            confidence: 0.08,
            top_k: 1,
            prompt: "[PROMPT], warm sunlight".into(),
            use_noise: true,
            noise: 1.08,
            control: "Custom".into(),
            control_start: 0.1,
            control_end: 0.7,
            control_model: Some(std::env::var("BOP_CANNY")?.into()),
            strength: 0.7,
            ..Default::default()
        };
        e.passes[1] = DetailPass {
            enabled: true,
            detector: Some(std::env::var("BOP_DETECTOR")?.into()),
            hd: true,
            confidence: 0.06,
            top_k: 1,
            use_size: true,
            width: 192,
            height: 192,
            use_steps: true,
            steps: 3,
            strength: 0.45,
            use_cfg: true,
            cfg: 1.,
            ..Default::default()
        };
        let output = dir.path().join("work.png");
        let previews = StepPreviews::default();
        super::super::render_with_previews(
            &g,
            &cli,
            dir.path(),
            &output,
            &AtomicBool::new(false),
            &mut |_, _| {},
            Some(&previews),
        )?;
        assert!(previews.take().is_some());
        let before = image::open(output.with_extension("adetailer-before.png"))?.into_rgb8();
        let after = image::open(output)?.into_rgb8();
        let a = image::open(dir.path().join("work.adetailer-mask-1.png"))?.into_luma8();
        let b = image::open(dir.path().join("work.adetailer-mask-2.png"))?.into_luma8();
        assert_ne!(before, after);
        assert_eq!(after.dimensions(), (256, 256));
        for (x, y, px) in after.enumerate_pixels() {
            if a[(x, y)][0] == 0 && b[(x, y)][0] == 0 {
                assert_eq!(*px, before[(x, y)]);
            }
        }
        Ok(())
    }
}
