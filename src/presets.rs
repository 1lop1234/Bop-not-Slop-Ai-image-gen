//! Explicit sampling recipes and ephemeral live previews.
//! This layer never changes the checkpoint or silently removes adapters.
use bop_not_slop::generation::Generation;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    Draft,
    Balanced,
    Studio,
}

/// Both entry points use the same transition. Retain deliberate custom
/// settings, but never carry the one-step starter recipe to a standard model.
pub fn choose_checkpoint(
    g: &mut Generation,
    m: &bop_not_slop::catalog::Model,
    models: &[bop_not_slop::catalog::Model],
) {
    let Some(path) = &m.path else {
        return;
    };
    if m.kind != bop_not_slop::catalog::Kind::Checkpoint {
        return;
    }
    // A first SD 1.x draft at the app's 1024 default would process four
    // times as many pixels as its native 512 canvas. Leave edits alone.
    if matches!(m.family.as_str(), "SD 1.4" | "SD 1.5")
        && g.model.as_os_str().is_empty()
        && g.init.is_none()
        && g.mask.is_none()
        && !g.split_model
        && (g.width, g.height, g.steps, g.cfg) == (1024, 1024, 24, 6.)
        && g.sampler == "auto"
        && g.scheduler == "auto"
    {
        g.width = 512;
        g.height = 512;
        g.cfg = 7.;
    }
    let starter = g.steps == 1
        && g.cfg == 1.
        && g.sampler == "auto"
        && g.scheduler == "auto"
        && models
            .iter()
            .any(|x| x.family == "SDXS" && x.path.as_ref() == Some(&g.model));
    if g.model != *path {
        g.character = None;
        g.model.clone_from(path);
    }
    if m.family == "SDXS" {
        g.sdxs_defaults();
    } else if starter {
        g.steps = 24;
        g.cfg = if matches!(m.family.as_str(), "SD 1.5" | "SD 1.4" | "SD 2.1") {
            7.
        } else {
            6.
        };
    }
}

fn standard_family(family: &str) -> bool {
    matches!(
        family,
        "SD 1.4"
            | "SD 1.5"
            | "SD 2.1"
            | "SDXL 1.0"
            | "SDXL"
            | "Pony"
            | "Illustrious"
            | "NoobAI"
            | "SDXS"
    )
}

/// Pinned sd.cpp rounds standard SD dimensions to the nearest multiple of
/// (VAE factor 8 × diffusion factor 8). Leave unknown and split models alone.
/// The caller must show this as a suggestion and wait for an explicit click.
pub fn canvas_suggestion(g: &Generation, family: &str) -> Option<(u32, u32)> {
    if !standard_family(family) || g.split_model || g.vae.is_some() {
        return None;
    }
    let align = |n: u32| ((n.clamp(64, 4096) + 32) / 64) * 64;
    let fit = (align(g.width), align(g.height));
    (fit != (g.width, g.height)).then_some(fit)
}

/// Only offer recipes for known standalone text-to-image families.
pub fn supports(g: &Generation, family: &str) -> bool {
    standard_family(family)
        && !g.model.as_os_str().is_empty()
        && g.init.is_none()
        && g.mask.is_none()
        && !g.split_model
        && g.vae.is_none()
        && g.clip_l.is_none()
        && g.clip_g.is_none()
        && g.t5xxl.is_none()
        && g.llm.is_none()
        && (family != "SDXS" || g.loras.is_empty())
}

impl Preset {
    pub fn apply(self, g: &mut Generation, family: &str) {
        if !supports(g, family) {
            return;
        }
        if family == "SDXS" {
            g.sdxs_defaults();
            return;
        }
        // Keep custom canvas size across quality changes. A quality preset
        // shouldn't unexpectedly allocate a larger render target.
        g.steps = match self {
            Self::Draft => 12,
            Self::Balanced => 24,
            Self::Studio => 32,
        };
        g.cfg = match family {
            "SD 1.4" | "SD 1.5" | "SD 2.1" => 7.,
            _ => 6.,
        };
        g.cache = "off".into();
        g.sampler = "auto".into();
        g.scheduler = "auto".into();
    }
}

/// Must be cheap enough to call from the UI thread. File checks and actual
/// rendering are handled off-thread. The caller checks LoRA family metadata.
pub fn preview(g: &Generation, family: &str) -> Option<Generation> {
    if !supports(g, family)
        || g.validate().is_err()
        || !g.model.is_absolute()
        || g.loras.iter().any(|l| !l.path.is_absolute())
    {
        return None;
    }
    if g.effects.control {
        // Do not silently discard a composition guide.
        return None;
    }
    let mut p = g.clone();
    p.effects = Default::default();
    let cap = if family == "SDXS" {
        p.steps = 1;
        p.cfg = 1.;
        p.sampler = "auto".into();
        p.scheduler = "auto".into();
        512
    } else {
        p.steps = p.steps.min(8);
        448
    };
    p.cache = "off".into();
    let longer = g.width.max(g.height);
    // The SD 1.5 worker rounds dimensions to 64 pixels. Use the largest
    // aligned draft close to the original aspect. Try one smaller canvas when
    // that would preserve the proportions more faithfully (e.g. 384 × 256).
    let shorter = g.width.min(g.height);
    let units = (longer.min(cap) + 32) / 64;
    let candidate = |u: u32| {
        let v = (shorter * u + longer / 2) / longer;
        let error = (v * longer).abs_diff(u * shorter);
        (v > 0 && error * 10 <= u * shorter).then_some((u, v, error))
    };
    let (u, v, _) = [units, units - 1]
        .into_iter()
        .filter_map(candidate)
        .min_by_key(|&(u, _, err)| err * 1000 / (u * shorter))?;
    (p.width, p.height) = if g.width >= g.height {
        (u * 64, v * 64)
    } else {
        (v * 64, u * 64)
    };
    p.validate().ok()?;
    Some(p)
}

/// This adapter is dedicated to preview requests. It comes from the matched
/// managed installation. Never rewrite the original LoRA stack or prompt.
pub fn accelerate(p: &mut Generation, path: &std::path::Path) -> bool {
    if !path.is_absolute() || p.loras.len() >= 32 || p.loras.iter().any(|l| l.path == path) {
        return false;
    }
    p.steps = 4;
    p.cfg = 1.;
    p.sampler = "lcm".into();
    p.scheduler = "lcm".into();
    p.loras.push(bop_not_slop::generation::Lora {
        path: path.to_owned(),
        weight: 1.,
    });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use bop_not_slop::generation::Lora;
    fn input() -> Generation {
        Generation {
            prompt: "a paper boat".into(),
            negative: "fog".into(),
            width: 1536,
            height: 1024,
            model: std::env::temp_dir().join("model.gguf"),
            cache: "ucache".into(),
            loras: vec![Lora {
                path: std::env::temp_dir().join("style.safetensors"),
                weight: 0.6,
            }],
            ..Generation::default()
        }
    }
    #[test]
    fn manual_canvas_fit_is_explicit_and_preserves_compatible_sizes() {
        let mut g = input();
        assert_eq!(canvas_suggestion(&g, "SDXL 1.0"), None);
        g.width = 120;
        g.height = 176;
        let original = g.clone();
        assert_eq!(canvas_suggestion(&g, "SD 1.5"), Some((128, 192)));
        assert_eq!(g, original);
        assert_eq!(canvas_suggestion(&g, "Unknown"), None);
        g.split_model = true;
        assert_eq!(canvas_suggestion(&g, "SD 1.5"), None);
        g.split_model = false;
        g.width = 4096;
        g.height = 64;
        assert_eq!(canvas_suggestion(&g, "SD 2.1"), None);
        g.width = 101;
        g.height = 512;
        assert_eq!(canvas_suggestion(&g, "SDXS"), Some((128, 512)));
    }

    #[test]
    fn quality_choices_keep_user_assets_and_canvas() {
        let mut g = input();
        let original = g.clone();
        for (mode, steps) in [
            (Preset::Draft, 12),
            (Preset::Balanced, 24),
            (Preset::Studio, 32),
        ] {
            mode.apply(&mut g, "SDXL 1.0");
            assert_eq!(g.steps, steps);
            assert_eq!(g.model, original.model);
            assert_eq!(g.loras, original.loras);
            assert_eq!((g.width, g.height), (1536, 1024));
            assert_eq!(g.cache, "off");
        }
    }
    #[test]
    fn live_budget_is_bounded_and_isolated() {
        let g = input();
        let p = preview(&g, "Pony").unwrap();
        assert_eq!((p.steps, p.width, p.height), (8, 384, 256));
        assert_eq!(p.seed, g.seed);
        assert_eq!(p.prompt, g.prompt);
        assert_eq!(p.negative, g.negative);
        assert_eq!(p.loras, g.loras);
        assert_eq!(p.cache, "off");
        assert_eq!(g, input());
        assert!(preview(&g, "SDXS").is_none());
        let mut s = g;
        s.loras.clear();
        Preset::Studio.apply(&mut s, "SDXS");
        assert_eq!((s.width, s.height, s.steps, s.cfg), (512, 512, 1, 1.));
        assert_eq!(preview(&s, "SDXS"), Some(s));
    }
    #[test]
    fn preview_boost_keeps_the_original_and_skips_final_effects() {
        let mut g = input();
        g.effects.hires = true;
        let original = g.clone();
        let mut preview = super::preview(&g, "SD 1.5").unwrap();
        let adapter = std::env::temp_dir().join("lcm.safetensors");
        assert!(accelerate(&mut preview, &adapter));
        assert!(!accelerate(&mut preview, &adapter));
        assert_eq!(
            (preview.steps, preview.cfg, preview.sampler.as_str()),
            (4, 1., "lcm")
        );
        assert!(!preview.effects.enhanced());
        assert_eq!(preview.loras.len(), 2);
        assert_eq!(preview.loras[0], g.loras[0]);
        assert_eq!(original, g);
        assert!(bop_not_slop::generation::lcm_weight("Pony").is_none());
        assert!(bop_not_slop::generation::lcm_weight("SD 2.1").is_none());
        assert_ne!(
            bop_not_slop::generation::lcm_weight("SD 1.5").unwrap().name,
            bop_not_slop::generation::lcm_weight("SDXL").unwrap().name
        );
    }
    #[test]
    fn unsupported_previews_stay_idle() {
        let mut g = input();
        assert!(preview(&g, "Unknown").is_none());
        g.init = Some("source.png".into());
        assert!(preview(&g, "SD 1.5").is_none());
        g.init = None;
        g.split_model = true;
        assert!(preview(&g, "SDXL").is_none());
        g.split_model = false;
        g.prompt = "<lora:injected>".into();
        assert!(preview(&g, "SDXL").is_none());
        g.prompt = "tiny".into();
        g.width = 4096;
        g.height = 64;
        assert!(preview(&g, "SDXL").is_none());
    }
}

#[cfg(test)]
mod transitions {
    use super::*;
    use bop_not_slop::catalog::{Kind, Model};
    #[test]
    fn first_sd15_uses_native_size_without_rewriting_edits_or_other_families() {
        let mut base = Model::default();
        base.kind = Kind::Checkpoint;
        base.path = Some("model.safetensors".into());
        base.family = "SD 1.5".into();
        let mut g = Generation::default();
        choose_checkpoint(&mut g, &base, &[]);
        assert_eq!((g.width, g.height, g.cfg), (512, 512, 7.));
        for mut modified in [
            Generation {
                width: 768,
                ..Default::default()
            },
            Generation {
                model: "other.safetensors".into(),
                ..Default::default()
            },
            Generation {
                init: Some("art.png".into()),
                ..Default::default()
            },
            Generation {
                cfg: 5.,
                ..Default::default()
            },
        ] {
            let expected = (modified.width, modified.height, modified.cfg);
            choose_checkpoint(&mut modified, &base, &[]);
            assert_eq!((modified.width, modified.height, modified.cfg), expected);
        }
        base.family = "SDXL".into();
        let mut g = Generation::default();
        choose_checkpoint(&mut g, &base, &[]);
        assert_eq!((g.width, g.height, g.cfg), (1024, 1024, 6.));
    }

    #[test]
    fn leaving_starter_fixes_defaults_and_preserves_edits() {
        let mut tiny = Model::default();
        tiny.path = Some("starter.gguf".into());
        tiny.family = "SDXS".into();
        tiny.kind = Kind::Checkpoint;
        let mut full = tiny.clone();
        full.path = Some("local.safetensors".into());
        full.family = "SDXL 1.0".into();
        let mut g = Generation::default();
        for (before, after) in [(1, 24), (9, 9)] {
            choose_checkpoint(&mut g, &tiny, &[]);
            g.steps = before;
            choose_checkpoint(&mut g, &full, std::slice::from_ref(&tiny));
            assert_eq!(g.steps, after);
            assert_eq!(g.cfg, if before == 1 { 6. } else { 1. });
        }
        let mut other = tiny;
        other.kind = Kind::Other;
        choose_checkpoint(&mut g, &other, &[]);
        assert_eq!(&g.model, full.path.as_ref().unwrap());
    }
}
