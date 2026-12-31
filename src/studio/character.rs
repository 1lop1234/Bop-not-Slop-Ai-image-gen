//! Local character profiles are opt-in and tied to the selected checkpoint.
use super::*;
use std::path::Path;

// Cheap catalog checks for the UI. The renderer verifies the actual tensor
// layout off the UI thread before starting a generation.
pub(super) fn unavailable(g: &Generation, family: &str) -> Option<&'static str> {
    let name = filename(&g.model).to_ascii_lowercase();
    let xl = matches!(
        family,
        "SDXL" | "SDXL 1.0" | "Pony" | "Illustrious" | "Animagine XL"
    ) || (matches!(family, "" | "Unknown")
        && (name.contains("animagine") || name.contains("sdxl")));
    if !xl
        || !name.ends_with(".safetensors")
        || [
            "vpred", "v-pred", "v_pred", "v pred", "noobai", "noob-ai", "refiner", "inpaint",
        ]
        .iter()
        .any(|tag| name.contains(tag))
    {
        return Some(
            "Choose a standard SDXL .safetensors checkpoint with epsilon prediction, such as Animagine XL.",
        );
    }
    if g.split_model
        || g.vae.is_some()
        || g.clip_l.is_some()
        || g.clip_g.is_some()
        || g.t5xxl.is_some()
        || g.llm.is_some()
    {
        return Some("Use a complete SDXL checkpoint without separate encoders or a custom VAE.");
    }
    if g.init.is_some() || g.mask.is_some() || g.effects.enhanced() {
        return Some("Remove the source image and turn off render effects to use a character.");
    }
    None
}

fn file_button(ui: &mut Ui, label: &str, selected: Option<&Path>, help: &str) -> bool {
    let (label, tip) = match selected.filter(|p| !p.as_os_str().is_empty()) {
        Some(path) => (
            format!("{label} · {}", filename(path)),
            format!("{}\n{help}", path.display()),
        ),
        None => (format!("Choose {label}"), help.to_owned()),
    };
    ui.add(
        Button::new(label)
            .truncate()
            .min_size(vec2(ui.available_width(), 30.)),
    )
    .on_hover_text(tip)
    .clicked()
}

impl Studio {
    pub(super) fn character_picker(&mut self, ui: &mut Ui) {
        if !self.reference_available(&self.s.gen_settings.model) {
            return;
        }
        let g = &self.s.gen_settings;
        let status = match &g.character {
            None => "",
            Some(c) if c.adapter.as_os_str().is_empty() => "  ·  Setup",
            Some(_) => "  ·  On",
        };
        let mut pick = None;
        let mut download = None;
        let mut changed = false;
        CollapsingHeader::new(format!("Character reference{status}"))
            .id_salt("character-reference")
            .icon(icons::disclosure)
            .default_open(false)
            .show(ui, |ui| {
                let reason = unavailable(&self.s.gen_settings, self.current_checkpoint().map_or("", |m| m.family.as_str()));
                let g = &mut self.s.gen_settings;
                if let Some(reason) = reason {
                    hint(ui, reason);
                } else {
                    if file_button(
                        ui, "profile", g.character.as_ref().map(|c| c.profile.as_path()),
                        "Choose a .bno-character profile. Switching checkpoints clears it.",
                    ) {
                        pick = Some(Pick::CharacterProfile(g.model.clone()));
                    }
                    if let Some(c) = &mut g.character {
                        if file_button(ui, "adapter", Some(&c.adapter), "Choose IP-Adapter Classic SDXL ViT-H (.safetensors).") {
                            pick = Some(Pick::CharacterAdapter(c.profile.clone()));
                        }
                        if c.adapter.as_os_str().is_empty()
                            && let Some(path) = effects::offer(ui, &self.s.jobs, generation::character_weight(), &mut download)
                        {
                            c.adapter = path;
                            changed = true;
                        }
                        ui.spacing_mut().slider_width = (ui.available_width() - 120.).max(50.);
                        changed |= ui.add(Slider::new(&mut c.strength, 0.0..=1.0).step_by(0.05).text("Strength"))
                            .on_hover_text("Higher values favor the reference. Lower values give the prompt more influence.")
                            .changed();
                    }
                }
                if g.character.is_some() && Icon::Close.quiet(ui, "Clear reference")
                    .on_hover_text("Remove the profile and adapter from Create. Both files stay on disk.")
                    .clicked()
                {
                    g.character = None;
                    changed = true;
                }
            })
            .header_response
            .on_hover_text("Experimental SDXL character guidance. Works with LoRAs. Live previews pause while a profile is selected.");
        if let Some(what) = pick {
            self.pick(what);
        }
        if let Some(name) = download {
            self.enqueue(Task::Weight(name));
        }
        if changed {
            self.mark_changed();
        }
    }
}
