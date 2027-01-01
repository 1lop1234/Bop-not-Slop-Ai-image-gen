//! Only opted-in folders persist. Keep detector discovery off the UI thread.
use super::*;
use serde::{Deserialize, Serialize};
use std::{fs::File, io::Read, path::Path};

const MAX_FOLDERS: usize = 12;
const MAX_FILES: usize = 128;

#[derive(Default, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct Folders {
    roots: Vec<PathBuf>,
    #[serde(skip)]
    pub(super) files: Vec<PathBuf>,
    #[serde(skip)]
    scanning: bool,
    #[serde(skip)]
    refresh: bool,
}

impl Studio {
    pub(crate) fn scan_detectors(&mut self, add: Option<PathBuf>) {
        let folders = &mut self.s.detector_folders;
        if let Some(path) = add
            && !folders.roots.contains(&path)
        {
            if folders.roots.len() >= MAX_FOLDERS {
                self.error("Remove a detector folder before adding another.");
                return;
            }
            folders.roots.push(path);
        }
        if folders.scanning {
            folders.refresh = true;
            return;
        }
        folders.refresh = false;
        if folders.roots.is_empty() {
            folders.files.clear();
            return;
        }
        folders.scanning = true;
        let roots = folders.roots.clone();
        self.spawn(move || Ok(Msg::DetectorIndex(scan(&roots))));
    }
    pub(crate) fn detectors_loaded(&mut self, files: Vec<PathBuf>) {
        let folders = &mut self.s.detector_folders;
        folders.scanning = false;
        if folders.refresh {
            self.scan_detectors(None);
        } else {
            folders.files = files;
        }
    }
    pub(super) fn refresh_detectors(&mut self) {
        if self.s.detector_folders.refresh && !self.s.detector_folders.scanning {
            self.scan_detectors(None);
            self.mark_changed();
        }
    }
}

impl Folders {
    pub(super) fn show(&mut self, ui: &mut Ui, pick: &mut Option<Pick>) {
        if self.scanning {
            ui.weak("Looking for detectors…");
            return;
        }
        if self.roots.len() < MAX_FOLDERS
            && ui
                .link("Add detector folder")
                .on_hover_text(
                    "Find local YOLOv8 SafeTensors detectors. No files are moved or downloaded.",
                )
                .clicked()
        {
            *pick = Some(Pick::DetectorFolder);
        }
        if self.roots.is_empty() {
            return;
        }
        self.roots.retain(|root| {
            ui.horizontal(|ui| {
                let keep = !Icon::Close
                    .button(ui, "Stop scanning this folder. Keep the files.")
                    .clicked();
                ui.add(Label::new(filename(root)).truncate())
                    .on_hover_text(root.display().to_string());
                self.refresh |= !keep;
                keep
            })
            .inner
        });
        if ui
            .link(format!("Rescan · {} found", self.files.len()))
            .on_hover_text("Scan up to 12 folders, 4 levels deep. Show up to 128 detectors.")
            .clicked()
        {
            self.refresh = true;
        }
    }
}

fn recognized(path: &Path) -> anyhow::Result<bool> {
    let mut file = File::open(path)?;
    let mut length = [0; 8];
    file.read_exact(&mut length)?;
    // Ignore large checkpoint headers. Detection models need much less space.
    if u64::from_le_bytes(length) > 1024 * 1024 {
        return Ok(false);
    }
    let bytes = file.metadata()?.len();
    let header = bop_not_slop::catalog::tensor_header(&mut file, bytes)?;
    Ok(header
        .metadata()
        .as_ref()
        .and_then(|m| m.get("yolov8.variant"))
        .is_some_and(|v| v == "detect")
        && header.info("model.0.conv.weight").is_some()
        && header.info("model.22.cv3.2.2.weight").is_some())
}

fn scan(roots: &[PathBuf]) -> Vec<PathBuf> {
    let mut paths = std::collections::BTreeSet::new();
    for root in roots.iter().take(MAX_FOLDERS) {
        for entry in walkdir::WalkDir::new(root)
            .follow_root_links(false)
            .max_depth(4)
            .into_iter()
            .take(4096)
            .flatten()
            .filter(|e| {
                e.file_type().is_file()
                    && e.path()
                        .extension()
                        .is_some_and(|s| s.eq_ignore_ascii_case("safetensors"))
            })
            .take(256)
        {
            if recognized(entry.path()).unwrap_or(false) {
                paths.insert(entry.into_path());
                if paths.len() == MAX_FILES {
                    return paths.into_iter().collect();
                }
            }
        }
    }
    paths.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn detector_scan_uses_validated_headers_and_persists_only_roots() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path().to_owned();
        let model = root.join("custom.SAFETENSORS");
        let header = br#"{"__metadata__":{"yolov8.variant":"detect"},"model.0.conv.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]},"model.22.cv3.2.2.weight":{"dtype":"U8","shape":[1],"data_offsets":[1,2]}}"#;
        let bytes = [&(header.len() as u64).to_le_bytes()[..], header, &[0, 1]].concat();
        std::fs::write(&model, &bytes)?;
        std::fs::write(
            root.join("truncated.safetensors"),
            &bytes[..bytes.len() - 1],
        )?;
        std::fs::write(root.join("face.pt"), bytes)?;
        std::fs::write(root.join("large.safetensors"), u64::MAX.to_le_bytes())?;
        let folders = Folders {
            roots: vec![root.clone()],
            files: scan(&[root.clone(), root.clone()]),
            ..Default::default()
        };
        assert_eq!(folders.files, vec![model]);
        assert_eq!(serde_json::to_value(&folders)?, serde_json::json!([root]));
        Ok(())
    }
}
