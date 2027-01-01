//! Alternative when the Linux desktop portal cannot present a native dialog.
use super::*;
pub(super) struct Browser {
    what: Pick,
    dir: PathBuf,
    text: String,
    request: u64,
    entries: Option<Result<Vec<(PathBuf, bool)>>>,
}
fn folder(p: &Pick) -> bool {
    matches!(
        p,
        Pick::Storage
            | Pick::Folder
            | Pick::DetectorFolder
            | Pick::Dataset
            | Pick::WelcomeFolder
            | Pick::DetailFile(_, DetailSlot::Directory)
    )
}
fn save_name(p: &Pick) -> Option<String> {
    match p {
        Pick::Export(_, f) => Some(format!("BNO.{}", f.extensions()[0])),
        Pick::TaggedPng(..) => Some("BNO.png".into()),
        Pick::SaveRecipe(_) => Some("recipe.json".into()),
        Pick::Kohya(_) => Some("dataset.toml".into()),
        _ => None,
    }
}
fn path_for(p: &Pick, dir: &Path) -> String {
    save_name(p)
        .map_or_else(|| dir.to_owned(), |n| dir.join(n))
        .display()
        .to_string()
}
pub(super) fn validate(what: &Pick, path: &Path) -> Result<()> {
    anyhow::ensure!(path.is_absolute(), "Enter an absolute path.");
    if folder(what) {
        anyhow::ensure!(path.is_dir(), "Choose an existing folder.");
    } else if save_name(what).is_some() {
        let target = match what {
            Pick::Export(src, f) => f.destination(src, path)?,
            Pick::TaggedPng(src, _) => Format::Png.destination(src, path)?,
            _ => path.to_owned(),
        };
        anyhow::ensure!(
            !target.try_exists()? && target.symlink_metadata().is_err(),
            "Choose a new filename to keep the existing file."
        );
    } else {
        anyhow::ensure!(path.is_file(), "Choose an existing file.");
    }
    Ok(())
}
impl Studio {
    pub(super) fn start_browse(&mut self, what: Pick) {
        let dir = directories::UserDirs::new()
            .map_or_else(|| self.root.clone(), |d| d.home_dir().to_owned());
        self.browse = Some(Browser {
            what,
            dir: dir.clone(),
            text: String::new(),
            request: stamp(),
            entries: None,
        });
        self.list_dir(dir);
    }
    fn list_dir(&mut self, dir: PathBuf) {
        let Some(b) = &mut self.browse else { return };
        b.request = b.request.wrapping_add(1);
        b.dir = dir.clone();
        b.entries = None;
        b.text = path_for(&b.what, &dir);
        let id = b.request;
        let only_folders = folder(&b.what) || save_name(&b.what).is_some();
        self.spawn(move || {
            let items = fs::read_dir(dir).map(|entries| {
                let mut v: Vec<_> = entries
                    .flatten()
                    .filter_map(|item| {
                        let path = item.path();
                        let is_dir = path.is_dir();
                        (is_dir || !only_folders).then_some((path, is_dir))
                    })
                    .take(4096)
                    .collect();
                v.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                v
            });
            Ok(Msg::Entries(id, items.map_err(Into::into)))
        });
    }
    pub(super) fn receive_entries(&mut self, id: u64, items: Result<Vec<(PathBuf, bool)>>) {
        if let Some(b) = &mut self.browse
            && b.request == id
        {
            b.entries = Some(items);
        }
    }
    pub(super) fn browse_dialog(&mut self, ctx: &Context) {
        let Some(b) = &mut self.browse else { return };
        let mut next = None;
        let mut choose = false;
        let response = Modal::new(Id::new("local-files"))
            .frame(card().fill(PANEL).inner_margin(18))
            .show(ctx, |ui| {
                ui.set_width(430.);
                title(
                    ui,
                    if folder(&b.what) {
                        "Choose folder"
                    } else if save_name(&b.what).is_some() {
                        "Save a new file"
                    } else {
                        "Choose file"
                    },
                );
                ui.horizontal(|ui| {
                    if ui.button("Up").clicked() {
                        next = b.dir.parent().map(Path::to_owned);
                    }
                    ui.add(Label::new(b.dir.display().to_string()).truncate());
                });
                if let Some(Ok(entries)) = &b.entries {
                    ScrollArea::vertical().max_height(220.).show_rows(
                        ui,
                        21.,
                        entries.len(),
                        |ui, rows| {
                            for i in rows {
                                let (path, is_dir) = &entries[i];
                                if ui
                                    .add(
                                        Button::new(format!(
                                            "{}{}",
                                            filename(path),
                                            if *is_dir { "/" } else { "" }
                                        ))
                                        .frame(false)
                                        .truncate(),
                                    )
                                    .clicked()
                                {
                                    if *is_dir {
                                        next = Some(path.clone());
                                    } else {
                                        b.text = path.display().to_string();
                                    }
                                }
                            }
                        },
                    );
                } else if b.entries.is_none() {
                    hint(ui, "Reading folder…");
                } else {
                    hint(ui, "Cannot read this folder. Paste another path.");
                }
                hint(ui, "Full path");
                ui.add(TextEdit::singleline(&mut b.text).desired_width(f32::INFINITY));
                ui.horizontal(|ui| {
                    if ui.button("Cancel").clicked() {
                        ui.close();
                    }
                    if ui.button("Go to folder").clicked() {
                        next = Some(PathBuf::from(&b.text));
                    }
                    choose = ui
                        .button(if save_name(&b.what).is_some() {
                            "Save"
                        } else {
                            "Select"
                        })
                        .clicked();
                });
            });
        if response.should_close() {
            self.browse = None;
        } else if let Some(dir) = next {
            self.list_dir(dir);
        } else if choose && let Some(b) = self.browse.take() {
            self.pick_at(b.what, Some(b.text.into()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fallback_never_selects_existing_export_or_mistakes_file_for_folder() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let existing = dir.path().join("existing.png");
        fs::write(&existing, b"keep")?;
        let pick = Pick::Export(dir.path().join("original.png"), Format::Png);
        assert!(validate(&pick, &existing).is_err());
        assert!(validate(&pick, &existing.with_extension("")).is_err());
        assert!(validate(&Pick::Folder, &existing).is_err());
        validate(&pick, &dir.path().join("new.png"))?;
        validate(&Pick::Storage, dir.path())?;
        Ok(())
    }
}
