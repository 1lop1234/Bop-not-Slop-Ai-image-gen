use super::*;
use image::{Rgb, RgbImage};
use tempfile::tempdir;

fn dataset(dir: &Path) -> Result<Training> {
    let folder = dir.join("Cloud studies");
    fs::create_dir(&folder)?;
    for (name, color) in [
        ("Fog.JPG", [230, 237, 245]),
        ("Storm.png", [60, 83, 93]),
        ("Rain.webp", [140, 160, 186]),
    ] {
        let mut tile = RgbImage::from_pixel(160, 128, Rgb(color));
        for y in 32..96 {
            for x in 48..112 {
                tile.put_pixel(x, y, Rgb([255, 255, 255]));
            }
        }
        tile.save(folder.join(name))?;
    }
    fs::write(folder.join("Storm.txt"), "\u{feff}storm in winter\n")?;
    fs::write(folder.join("Rain.txt"), "   ")?;
    Ok(Training {
        folder,
        base: "sd15".into(),
        size: 128,
        rank: 4,
        repeats: 1,
        trigger: "white geometric square".into(),
        ..Default::default()
    })
}

fn fixture(path: &Path, rank: u32, up: u16) -> Result<()> {
    let end = 4 + rank * 2;
    let header = serde_json::to_vec(&serde_json::json!({
        "lora_unet_x.alpha":{"dtype":"F32","shape":[],"data_offsets":[0,4]},
        "lora_unet_x.lora_down.weight":{"dtype":"F16","shape":[rank,1],"data_offsets":[4,end]},
        "lora_unet_x.lora_up.weight":{"dtype":"F16","shape":[1,rank],"data_offsets":[end,end+rank*2]}
    }))?;
    let mut file = File::create(path)?;
    file.write_all(&(header.len() as u64).to_le_bytes())?;
    file.write_all(&header)?;
    file.write_all(&(rank as f32).to_le_bytes())?;
    for word in [0x3c00, up] {
        for _ in 0..rank {
            file.write_all(&word.to_le_bytes())?;
        }
    }
    Ok(())
}

#[test]
fn ordinary_folder_inspection_is_shallow_and_reports_bad_captions() -> Result<()> {
    let root = tempdir()?;
    let t = dataset(root.path())?;
    let nested = t.folder.join("nested");
    fs::create_dir(&nested)?;
    fs::copy(t.folder.join("Storm.png"), nested.join("Ignored.png"))?;
    fs::write(t.folder.join("Oops.png"), [1, 2, 3])?;
    let data = inspect(&t.folder)?;
    assert_eq!(data.samples.len(), 3);
    let storm = data
        .samples
        .iter()
        .find(|s| s.path.ends_with("Storm.png"))
        .unwrap();
    assert_eq!(storm.caption.as_deref(), Some("storm in winter"));
    assert_eq!((storm.width, storm.height), (160, 128));
    assert!(data.warnings.iter().any(|w| w.contains("Oops.png")));
    assert!(data.warnings.iter().any(|w| w.contains("Empty caption")));
    assert!(data.warnings.iter().any(|w| w.contains("centered square")));
    assert!(data.warnings.iter().any(|w| w.starts_with('2')));
    Ok(())
}

#[test]
fn plain_names_repeats_and_trigger_arrive_without_a_shell() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    let original = fs::read(t.folder.join("Storm.png"))?;
    t.repeats = 7;
    t.trigger = "--door \"night\" & sky".into();
    let out = root.path().join("new run");
    let prepared = prepare(&t, &std::env::current_exe()?, &out)?;
    assert_eq!(prepared.steps, 21);
    let args: Vec<_> = prepared
        .command
        .get_args()
        .map(|s| s.to_string_lossy())
        .collect();
    assert_eq!(args[0], "style");
    assert_eq!(args[1], "train");
    assert!(args.iter().any(|s| s == "--trigger=--door \"night\" & sky"));
    assert!(args.windows(2).any(|w| w == ["--steps", "21"]));
    let stage = prepared._staging.path().to_path_buf();
    assert_eq!(fs::read_dir(&stage)?.count(), 3);
    for item in fs::read_dir(&stage)? {
        assert_eq!(image::image_dimensions(item?.path())?, (128, 128));
    }
    drop(prepared);
    assert!(!stage.exists());
    assert_eq!(fs::read(t.folder.join("Storm.png"))?, original);
    assert_eq!(fs::read_dir(&t.folder)?.count(), 5);
    Ok(())
}

#[test]
fn bad_requests_do_not_launch_or_replace_files() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    let out = root.path().join("run");
    let exe = std::env::current_exe()?;
    assert!(prepare_cancelable(&t, &exe, &out, &AtomicBool::new(true)).is_err());
    t.lr = f64::NAN;
    assert!(prepare(&t, &exe, &out).is_err());
    t.lr = 1e-4;
    t.size = 450;
    assert!(prepare(&t, &exe, &out).is_err());
    t.size = 128;
    t.base = "some-user/unknown".into();
    assert!(prepare(&t, &exe, &out).is_err());
    t.base = "sd15".into();
    t.repeats = 0;
    assert!(prepare(&t, &exe, &out).is_err());
    t.repeats = 1;
    fs::create_dir_all(&out)?;
    let prior = out.join("style-sd15.safetensors");
    fs::write(&prior, b"existing")?;
    assert!(prepare(&t, &exe, &out).is_err());
    assert_eq!(fs::read(prior)?, b"existing");
    Ok(())
}

#[test]
fn export_uses_explicit_repeats_and_escaped_toml_strings() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    t.repeats = 11;
    t.trigger = r#"a "light" \ drawing"#.into();
    let dest = root.path().join("dataset.toml");
    export_kohya(&t, &dest)?;
    let text = fs::read_to_string(&dest)?;
    assert!(text.contains("Cloud studies"));
    assert!(text.contains(r#"class_tokens = "a \"light\" \\ drawing""#));
    assert!(text.contains("num_repeats = 11"));
    assert!(text.contains("caption_extension = \".txt\""));
    assert!(export_kohya(&t, &dest).is_err());
    Ok(())
}

#[test]
fn numbered_checkpoint_resume_checks_rank_and_progress() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    let ckpt = root.path().join("style-sd15-step3.safetensors");
    fixture(&ckpt, 4, 0x3c00)?;
    let out = root.path().join("new run");
    let exe = std::env::current_exe()?;
    t.resume = Some(ckpt.clone());
    assert!(prepare(&t, &exe, &out).is_err());
    t.repeats = 2;
    t.rank = 16;
    assert!(prepare(&t, &exe, &out).is_err());
    t.rank = 4;
    let p = prepare(&t, &exe, &out)?;
    assert!(p.command.get_args().any(|a| a == ckpt.as_os_str()));
    Ok(())
}

#[test]
fn rejects_empty_nonfinite_and_truncated_weights() -> Result<()> {
    let root = tempdir()?;
    let out = root.path().join("style.safetensors");
    for bad in [0x0000, 0x8000, 0x7c00, 0x7dff, 0xfc00] {
        fixture(&out, 4, bad)?;
        assert!(verify(&out).is_err());
    }
    fixture(&out, 4, 0xbc00)?;
    verify(&out)?;
    let mut data = fs::read(&out)?;
    data.pop();
    fs::write(&out, data)?;
    assert!(verify(&out).is_err());
    fs::write(&out, u64::MAX.to_le_bytes())?;
    assert!(verify(&out).is_err());
    Ok(())
}

#[test]
fn memory_estimate_tracks_resolution_and_reuses_latents() {
    let mut t = Training::default();
    let baseline = memory_gib(&t, 10);
    t.repeats = 100;
    assert_eq!(memory_gib(&t, 10), baseline);
    t.size = 1024;
    assert!(memory_gib(&t, 10) > baseline);
    t.size = 256;
    assert!(memory_gib(&t, 10) < baseline);
}

#[test]
fn progress_requires_real_training_totals() {
    assert_eq!(
        progress("INFO sdxl-style-train  4/33 (12%) · 1s elapsed"),
        Some((4, 33))
    );
    assert_eq!(progress("sd-style-train  3/3 (100%)"), Some((3, 3)));
    for line in [
        "sd-style-train: checkpoint @ step 3",
        "sd-style-train  0/0",
        "sd-style-train  31/30",
        "download 4/50",
    ] {
        assert_eq!(progress(line), None);
    }
}

#[test]
#[ignore = "requires Plakat 7.21.0 executable and SD 1.5 training weights"]
fn smoke_sd15_training() -> Result<()> {
    let worker =
        std::env::var_os("BOP_TEST_PLAKAT").context("Set BOP_TEST_PLAKAT to Plakat 7.21.0.")?;
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    t.captions = true;
    let dir = root.path().join("test-run");
    let mut p = prepare(&t, Path::new(&worker), &dir)?;
    let output = p.command.output()?;
    let log = format!(
        "{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    eprintln!("{log}");
    assert!(output.status.success());
    assert!(log.contains("Encoded 2 distinct training prompts"));
    assert!(log.lines().any(|l| progress(l) == Some((3, 3))));
    verify(&p.output)?;
    verify(&dir.join("style-sd15-step2.safetensors"))?;
    if let Some(path) = std::env::var_os("BOP_TEST_EXPORT") {
        let mut out = File::create_new(path)?;
        std::io::copy(&mut File::open(&p.output)?, &mut out)?;
    }
    Ok(())
}

#[test]
fn stage_captions_once_and_fall_back_to_trigger() -> Result<()> {
    let root = tempdir()?;
    let mut settings = dataset(root.path())?;
    settings.captions = true;
    settings.trigger = "storm".into();
    fs::write(settings.folder.join("Rain.txt"), "light rain\nclouds")?;
    let job = prepare(
        &settings,
        &std::env::current_exe()?,
        &root.path().join("job"),
    )?;
    let stage = job._staging.path();
    assert!(job.command.get_args().any(|a| a == "--bop-captions"));
    assert!(!stage.join("0000000000.txt").exists());
    assert_eq!(
        fs::read_to_string(stage.join("0000000001.txt"))?,
        "storm, light rain clouds"
    );
    assert_eq!(
        fs::read_to_string(stage.join("0000000002.txt"))?,
        "storm in winter"
    );
    Ok(())
}

#[test]
fn goals_preserve_manual_choices_and_distinguish_validation() -> Result<()> {
    let mut t: Training =
        serde_json::from_str(r#"{"trigger":"private trigger","rank":5,"size":320}"#)?;
    assert_eq!(t.preference, Preference::Custom);
    let mut validation = BTreeSet::new();
    for goal in Goal::ALL {
        t.choose_goal(goal);
        assert_eq!(t.rank, 5);
        assert_eq!(t.size, 320);
        assert_eq!(t.trigger, "private trigger");
        validation.insert(goal.validation(&t.trigger));
    }
    assert_eq!(validation.len(), 4);
    let mut t = Training::default();
    t.choose_goal(Goal::Object);
    assert_eq!((t.rank, t.trigger.as_str()), (8, "bnoitem"));
    t.apply_preference(Preference::Quick);
    assert_eq!(t.repeats, 2);
    assert_eq!(t.checkpoint_every(16), 8);
    t.apply_preference(Preference::Thorough);
    assert_eq!(t.checkpoint_every(16), 2);
    for goal in Goal::ALL {
        t.choose_goal(goal);
        for preset in Preference::ALL {
            t.apply_preference(preset);
            validate(&t)?;
        }
    }
    Ok(())
}

#[test]
fn edited_project_stages_approved_caption_and_exclusions() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    let storm = t.folder.join("Storm.png");
    let copy = t.folder.join("Twin.png");
    fs::copy(&storm, &copy)?;
    let data = inspect(&t.folder)?;
    assert_eq!(data.duplicates, vec![(2, 3)]);
    t.captions = true;
    t.edits
        .insert(storm.clone(), "clouds, white geometric square, dusk".into());
    t.focal.insert(storm.clone(), [0., 0.5]);
    t.excluded.insert(copy);
    assert_eq!(t.sample_count(&data), 3);
    let mut t: Training = serde_json::from_slice(&serde_json::to_vec(&t)?)?;
    let exe = std::env::current_exe()?;
    let prepared = prepare(&t, &exe, &root.path().join("first"))?;
    assert_eq!(prepared.steps, 3);
    let staged = prepared._staging.path();
    assert_eq!(
        fs::read_to_string(staged.join("0000000002.txt"))?,
        "white geometric square, clouds, dusk"
    );
    assert!(!staged.join("0000000003.png").exists());
    assert_eq!(caption(&storm)?.as_deref(), Some("storm in winter"));
    t.edits.insert(storm.clone(), "".into());
    let second = prepare(&t, &exe, &root.path().join("second"))?;
    assert!(!second._staging.path().join("0000000002.txt").exists());
    assert_eq!(
        fs::read(staged.join("0000000002.png"))?,
        fs::read(second._staging.path().join("0000000002.png"))?
    );
    t.excluded.insert(storm);
    assert!(prepare(&t, &exe, &root.path().join("third")).is_err());
    Ok(())
}

#[test]
fn lighter_crops_keep_the_requested_resolution_and_match_staged_pixels() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    t.size = 512;
    let initial = t.clone();
    let original_memory = memory_gib(&t, 3);
    t.lighter_crops = true;
    assert_eq!(t.effective_size(), 256);
    assert!(memory_gib(&t, 3) < original_memory);
    let prepared = prepare(&t, &std::env::current_exe()?, &root.path().join("run"))?;
    assert!(
        prepared
            .command
            .get_args()
            .collect::<Vec<_>>()
            .windows(2)
            .any(|w| w == ["--size", "256"])
    );
    for item in fs::read_dir(prepared._staging.path())? {
        assert_eq!(image::image_dimensions(item?.path())?, (256, 256));
    }
    let dest = root.path().join("dataset.toml");
    export_kohya(&t, &dest)?;
    assert!(fs::read_to_string(dest)?.contains("resolution = 256"));
    t.lighter_crops = false;
    assert_eq!(t, initial);
    t.base = "sdxl".into();
    t.lighter_crops = true;
    assert_eq!(t.effective_size(), 384);
    t.size = 128;
    assert_eq!(t.effective_size(), 128);
    Ok(())
}

#[test]
fn cpu_override_is_explicit_and_never_sent_to_an_upstream_trainer() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    let original: Training = serde_json::from_str(r#"{"size":512}"#)?;
    assert!(!original.force_cpu && !original.lighter_crops);
    let worker = root.path().join("bop-trainer-cuda-cudnn.exe");
    fs::write(&worker, [])?;
    assert!(supports_cpu_override(&worker));
    assert!(supports_cpu_override(Path::new("bop-trainer-metal")));
    assert!(!supports_cpu_override(Path::new(
        "plakat-v7.21.0-x86_64-unknown-linux-gnu-cuda"
    )));
    assert!(!supports_cpu_override(Path::new("bop-trainer.example")));
    let normal = prepare(&t, &worker, &root.path().join("auto"))?;
    assert!(!normal.command.get_args().any(|arg| arg == "--device"));
    t.force_cpu = true;
    let forced = prepare(&t, &worker, &root.path().join("cpu"))?;
    assert!(
        forced
            .command
            .get_args()
            .collect::<Vec<_>>()
            .windows(2)
            .any(|w| w == ["--device", "cpu"])
    );
    assert!(prepare(&t, &std::env::current_exe()?, &root.path().join("unknown")).is_err());
    Ok(())
}

#[test]
fn v2_stages_budgeted_buckets_and_masks_and_refuses_legacy_workers() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    t.size = 256;
    t.buckets = true;
    t.masks = true;
    t.legacy_gpu = true;
    let old = root.path().join("bop-trainer.exe");
    let new = root.path().join("bop-trainer-v2-cuda.exe");
    fs::write(&old, [])?;
    fs::write(&new, [])?;
    assert!(prepare(&t, &old, &root.path().join("old")).is_err());
    let prep = prepare(&t, &new, &root.path().join("v2"))?;
    let env = prep
        .command
        .get_envs()
        .collect::<std::collections::HashMap<_, _>>();
    for k in ["BNO_MASKS", "BNO_FP32", "BNO_TRAIN_CACHE", "BNO_BUCKETS"] {
        assert!(env[std::ffi::OsStr::new(k)].is_some(), "{k}");
    }
    assert!(prep.command.get_args().any(|a| a == "--bop-studio"));
    let png = prep._staging.path().join("0000000000.png");
    let dims = image::image_dimensions(&png)?;
    assert!(dims.0 > dims.1);
    assert_eq!(
        image::ImageReader::open(png.with_extension("mask"))?
            .with_guessed_format()?
            .into_dimensions()?,
        dims
    );
    for size in (128..=1024).step_by(64) {
        for (w, h) in [(1, 512), (4096, 11), (4, 3), (10, 10), (1080, 1920)] {
            let [x, y] = prepared::bucket(w, h, size);
            assert!(
                x * y <= size * size
                    && x % 64 == 0
                    && y % 64 == 0
                    && x.min(y) >= 128
                    && x.max(y) <= 1024
            );
        }
    }
    assert_eq!(fs::read_dir(&t.folder)?.count(), 5);
    Ok(())
}

#[test]
#[ignore = "Requires a BNO v2 worker and cached SD 1.5 components"]
fn native_bucket_mask_cache_resume() -> Result<()> {
    use safetensors::SafeTensors;
    let worker = PathBuf::from(std::env::var_os("BOP_TEST_PLAKAT").context("Set BOP_TEST_PLAKAT")?);
    ensure!(studio_worker(&worker), "Select the version 2 worker.");
    let tmp = tempdir()?;
    let mut t = dataset(tmp.path())?;
    t.size = 192;
    t.buckets = true;
    t.masks = true;
    t.captions = true;
    image::RgbImage::from_fn(128, 220, |x, y| Rgb([(x + y) as u8, 20, 192]))
        .save(t.folder.join("Rain.webp"))?;
    let run = |settings: &Training, name: &str| -> Result<(Vec<u8>, String)> {
        let mut p = prepare(settings, &worker, &tmp.path().join(name))?;
        let result = p.command.output()?;
        let log = format!(
            "{}{}",
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        );
        ensure!(result.status.success(), "Worker failed. {log}");
        verify(&p.output)?;
        Ok((fs::read(&p.output)?, log))
    };
    let (full, _) = run(&t, "uninterrupted")?;
    let checkpoint = tmp
        .path()
        .join("uninterrupted/style-sd15-step2.safetensors");
    assert!(checkpoint.with_extension("bnostate").is_file());
    t.resume = Some(checkpoint);
    let (resumed, log) = run(&t, "resumed")?;
    assert!(log.contains("restored FP32 weights and AdamW moments"));
    assert_eq!(log.matches("BNO reused latent").count(), 3);
    assert_eq!(log.matches("BNO reused conditioning").count(), 2);
    let a = SafeTensors::deserialize(&full)?;
    let b = SafeTensors::deserialize(&resumed)?;
    assert_eq!(a.len(), 384);
    assert_eq!(a.len(), b.len());
    for (name, view) in a.tensors() {
        assert!(
            view.data() == b.tensor(&name)?.data(),
            "{name} changed on resume"
        );
        if name.contains(".lora_up.") {
            assert!(view.data().iter().any(|x| *x != 0), "{name} stayed at zero");
        }
    }
    Ok(())
}

#[test]
fn old_projects_and_queued_jobs_preserve_their_standard_base() -> Result<()> {
    let old: Training =
        serde_json::from_str(r#"{"base":"sdxl","sample_model":"comparison.safetensors"}"#)?;
    assert!(old.checkpoint.is_none());
    assert!(!old.follow_create);
    assert!(Training::default().follow_create);
    assert_eq!(
        old.sample_model.as_deref(),
        Some(Path::new("comparison.safetensors"))
    );
    Ok(())
}

#[test]
fn selected_local_base_cannot_fall_back_to_stock() -> Result<()> {
    let root = tempdir()?;
    let mut t = dataset(root.path())?;
    let file = root.path().join("local.safetensors");
    t.checkpoint = Some(file.clone());
    let worker = root.path().join("bop-trainer-v2");
    fs::write(&worker, [])?;
    let run = root.path().join("run");
    let error = |settings: &Training, w: &Path| {
        prepare(settings, w, &run)
            .expect_err("job should be refused")
            .to_string()
    };
    assert!(error(&t, &std::env::current_exe()?).contains("v2 trainer"));
    assert!(error(&t, &worker).contains("unavailable"));
    fs::write(&file, b"broken")?;
    assert!(error(&t, &worker).contains("Invalid training checkpoint"));
    fixture(&file, 4, 0x3c00)?;
    assert!(error(&t, &worker).contains("incompatible UNet"));
    t.checkpoint_stamp = Some(CheckpointStamp {
        bytes: fs::metadata(&file)?.len() + 1,
        modified_ms: 0,
    });
    assert!(error(&t, &worker).contains("changed since indexing"));
    assert_eq!(fs::read_dir(&run)?.count(), 0);
    Ok(())
}
