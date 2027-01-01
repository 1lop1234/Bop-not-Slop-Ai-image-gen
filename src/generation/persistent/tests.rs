use super::*;

#[test]
fn rejects_invalid_replies_and_unexpected_libraries() -> Result<()> {
    for line in [
        "rgb 3 bad\nabc",
        "rgb 67108864 x\n",
        "rgb 3 sha\na",
        "bogus\n",
        "step 5",
        "preview 0 5\n",
        "preview 1025 1\n",
        "preview 1 2\nabc",
    ] {
        let (tx, rx) = mpsc::sync_channel(1);
        assert!(replies(line.as_bytes(), tx).is_err());
        assert!(rx.try_recv().is_err());
    }
    let (tx, rx) = mpsc::sync_channel(3);
    let s = format!(
        "preview 1 1\nxyzstep 1 1\nrgb 3 {:x}\nabc",
        Sha256::digest(b"abc")
    );
    assert!(replies(s.as_bytes(), tx).is_err()); // EOF after both replies.
    assert!(matches!(rx.recv()?, Reply::Preview(frame) if frame.as_raw() == b"xyz"));
    assert!(matches!(rx.recv()?, Reply::Step(1, 1)));
    assert!(matches!(rx.recv()?,Reply::Pixels(b) if b==b"abc"));
    let dir = tempfile::tempdir()?;
    fs::write(dir.path().join("injected.dll"), b"test")?;
    assert!(check_libraries(dir.path()).is_err());
    Ok(())
}

#[test]
fn identity_changes_when_model_replaced() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let model = dir.path().join("model.gguf");
    fs::write(&model, b"old")?;
    let old = Identity::read(&model)?;
    assert_eq!(Identity::read(&model)?, old);
    let second = dir.path().join("second.gguf");
    fs::write(&second, b"updated")?;
    fs::rename(&second, &model)?;
    assert_ne!(Identity::read(&model)?, old);
    Ok(())
}

#[test]
#[ignore = "Provide BNO_STUDIO (desktop executable), BOP_SD_CLI (managed CPU install) and BOP_SDXS"]
fn warm_worker_matches_cli_and_cancels() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let exe = PathBuf::from(std::env::var("BOP_SD_CLI")?);
    let engines = exe
        .parent()
        .and_then(Path::parent)
        .context("Missing engine directory")?;
    let mut g = Generation {
        model: PathBuf::from(std::env::var("BOP_SDXS")?),
        prompt: "winter sunrise".into(),
        negative: "cloudy".into(),
        width: 256,
        height: 256,
        cfg: 1.,
        threads: 2,
        steps: 1,
        ..Default::default()
    };
    let cancel = AtomicBool::new(false);
    let mut pid = None;
    for i in 0..2 {
        g.steps = if i == 0 { 3 } else { 1 };
        let warm = dir.path().join(format!("warm-{i}.png"));
        let cold = dir.path().join(format!("cold-{i}.png"));
        let prepared = g.prepare(&exe, &warm)?;
        let start = Instant::now();
        let draft = StepPreviews::default();
        let mut received = 0;
        ensure!(
            try_render_preview(
                &g,
                &exe,
                engines,
                &prepared,
                &cancel,
                &mut |_, _| {
                    if let Some(image) = draft.take() {
                        assert_eq!(image.dimensions(), (32, 32));
                        received += 1;
                    }
                },
                (i == 0).then_some(&draft)
            )?,
            "CLI fallback instead of warm renderer"
        );
        assert_eq!(received, if i == 0 { 3 } else { 0 });
        prepared.finish()?;
        let elapsed = start.elapsed();
        let current = WORKER.lock().unwrap().as_ref().unwrap().child.id();
        if let Some(previous) = pid.replace(current) {
            assert_eq!(previous, current);
        }
        let mut cli = g.prepare(&exe, &cold)?;
        let start = Instant::now();
        ensure!(
            crate::runtime::hidden(&mut cli.command)
                .stderr(Stdio::null())
                .stdout(Stdio::null())
                .status()?
                .success(),
            "CLI failed"
        );
        cli.finish()?;
        eprintln!("Pass {i}: worker {elapsed:?}, CLI {:?}", start.elapsed());
        ensure!(
            image::open(warm)?.to_rgb8() == image::open(cold)?.to_rgb8(),
            "Worker and CLI pixels differ"
        );
        g.negative.clear();
        g.prompt = "galactic forest nebula".into();
        g.seed = 56;
    }
    g.steps = 5;
    let canceled = dir.path().join("canceled.png");
    let prepared = g.prepare(&exe, &canceled)?;
    let result = try_render(&g, &exe, engines, &prepared, &cancel, &mut |_, _| {
        cancel.store(true, Ordering::Relaxed)
    });
    assert!(result.is_err());
    assert!(WORKER.lock().unwrap().is_none());
    assert!(!canceled.exists());
    Ok(())
}
