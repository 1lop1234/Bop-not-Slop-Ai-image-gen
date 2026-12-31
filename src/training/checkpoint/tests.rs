use super::*;

#[test]
#[ignore = "requires BNO_LAYOUTS with cached SafeTensors header JSON from the reference checkpoints"]
fn published_layouts() -> Result<()> {
    let folder = PathBuf::from(std::env::var("BNO_LAYOUTS")?);
    for (label, family) in [("anim", "sdxl"), ("v15", "sd15")] {
        let header: Metadata =
            serde_json::from_reader(File::open(folder.join(format!("{label}.json")))?)?;
        let plan = Layout::plan(&header, family).with_context(|| format!("{label} layout"))?;
        for (part, cmp) in [
            ("vae", &plan.vae),
            ("text_encoder", &plan.clip),
            ("text_encoder_2", &plan.second),
            ("unet", &plan.unet),
        ] {
            if cmp.is_empty() {
                continue;
            }
            let reference: Metadata =
                serde_json::from_reader(File::open(folder.join(format!("{family}-{part}.json")))?)?;
            for (k, v) in cmp {
                assert_eq!(
                    v.info.shape,
                    reference.info(k).context("Unknown tensor")?.shape,
                    "{k}"
                );
            }
            assert_eq!(
                cmp.len(),
                reference.tensors().len()
                    - usize::from(
                        reference
                            .info("text_model.embeddings.position_ids")
                            .is_some()
                    )
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "BNO_SINGLE_FILE and BNO_TOKENIZER require local SD 1.5 weights and a pinned CLIP tokenizer, plus 2.2 GB temporary space"]
fn real_sd15_component_bytes() -> Result<()> {
    let root = tempfile::tempdir()?;
    let clip=root.path().join("training-base/models--openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41");
    fs::create_dir_all(&clip)?;
    fs::copy(std::env::var("BNO_TOKENIZER")?, clip.join("tokenizer.json"))?;
    let path = PathBuf::from(std::env::var("BNO_SINGLE_FILE")?);
    let t = Training {
        checkpoint: Some(path.clone()),
        base: "sd15".into(),
        follow_create: false,
        ..Training::default()
    };
    let dir = root.path().join("runs/1");
    fs::create_dir_all(&dir)?;
    let mut command = Command::new("bop-trainer-v2");
    let cache = prepare(
        &t,
        &dir,
        &mut command,
        &AtomicBool::new(false),
        &mut |_, _| {},
    )?
    .unwrap();
    let cache_path = cache.path().to_owned();
    assert!(
        command
            .get_envs()
            .any(|(k, v)| k == "PLAKAT_CACHE_DIR" && v == Some(cache_path.as_os_str()))
    );
    let repo = cache
        .path()
        .join("models--stable-diffusion-v1-5--stable-diffusion-v1-5");
    let snap = repo
        .join("snapshots")
        .join(fs::read_to_string(repo.join("refs/main"))?);
    assert!(snap.join("tokenizer/tokenizer.json").is_file());
    let mut source = File::open(path)?;
    let size = source.metadata()?.len();
    let meta = crate::catalog::tensor_header(&mut source, size)?;
    let start = size - meta.data_len() as u64;
    let plan = Layout::plan(&meta, "sd15")?;
    let mut left = vec![0u8; 1 << 20];
    let mut right = left.clone();
    let mut count = 0;
    for (part, file) in [
        (&plan.unet, "unet/diffusion_pytorch_model.fp16.safetensors"),
        (&plan.vae, "vae/diffusion_pytorch_model.fp16.safetensors"),
        (&plan.clip, "text_encoder/model.fp16.safetensors"),
    ] {
        let mut dest = File::open(snap.join(file))?;
        let len = dest.metadata()?.len();
        let components = crate::catalog::tensor_header(&mut dest, len)?;
        for (name, slice) in part {
            let tensor = components.info(name).context("Missing mapped tensor")?;
            assert_eq!(slice.info.dtype, tensor.dtype);
            assert_eq!(slice.info.shape, tensor.shape);
            let (a, b) = slice.info.data_offsets;
            let mut remaining = b - a;
            source.seek(std::io::SeekFrom::Start(start + a as u64))?;
            dest.seek(std::io::SeekFrom::Start(
                len - components.data_len() as u64 + tensor.data_offsets.0 as u64,
            ))?;
            while remaining > 0 {
                let n = left.len().min(remaining);
                source.read_exact(&mut left[..n])?;
                dest.read_exact(&mut right[..n])?;
                ensure!(
                    left[..n] == right[..n],
                    "Tensor contents changed for {name}"
                );
                remaining -= n;
            }
            count += 1;
        }
    }
    assert_eq!(count, 1130);
    eprintln!(
        "Verified {count} tensor payloads, saved SHA-256 {}",
        fs::read_to_string(dir.join(MARKER))?
    );
    drop(cache);
    assert!(!cache_path.exists());
    Ok(())
}

#[cfg(unix)]
#[test]
#[ignore = "requires BNO_LAYOUTS with anim.json and bigg.json, BNO_TOKENIZER for CLIP-L, sparse files and 7 GB scratch space"]
fn synthetic_sdxl_snapshot() -> Result<()> {
    use std::io::SeekFrom;
    let folder = PathBuf::from(std::env::var("BNO_LAYOUTS")?);
    let root = tempfile::tempdir()?;
    for (repo, source) in [
        (
            "openai--clip-vit-large-patch14/snapshots/32bd64288804d66eefd0ccbe215aa642df71cc41",
            PathBuf::from(std::env::var("BNO_TOKENIZER")?),
        ),
        (
            "laion--CLIP-ViT-bigG-14-laion2B-39B-b160k/snapshots/743c27bd53dfe508a0ade0f50698f99b39d03bec",
            folder.join("bigg.json"),
        ),
    ] {
        let dest = root.path().join(format!("training-base/models--{repo}"));
        fs::create_dir_all(&dest)?;
        fs::copy(source, dest.join("tokenizer.json"))?;
    }
    let header = fs::read(folder.join("anim.json"))?;
    let meta: Metadata = serde_json::from_slice(&header)?;
    let mut source = tempfile::Builder::new()
        .suffix(".safetensors")
        .tempfile_in(&folder)?;
    source.write_all(&(header.len() as u64).to_le_bytes())?;
    source.write_all(&header)?;
    let start = 8 + header.len() as u64;
    source.as_file().set_len(start + meta.data_len() as u64)?;
    // Use distinct sentinel words in the combined attention tensor and one
    // off-diagonal projection entry. All other payloads are sparse zeros.
    let layer = "conditioner.embedders.1.model.";
    let qkv = meta
        .info(&format!(
            "{layer}transformer.resblocks.0.attn.in_proj_weight"
        ))
        .unwrap();
    let projection = meta.info(&format!("{layer}text_projection")).unwrap();
    for (offset, tag) in [
        (qkv.data_offsets.0, 1u16),
        (qkv.data_offsets.0 + 1280 * 1280 * 2, 2),
        (qkv.data_offsets.0 + 1280 * 1280 * 4, 3),
        (projection.data_offsets.0 + 2, 4),
    ] {
        source.seek(SeekFrom::Start(start + offset as u64))?;
        source.write_all(&tag.to_le_bytes())?;
    }
    source.flush()?;
    let t = Training {
        checkpoint: Some(source.path().to_owned()),
        base: "sdxl".into(),
        follow_create: false,
        ..Training::default()
    };
    let dir = root.path().join("runs/1");
    fs::create_dir_all(&dir)?;
    let mut command = Command::new("bop-trainer-v2");
    let cache = prepare(
        &t,
        &dir,
        &mut command,
        &AtomicBool::new(false),
        &mut |_, _| {},
    )?
    .unwrap();
    let cache_path = cache.path().to_owned();
    let snap = cache_path.join("models--stabilityai--stable-diffusion-xl-base-1.0/snapshots/local");
    for folder in ["tokenizer", "tokenizer_2"] {
        assert!(snap.join(folder).join("tokenizer.json").is_file());
    }
    let vae = snap.join("vae/diffusion_pytorch_model.fp16.safetensors");
    let alias = cache_path.join("models--madebyollin--sdxl-vae-fp16-fix/snapshots/local/diffusion_pytorch_model.safetensors");
    assert_eq!(fs::metadata(vae)?.len(), fs::metadata(alias)?.len());
    let mut file = File::open(snap.join("text_encoder_2/model.fp16.safetensors"))?;
    let len = file.metadata()?.len();
    let staged = crate::catalog::tensor_header(&mut file, len)?;
    let data = len - staged.data_len() as u64;
    for (name, offset, tag) in [
        (
            "text_model.encoder.layers.0.self_attn.q_proj.weight",
            0,
            1u16,
        ),
        ("text_model.encoder.layers.0.self_attn.k_proj.weight", 0, 2),
        ("text_model.encoder.layers.0.self_attn.v_proj.weight", 0, 3),
        ("text_projection.weight", 1280 * 2, 4),
        ("text_projection.weight", 2, 0),
    ] {
        let index = staged.info(name).unwrap().data_offsets.0 + offset;
        file.seek(SeekFrom::Start(data + index as u64))?;
        let mut word = [0; 2];
        file.read_exact(&mut word)?;
        assert_eq!(u16::from_le_bytes(word), tag, "{name}");
    }
    drop(file);
    drop(cache);
    assert!(!cache_path.exists());
    Ok(())
}

#[test]
fn component_offsets_are_rebased_and_hash_covers_skipped_bytes() -> Result<()> {
    use safetensors::tensor::TensorInfo;
    let root = tempfile::tempdir()?;
    let slice = |start| layout::Slice {
        info: TensorInfo {
            dtype: Dtype::F16,
            shape: vec![1],
            data_offsets: (start, start + 2),
        },
        transpose: false,
    };
    let a = Component::from([("first".into(), slice(8)), ("second".into(), slice(0))]);
    let b = Component::from([("other".into(), slice(4))]);
    let mut source = tempfile::tempfile()?;
    let bytes = b"HEADERab..cd..ef!!";
    source.write_all(bytes)?;
    let outputs = [(&a, root.path().join("a")), (&b, root.path().join("b"))];
    let mut progress = Vec::new();
    let sha = split(
        &mut source,
        bytes.len() as u64,
        6,
        &outputs,
        &AtomicBool::new(false),
        &mut |done, total| progress.push((done, total)),
    )?;
    assert_eq!(progress[0], (0, bytes.len() as u64));
    assert_eq!(
        progress.last(),
        Some(&(bytes.len() as u64, bytes.len() as u64))
    );
    assert!(progress.windows(2).all(|w| w[0].0 <= w[1].0));
    assert_eq!(sha, format!("{:x}", Sha256::digest(bytes)));
    for (i, key, expected) in [
        (0, "first", b"ef"),
        (0, "second", b"ab"),
        (1, "other", b"cd"),
    ] {
        let data = fs::read(&outputs[i].1)?;
        let tensors = safetensors::SafeTensors::deserialize(&data)?;
        assert_eq!(tensors.tensor(key)?.data(), expected);
    }
    let cancel = AtomicBool::new(true);
    let err = split(
        &mut source,
        bytes.len() as u64,
        6,
        &[(&a, root.path().join("cancel"))],
        &cancel,
        &mut |_, _| {},
    )
    .unwrap_err();
    assert_eq!(err.to_string(), "Canceled");
    Ok(())
}

#[test]
fn projection_transpose_keeps_each_number_intact() -> Result<()> {
    assert_eq!(
        transpose(&[1, 2, 3, 4, 5, 6, 7, 8], 2)?,
        [1, 2, 5, 6, 3, 4, 7, 8]
    );
    assert!(transpose(&[1, 2, 3], 2).is_err());
    Ok(())
}

#[test]
fn resume_recognizes_legacy_runs_and_rejects_a_changed_base() -> Result<()> {
    let root = tempfile::tempdir()?;
    let path = root.path().join("style-sdxl-step10.safetensors");
    let resume = Some(path.as_path());
    check_resume(resume, "standard:sdxl")?;
    fs::write(root.path().join(MARKER), "standard:sdxl")?;
    check_resume(resume, "standard:sdxl")?;
    assert!(check_resume(resume, "standard:sd15").is_err());
    assert!(check_resume(resume, "local-digest").is_err());
    fs::write(root.path().join(MARKER), "local-digest")?;
    check_resume(resume, "local-digest")?;
    assert!(check_resume(resume, "different-digest").is_err());
    assert!(check_resume(resume, "standard:sdxl").is_err());
    Ok(())
}
