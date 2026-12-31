use super::*;
use anyhow::{Context, Result};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    fs,
    hint::black_box,
    io::Cursor,
    path::Path,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};
use tempfile::tempdir;
use transfer::{Delivery, install_with};

/// This deliberately uses temporary storage. No downloaded model or metadata is
/// committed or redistributed. Provider rankings and access may change.
#[test]
#[ignore = "live Civitai and Civitai.red requests + public 9.5 MB LoRA"]
fn live_civitai_install() -> Result<()> {
    let started = Instant::now();
    let mut all = search("Civitai", "", "All", Kind::Lora, None)?;
    let len = all.len();
    eprintln!(
        "Catalog returned {len} versions after {:?}",
        started.elapsed()
    );
    let red = search("Civitai.red", "", "All", Kind::Lora, None)?;
    let count = red.len();
    merge(&mut all, red);
    eprintln!(
        "Civitai.red {count} versions, merged {} after {:?}",
        all.len(),
        started.elapsed()
    );
    let model = all
        .iter()
        .find(|m| m.sha256 == "d9cf2f88dec53a8dd8c09aba2b1d67963b265ebdf8255660f5bcd7f1c8edba33")
        .context("The public fixture is no longer listed among the first 24 results.")?;
    assert!(model.installable());
    assert!(model.alternates.iter().any(|o| o.source == "Civitai.red"));
    let tmp = tempdir()?;
    let mut bytes = 0;
    let start = Instant::now();
    let local = install(
        model,
        tmp.path(),
        None,
        &AtomicBool::new(false),
        |done, total| {
            assert!(bytes <= done && done <= total);
            bytes = done;
        },
    )?;
    assert_eq!(bytes, 9547795);
    eprintln!("Verified {} bytes in {:?}", bytes, start.elapsed());
    assert_eq!(scan(local.path.as_deref().unwrap())?[0].kind, Kind::Lora);
    Ok(())
}

#[test]
#[ignore = "timing subject to the current host"]
fn search_timing() {
    let models: Vec<_> = (0..10000)
        .map(|i| Model {
            name: format!("Watercolor {i}"),
            family: "SDXL 1.0".into(),
            source: "Civitai".into(),
            creator: format!("Creator {}", i % 11),
            tags: vec!["ink".into(), "storybook".into()],
            version: "v1".into(),
            triggers: vec!["paint".into()],
            ..Model::default()
        })
        .collect();
    let filter = |query: &str| {
        black_box(
            models
                .iter()
                .filter(|m| m.matches(black_box(query)))
                .count(),
        )
    };
    let start = Instant::now();
    assert_eq!(filter("watercolor 9999"), 1);
    eprintln!(
        "10k first search (index build + filter) {:?}",
        start.elapsed()
    );
    let queries = [
        "ink 7",
        "ink",
        "missing",
        "watercolor 9999",
        "paint sdxl 11",
    ];
    let mut timings = Vec::new();
    for i in 0..200 {
        let start = Instant::now();
        filter(queries[i % queries.len()]);
        timings.push(start.elapsed());
    }
    timings.sort();
    eprintln!(
        "10k filter 200 iterations p50 {:?} p95 {:?}",
        timings[99], timings[189]
    );
}

fn weights(key: &str) -> Vec<u8> {
    let mut header = serde_json::to_vec(&json!({
        "__metadata__":{"ss_base_model_version":"sdxl_base_v1-0"},
        key:{"dtype":"F32","data_offsets":[0,4],"shape":[1]}
    }))
    .unwrap();
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(1_f32.to_le_bytes());
    bytes
}

fn fixture(data: &[u8]) -> Model {
    Model {
        source: "Civitai".into(),
        name: "../../untrusted".into(),
        bytes: data.len() as u64,
        kind: Kind::Lora,
        family: "SDXL 1.0".into(),
        sha256: format!("{:x}", Sha256::digest(data)),
        creator: "Artist".into(),
        download: "https://civitai.com/api/download/models/42".into(),
        url: "https://civitai.com/models/9?modelVersionId=42".into(),
        ..Model::default()
    }
}

fn response(body: &[u8], tag: Option<&str>, partial: bool) -> Result<Delivery> {
    Ok(Delivery {
        body: Box::new(Cursor::new(body.to_vec())),
        validator: tag.map(str::to_string),
        partial,
    })
}

#[test]
fn nested_library_deduplicates_only_identical_weights() -> Result<()> {
    let tmp = tempdir()?;
    let path = tmp.path();
    let nested = path.join("Forge/models/Lora");
    fs::create_dir_all(&nested)?;
    let data = weights("lora_unet.foo.lora_up.weight");
    fs::write(path.join("copy.SAFETENSORS"), &data)?;
    fs::write(nested.join("ink.safetensors"), &data)?;
    let mut changed = data.clone();
    *changed.last_mut().unwrap() = 7;
    fs::write(nested.join("other.safetensors"), changed)?;
    fs::write(
        path.join("base.safetensors"),
        weights("model.diffusion_model.weight"),
    )?;
    fs::write(path.join("old.ckpt"), &data)?;
    fs::write(nested.join("unfinished.safetensors"), &data[..80])?;
    fs::write(path.join("hidden.part"), &data)?;
    let mut models = scan(path)?;
    assert_eq!(models.len(), 3);
    assert_eq!(models.iter().filter(|m| m.kind == Kind::Lora).count(), 2);
    assert!(models.iter().all(|m| m.family == "SDXL 1.0"));
    assert!(models.iter().any(|m| m.sha256 == fixture(&data).sha256));
    assert!(
        models
            .iter()
            .any(|m| m.kind == Kind::Checkpoint && m.sha256.is_empty())
    );
    merge(&mut models, scan(path)?);
    assert_eq!(models.len(), 3);
    assert_eq!(fs::read(nested.join("ink.safetensors"))?, data);
    Ok(())
}

#[test]
fn malformed_shape_or_file_size_never_reaches_library() -> Result<()> {
    let tmp = tempdir()?;
    let path = tmp.path().join("bad.safetensors");
    let mut data = weights("lora_unet.foo");
    let pos = data.windows(3).position(|w| w == b"[1]").unwrap();
    data[pos + 1] = b'2';
    fs::write(&path, data)?;
    assert!(scan(&path).is_err());
    fs::write(&path, u64::MAX.to_le_bytes())?;
    assert!(scan(&path).is_err());
    let mut trailing = weights("lora_unet.foo");
    trailing.push(0);
    fs::write(&path, trailing)?;
    assert!(scan(&path).is_err());
    let gguf = tmp.path().join("model.gguf");
    let mut header = b"GGUF".to_vec();
    header.extend(3_u32.to_le_bytes());
    header.extend(1_u64.to_le_bytes());
    header.extend([0; 8]);
    fs::write(&gguf, &header)?;
    assert!(scan(&gguf).is_err());
    header.extend([0; 64]);
    fs::write(&gguf, header)?;
    assert_eq!(scan(&gguf)?[0].kind, Kind::Checkpoint);
    Ok(())
}

#[test]
fn catalog_respects_creator_access_and_source_identity() -> Result<()> {
    let model = fixture(&weights("lora_unet.foo"));
    let mut value = json!({"items":[{
        "type":"LORA","id":9,"name":"Watercolor","creator":{"username":"María"},
        "availability":"Public","allowNoCredit":false,"tags":["ink","soft"],
        "modelVersions":[{"id":42,"name":"v1","baseModel":"SDXL 1.0",
            "availability":"Public","trainedWords":["wash"],
            "files":[{"name":"model.safetensors","type":"Model","metadata":{"format":"SafeTensor"},
                "virusScanResult":"Success","pickleScanResult":"Success","primary":true,
                "hashes":{"SHA256":model.sha256},"sizeKB":model.bytes as f64 /1024.,
                "downloadUrl":model.download}]}]
    }]});
    let mut records = network::parse("Civitai", &value, "All")?;
    assert_eq!(records.len(), 1);
    assert!(records[0].installable());
    assert!(records[0].license.contains("without credit restricted"));
    assert!(records[0].matches("ink maría wash"));
    assert!(records[0].matches("@maría"));
    assert!(!records[0].matches("@ink"));
    assert!(records[0].matches("#ink"));
    assert!(!records[0].matches("#maría"));
    assert_eq!(records[0].bytes, model.bytes);
    assert!(network::parse("Civitai", &value, "SD 1.5")?.is_empty());
    let file = &mut value["items"][0]["modelVersions"][0]["files"][0];
    file["downloadUrl"] = json!("https://civitai.red/api/download/models/42");
    merge(&mut records, network::parse("Civitai.red", &value, "All")?);
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].alternates[0].source, "Civitai.red");
    assert!(records[0].matches("civitai.red"));
    let stored = serde_json::to_vec(&records)?;
    let restored: Vec<Model> = serde_json::from_slice(&stored)?;
    assert_eq!(restored[0].id(), model.sha256);
    assert!(restored[0].matches("civitai.red wash"));
    value["items"][0]["availability"] = json!("Private");
    assert!(!network::parse("Civitai.red", &value, "All")?[0].installable());
    value["items"][0]["availability"] = json!("Public");
    value["items"][0]["modelVersions"][0]["files"][0]["metadata"]["format"] = json!("PickleTensor");
    assert!(!network::parse("Civitai.red", &value, "All")?[0].installable());
    Ok(())
}

#[test]
fn provider_tokens_cannot_go_to_unexpected_hosts_or_paths() -> Result<()> {
    let mut model = fixture(&weights("lora_unet.foo"));
    for endpoint in [
        "http://civitai.com/api/download/models/42",
        "https://civitai.com.example.org/api/download/models/42",
        "https://civitai.red/api/download/models/42",
        "https://civitai.com:444/api/download/models/42",
        "https://civitai.com/api/download/models/42?token=secret",
        "https://civitai.com/api/download/models/../../other",
    ] {
        model.download = endpoint.into();
        assert!(!model.installable(), "{endpoint}");
    }
    model.download = "https://civitai.com/api/download/models/42".into();
    model.sha256 = "../outside".into();
    assert!(!model.installable());
    let query = "art & ink? #1";
    for source in ["Tensor.Art", "TensorHub"] {
        let url = url::Url::parse(&search_url(source, query)?)?;
        assert_eq!(url.query_pairs().next().unwrap().1, query);
        assert_eq!(url.query_pairs().count(), 1);
        assert!(search(source, "", "", Kind::Lora, None).is_err());
    }
    Ok(())
}

#[test]
fn family_warnings_distinguish_unknown_and_related_variants() {
    let model = fixture(&weights("lora_unet.foo"));
    for (family, expected) in [
        ("SDXL 1.0", Some(true)),
        ("SD 1.5", Some(false)),
        ("Illustrious", None),
        ("Unknown", None),
    ] {
        let mut other = model.clone();
        other.family = family.into();
        assert_eq!(model.compatible(&other), expected);
    }
}

fn installed_entries(dir: &Path) -> Vec<PathBuf> {
    fs::read_dir(dir)
        .unwrap()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|s| s == "safetensors"))
        .collect()
}

#[test]
fn interrupted_transfer_resumes_and_publishes_exactly_once() -> Result<()> {
    let data = weights("lora_unet.foo");
    let model = fixture(&data);
    let tmp = tempdir()?;
    let dir = tmp.path();
    let cancel = AtomicBool::new(false);
    let tag = Some("\"version-1\"");
    assert!(
        install_with(
            &model,
            dir,
            &cancel,
            |_, _| {},
            |offset, validator| {
                assert_eq!((offset, validator), (0, None));
                response(&data[..60], tag, false)
            }
        )
        .is_err()
    );
    assert!(installed_entries(dir).is_empty());
    let mut seen = 0;
    let local = install_with(
        &model,
        dir,
        &cancel,
        |done, total| {
            assert!(done >= seen);
            if done == total {
                assert_eq!(installed_entries(dir).len(), 1);
            }
            seen = done;
        },
        |offset, validator| {
            assert_eq!((offset, validator), (60, tag));
            response(&data[60..], tag, true)
        },
    )?;
    assert_eq!(seen, model.bytes);
    assert_eq!(fs::read(local.path.as_ref().unwrap())?, data);
    assert_eq!(fs::read_dir(dir)?.count(), 1);
    let again = install_with(
        &model,
        dir,
        &cancel,
        |_, _| {},
        |_, _| panic!("should not download twice"),
    )?;
    assert_eq!(local.path, again.path);
    let mut catalog = vec![model];
    merge(&mut catalog, vec![local, again]);
    merge(&mut catalog, scan(dir)?);
    assert_eq!(catalog.len(), 1);
    assert_eq!(catalog[0].creator, "Artist");
    assert!(!catalog[0].installable());
    Ok(())
}

#[test]
fn canceled_transfer_without_strong_validator_restarts() -> Result<()> {
    let data = weights("lora_unet.foo");
    let model = fixture(&data);
    let tmp = tempdir()?;
    let dir = tmp.path();
    let cancel = AtomicBool::new(false);
    let result = install_with(
        &model,
        dir,
        &cancel,
        |done, _| {
            if done > 0 {
                cancel.store(true, Ordering::Relaxed);
            }
        },
        |_, _| response(&data[..50], Some("W/\"weak\""), false),
    );
    assert!(result.unwrap_err().to_string().contains("canceled"));
    assert!(installed_entries(dir).is_empty());
    cancel.store(false, Ordering::Relaxed);
    let local = install_with(
        &model,
        dir,
        &cancel,
        |_, _| {},
        |offset, validator| {
            assert_eq!((offset, validator), (0, None));
            response(&data, None, false)
        },
    )?;
    assert_eq!(fs::read(local.path.unwrap())?, data);
    Ok(())
}

#[test]
fn wrong_digest_shape_or_type_remains_uninstalled() -> Result<()> {
    let data = weights("lora_unet.foo");
    let tmp = tempdir()?;
    let dir = tmp.path();
    let cancel = AtomicBool::new(false);
    let model = fixture(&data);
    let mut bad = data.clone();
    *bad.last_mut().unwrap() = 3;
    let err = install_with(
        &model,
        dir,
        &cancel,
        |done, total| assert_ne!(done, total),
        |_, _| response(&bad, None, false),
    )
    .unwrap_err();
    assert!(err.to_string().contains("SHA-256"));
    for payload in [&[0; 120][..], &weights("model.diffusion_model.foo")] {
        assert!(
            install_with(
                &fixture(payload),
                dir,
                &cancel,
                |_, _| {},
                |_, _| response(payload, None, false)
            )
            .is_err()
        );
    }
    assert!(installed_entries(dir).is_empty());
    Ok(())
}

#[test]
fn replacement_never_inherits_an_install_digest() -> Result<()> {
    let data = weights("lora_unet.foo");
    let model = fixture(&data);
    let tmp = tempdir()?;
    let dir = tmp.path();
    let cancel = AtomicBool::new(false);
    let installed = install_with(
        &model,
        dir,
        &cancel,
        |_, _| {},
        |_, _| response(&data, None, false),
    )?;
    let path = installed.path.clone().unwrap();
    let other = weights("model.diffusion_model.other_weights");
    fs::write(&path, &other)?;
    let mut catalog = vec![installed];
    merge(&mut catalog, scan(dir)?);
    assert_eq!(catalog.len(), 2);
    assert!(catalog[0].path.is_none());
    assert!(catalog[1].sha256.is_empty());
    assert_eq!(catalog[1].kind, Kind::Checkpoint);
    assert!(
        install_with(
            &model,
            dir,
            &cancel,
            |_, _| {},
            |_, _| panic!("file exists")
        )
        .is_err()
    );
    assert_eq!(fs::read(path)?, other);
    Ok(())
}

#[cfg(unix)]
#[test]
fn reject_a_dangling_staging_link() -> Result<()> {
    let data = weights("lora_unet.foo");
    let model = fixture(&data);
    let tmp = tempdir()?;
    let dir = tmp.path();
    let outside = dir.join("not-a-model");
    std::os::unix::fs::symlink(&outside, dir.join(format!(".bns-{}.part", model.sha256)))?;
    let cancel = AtomicBool::new(false);
    assert!(
        install_with(
            &model,
            dir,
            &cancel,
            |_, _| {},
            |_, _| panic!("cannot open staging file")
        )
        .is_err()
    );
    assert!(!outside.exists());
    Ok(())
}
