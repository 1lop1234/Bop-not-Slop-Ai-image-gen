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
    let (mut models, warnings) = scan_report(path)?;
    assert!(warnings[0].contains("Skipped 1"));
    assert!(warnings[1].contains("unfinished.safetensors"));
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
        assert!(super::tensor::supports(source));
    }
    Ok(())
}

#[test]
fn family_warnings_distinguish_unknown_and_related_variants() {
    let model = fixture(&weights("lora_unet.foo"));
    for (family, expected) in [
        ("SDXL 1.0", Some(true)),
        ("SDXL", Some(true)),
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

#[test]
#[ignore = "Read four public popularity feeds and fetch one safe preview per source"]
fn live_popular_feeds() -> Result<()> {
    let mut errors = Vec::new();
    for source in SOURCES {
        let result = (|| -> Result<()> {
            let started = Instant::now();
            let items = popular(source, "All", Kind::Other, None)?;
            let elapsed = started.elapsed();
            let eligible = items.iter().filter(|m| m.installable()).count();
            let covered = items.iter().filter(|m| !m.preview.is_empty()).count();
            eprintln!(
                "{source} in {elapsed:?}: {} items, {covered} covers, {eligible} direct installs",
                items.len()
            );
            assert!(!items.is_empty());
            assert!(
                items
                    .iter()
                    .all(|m| valid_model_url(source, &m.url) && m.source == source)
            );
            assert!(items.iter().any(|m| m.likes > 0 || m.downloads > 0));
            assert_eq!(eligible == 0, super::tensor::supports(source));
            let first = items
                .iter()
                .find(|m| !m.preview.is_empty())
                .context("No safe previews.")?;
            let image = preview(first)?;
            eprintln!("{source} cover {} bytes", image.len());
            Ok(())
        })();
        if let Err(e) = result {
            errors.push(format!("{source} {e:#}"));
        }
    }
    anyhow::ensure!(errors.is_empty(), "{errors:?}");
    Ok(())
}

#[test]
#[ignore = "Read exact public Tensor version metadata without requesting weights"]
fn live_tensor_details() -> Result<()> {
    for (source, version, kind, bytes) in [
        (
            "Tensor.Art",
            "1015578945501842388",
            Kind::Checkpoint,
            13_141_730_784,
        ),
        ("TensorHub", "957758437905671742", Kind::Lora, 170_128_256),
    ] {
        let model = Model {
            url: format!("https://{}/models/{version}", super::tensor::host(source)?),
            source: source.to_owned(),
            kind,
            ..Model::default()
        };
        let hashes = super::tensor::details(&model, bytes)?;
        assert!(hashes.iter().all(|h| h.len() == 64));
        eprintln!(
            "{source} confirmed {} verified files of {bytes} bytes",
            hashes.len()
        );
    }
    Ok(())
}

#[test]
fn cached_links_keep_provider_identity_and_discard_credentials() {
    let tensor = "https://tensor.art/models/1234";
    let civitai = "https://civitai.red/models/42?modelVersionId=57";
    assert!(valid_model_url("Tensor.Art", tensor));
    assert!(valid_model_url("Civitai.red", civitai));
    for (source, value) in [
        ("Civitai", civitai),
        ("TensorHub", tensor),
        ("Tensor.Art", "https://tensor.art/models/13?token=secret"),
        ("Tensor.Art", "https://tensor.art@someone.invalid/models/13"),
        ("Civitai", "http://civitai.com/models/13"),
        ("Civitai", "https://civitai.com/other/../models/13"),
        (
            "Civitai",
            "https://civitai.com/models/13?modelVersionId=12&token=secret",
        ),
        ("TensorHub", "https://tensorhub.art/models/anything"),
        ("Civitai.red", "https://civitai.red/models/12#other"),
        ("Local", "https://civitai.com/models/12"),
    ] {
        assert!(!valid_model_url(source, value));
    }
    let cover = "https://image.tensorartassets.com/model_showcase/1/test.png";
    assert!(valid_preview_url("TensorHub", cover));
    assert!(!valid_preview_url("Civitai", cover));
    assert!(!valid_preview_url(
        "Tensor.Art",
        &format!("{cover}?signed=secret")
    ));
    assert!(!valid_preview_url(
        "Tensor.Art",
        "https://image.tensorartassets.com/avatar/1/test.jpg"
    ));
    assert!(!valid_preview_url(
        "Tensor.Art",
        "https://image.tensorartassets.com/model_showcase/1/test.mp4"
    ));
}

#[test]
fn popular_cards_keep_provider_order_and_prefer_a_usable_version() {
    let mut old = fixture(&weights("lora_unet.foo"));
    let mut first = old.clone();
    first.url = "https://civitai.com/models/9?modelVersionId=63".into();
    first.download.clear();
    first.preview = "https://image.civitai.com/cards/1.jpeg".into();
    let mut third = old.clone();
    third.url = "https://civitai.com/models/42?modelVersionId=32".into();
    let mut optimal = old.clone();
    optimal.preview = "https://image.civitai.com/cards/2.jpeg".into();
    old.url = "https://civitai.com/models/9?modelVersionId=11".into();
    let cards = network::representatives(vec![first, old, optimal.clone(), third.clone()]);
    assert_eq!(cards.len(), 2);
    assert_eq!(cards[0].url, optimal.url);
    assert_eq!(cards[1].url, third.url);
}

#[test]
fn attachment_checks_file_size_type_and_digest_before_linking() -> Result<()> {
    let dir = tempdir()?;
    let data = weights("lora_unet.matched");
    let path = dir.path().join("chosen.safetensors");
    fs::write(&path, &data)?;
    let mut listing = fixture(&data);
    let attached = attach_file(&listing, &path)?;
    assert_eq!(attached.path, Some(path.canonicalize()?));
    assert_eq!(attached.id(), listing.id());
    assert!(attached.modified_ms.is_some());
    assert_eq!(listing.path, None);
    let mut entries = scan(&path)?;
    merge(&mut entries, vec![listing.clone()]);
    merge(&mut entries, vec![attached.clone()]);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].id(), listing.id());
    assert_eq!(entries[0].path, attached.path);
    listing.kind = Kind::Checkpoint;
    assert!(attach_file(&listing, &path).is_err());
    listing.kind = Kind::Lora;
    listing.bytes += 1;
    assert!(attach_file(&listing, &path).is_err());
    listing.bytes -= 1;
    listing.sha256 = "0".repeat(64);
    assert!(attach_file(&listing, &path).is_err());
    listing.sha256.clear();
    assert!(attach_file(&listing, &path).is_err());
    assert_eq!(fs::read(path)?, data);
    Ok(())
}

#[test]
fn tensor_listing_preserves_verified_attachment_and_existing_attribution() -> Result<()> {
    let dir = tempdir()?;
    let file = dir.path().join("existing.safetensors");
    let bytes = weights("lora_unet.matched");
    fs::write(&file, &bytes)?;
    let original = fixture(&bytes);
    let mut listing = Model {
        source: "TensorHub".into(),
        url: "https://tensorhub.art/models/234".into(),
        kind: Kind::Lora,
        ..Default::default()
    };
    let mut all = scan(&file)?;
    merge(&mut all, vec![original.clone(), listing.clone()]);
    assert_eq!(all.len(), 3);
    let mut attached = attach_file(&original, &file)?;
    attached.source = listing.source.clone();
    attached.url = listing.url.clone();
    attached.download.clear();
    merge(&mut all, vec![attached.clone()]);
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].id(), listing.url);
    assert_eq!(all[0].alternates[0].url, original.url);
    listing.likes = 23;
    merge(&mut all, vec![listing.clone(), original.clone()]);
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].path, attached.path);
    assert_eq!(all[0].modified_ms, attached.modified_ms);
    assert_eq!(all[0].bytes, original.bytes);
    assert_eq!(all[0].sha256, original.sha256);
    assert_eq!(all[0].likes, 23);
    assert_eq!(all[0].alternates.len(), 1);
    listing.kind = Kind::Checkpoint;
    merge(&mut all, vec![listing]);
    assert_eq!(all[0].kind, Kind::Lora);
    fs::write(&file, weights("model.diffusion_model.much_longer_name"))?;
    merge(&mut all, scan(&file)?);
    assert_eq!(all.len(), 2);
    assert!(all[0].path.is_none());
    assert!(all[0].sha256.is_empty());
    assert_eq!(all[1].kind, Kind::Checkpoint);
    assert_eq!(all[1].source, "Local");
    Ok(())
}

#[test]
fn explicit_source_uses_exact_alternate_permissions_and_refreshes_by_url() -> Result<()> {
    let main = fixture(&weights("lora_unet.foo"));
    let mut red = main.clone();
    red.source = "Civitai.red".into();
    red.creator = "Red creator".into();
    red.tags = vec!["Style".into()];
    red.triggers = vec!["fire".into()];
    red.url = "https://civitai.red/models/91?modelVersionId=425".into();
    red.preview = "https://image.civitai.red/cards/425.jpeg".into();
    red.download = "https://civitai.red/api/download/models/425".into();
    red.likes = 25;
    red.downloads = 107;
    red.bytes += 1;
    let mut all = vec![main.clone()];
    merge(&mut all, vec![red.clone()]);
    let view = all[0].for_source("Civitai.red");
    assert!(view.installable());
    assert_eq!(view.id(), all[0].id());
    assert_eq!(view.creator, red.creator);
    assert_eq!(view.tags, red.tags);
    assert_eq!(view.triggers, red.triggers);
    assert_eq!(view.preview, red.preview);
    assert_eq!(view.download, red.download);
    assert_eq!(
        (view.bytes, view.likes, view.downloads),
        (red.bytes, 25, 107)
    );
    assert_eq!(view.for_source("Civitai").download, main.download);
    assert_eq!(view.alternates[0].url, main.url);
    assert_eq!(
        network::download_url(&view)?.host_str(),
        Some("civitai.red")
    );
    let mut saved = serde_json::to_value(&all[0])?;
    saved["alternates"][0] = json!({"source":"Civitai.red","url":red.url,"version":"old"});
    let legacy: Model = serde_json::from_value(saved)?;
    let old = legacy.for_source("Civitai.red");
    assert!(!old.installable() && old.preview.is_empty() && old.download.is_empty());
    red.download.clear();
    red.license = "Unavailable".into();
    red.likes = 120;
    red.tags = vec!["Ink".into()];
    merge(&mut all, vec![red.clone()]);
    assert_eq!(all[0].alternates.len(), 1);
    let updated = all[0].for_source("Civitai.red");
    assert!(!updated.installable());
    assert_eq!(updated.likes, 120);
    assert_eq!(updated.tags, red.tags);
    assert_eq!(updated.license, red.license);
    assert!(all[0].installable());
    red.download = main.download.clone();
    merge(&mut all, vec![red]);
    assert!(!all[0].for_source("Civitai.red").installable());
    let mut installed = view;
    installed.path = Some("verified.safetensors".into());
    installed.modified_ms = Some(45);
    merge(&mut all, vec![installed.clone()]);
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].source, "Civitai.red");
    let switched = all[0].for_source("Civitai");
    assert_eq!(switched.path, installed.path);
    assert_eq!(switched.bytes, installed.bytes);
    assert_eq!(switched.modified_ms, installed.modified_ms);
    assert!(!switched.installable());
    Ok(())
}

#[test]
fn combined_search_encodes_provider_terms_and_bounds_remote_fanout() -> Result<()> {
    let terms = Refinements {
        creator: "Ace & Co".into(),
        tags: vec!["line art".into(), "ink".into()],
        any: false,
    };
    assert_eq!(terms.seeds("fox"), ["line art"]);
    let url = network::catalog_url(
        "Civitai.red",
        "fox",
        "SD 1.5",
        Kind::Lora,
        false,
        (&terms.creator, terms.seeds("fox")[0]),
    )?;
    assert_eq!(url.host_str(), Some("civitai.red"));
    let p: std::collections::HashMap<_, _> = url.query_pairs().collect();
    for (name, value) in [
        ("query", "fox"),
        ("username", "Ace & Co"),
        ("tag", "line art"),
        ("baseModels", "SD 1.5"),
        ("types", "LORA"),
        ("nsfw", "false"),
    ] {
        assert_eq!(p[name], value);
    }
    let mut any = Refinements { any: true, ..terms };
    assert_eq!(any.seeds(""), ["line art", "ink"]);
    assert_eq!(any.seeds("#ink"), [""]);
    any.tags.extend(["3".into(), "4".into(), "5".into()]);
    assert_eq!(any.seeds(""), [""]);
    let url = network::catalog_url(
        "Civitai",
        "@other",
        "All",
        Kind::Other,
        false,
        (&any.creator, "night"),
    )?;
    assert_eq!(
        url.query_pairs()
            .filter(|(k, _)| k == "username")
            .map(|(_, v)| v)
            .collect::<Vec<_>>(),
        ["other"]
    );
    Ok(())
}

#[test]
fn catalog_chips_use_explicit_metadata_without_exposing_training_tags() -> Result<()> {
    let mut header = serde_json::to_vec(&json!({
        "__metadata__":{
            "modelspec.author":"  Atelier  ",
            "modelspec.tags":"[\"Ink\", \" ink \", \"夜\", \"\"]",
            "modelspec.trigger_phrase":"alpha, beta; alpha",
            "ss_tag_frequency":"{\"private\":{\"caption\":20}}"
        },
        "lora_unet.foo":{"dtype":"F32","data_offsets":[0,4],"shape":[1]}
    }))?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend(1_f32.to_le_bytes());
    let dir = tempdir()?;
    let path = dir.path().join("foo.safetensors");
    fs::write(&path, bytes)?;
    let item = &scan(&path)?[0];
    assert_eq!(item.creator, "Atelier");
    assert_eq!(item.tags, ["Ink", "夜"]);
    assert_eq!(item.triggers, ["alpha", "beta"]);
    assert!(item.matches("#ink") && item.matches("@atelier"));
    assert!(!item.matches("caption"));
    Ok(())
}

#[test]
fn family_hints_include_kohya_and_peft_adapters() -> Result<()> {
    let dir = tempdir()?;
    for (index, (key, size, metadata, expected)) in [
        ("unet.block.attn2.to_v.lora_A.weight", 2048, "", "SDXL 1.0"),
        ("unet.block.attn2.to_k.lora_A.weight", 768, "", "SD 1.5"),
        (
            "lora_unet_block_attn2_to_v.lora_down.weight",
            1024,
            "",
            "SD 2.1",
        ),
        (
            "lora_unet.foo.lora_up.weight",
            1,
            "sd_xl_base_1.0",
            "SDXL 1.0",
        ),
        ("lora_unet.foo.lora_up.weight", 1, "noobai-xl", "NoobAI"),
        ("lora_unet.foo.lora_up.weight", 1, "Ponytail", "Unknown"),
    ]
    .into_iter()
    .enumerate()
    {
        let header = serde_json::to_vec(&json!({
            "__metadata__":{"ss_base_model_version":metadata},
            key: {"dtype":"F32","shape":[1,size],"data_offsets":[0,4*size]}
        }))?;
        let mut data = (header.len() as u64).to_le_bytes().to_vec();
        data.extend(header);
        data.resize(data.len() + 4 * size, 0);
        let path = dir.path().join(format!("sample-{index}.safetensors"));
        fs::write(&path, data)?;
        let parsed = scan(&path)?;
        assert_eq!(parsed[0].kind, Kind::Lora);
        assert_eq!(parsed[0].family, expected);
    }
    Ok(())
}

#[test]
fn downloads_show_readable_versions_and_distinguish_identical_titles() -> Result<()> {
    let tmp = tempdir()?;
    let cancel = AtomicBool::new(false);
    let mut paths = Vec::new();
    for key in ["lora_unet.ink", "lora_unet.pen"] {
        let data = weights(key);
        let mut model = fixture(&data);
        model.name = "水彩 / Ink".into();
        model.version = "v2.0:XL".into();
        let installed = install_with(
            &model,
            tmp.path(),
            &cancel,
            |_, _| {},
            |_, _| response(&data, None, false),
        )?;
        let path = installed.path.unwrap();
        let expected = format!("水彩 Ink - v2.0 XL [{}].safetensors", &model.sha256[..12]);
        assert_eq!(path.file_name().unwrap().to_str(), Some(expected.as_str()));
        assert_eq!(fs::read(&path)?, data);
        paths.push(path.clone());
        model.name = "Updated listing".into();
        model.version = "Another name".into();
        let same = install_with(
            &model,
            tmp.path(),
            &cancel,
            |_, _| {},
            |_, _| panic!("duplicate download"),
        )?;
        assert_eq!(same.path, Some(path));
    }
    assert_ne!(paths[0], paths[1]);
    assert_eq!(installed_entries(tmp.path()).len(), 2);
    Ok(())
}

#[test]
fn unsafe_or_oversized_labels_stay_inside_the_download_folder() -> Result<()> {
    let data = weights("lora_unet.foo");
    let cancel = AtomicBool::new(false);
    for (name, prefix) in [
        ("../../CON.backup".to_owned(), "_CON.backup"),
        ("..\\LPT¹.data".into(), "_LPT¹.data"),
        (" ... | / <> ? *. ".into(), "LoRA"),
        ("文".repeat(300), "文"),
    ] {
        let tmp = tempdir()?;
        let mut model = fixture(&data);
        model.name = name;
        model.version = "../v2:*?\u{202e}<>".repeat(100);
        let installed = install_with(
            &model,
            tmp.path(),
            &cancel,
            |_, _| {},
            |_, _| response(&data, None, false),
        )?;
        let path = installed.path.unwrap();
        assert_eq!(path.parent().unwrap(), tmp.path().canonicalize()?);
        let filename = path.file_name().unwrap().to_str().unwrap();
        assert!(filename.starts_with(prefix), "{filename}");
        assert!(filename.len() <= 160 && !filename.contains(".."));
        assert!(!filename.contains(['/', '\\', ':', '*', '?', '<', '>', '|', '\u{202e}']));
    }
    Ok(())
}

#[test]
fn reuse_verified_legacy_files_without_renaming_or_trusting_the_suffix() -> Result<()> {
    let data = weights("lora_unet.foo");
    let model = fixture(&data);
    let tmp = tempdir()?;
    let dir = tmp.path().canonicalize()?;
    let cancel = AtomicBool::new(false);
    let old = dir.join(format!("bns-{}.safetensors", model.sha256));
    fs::write(&old, &data)?;
    let existing = || {
        install_with(
            &model,
            &dir,
            &cancel,
            |_, _| {},
            |_, _| panic!("legacy file exists"),
        )
    };
    assert_eq!(existing()?.path.as_ref(), Some(&old));
    let mut different = data.clone();
    *different.last_mut().unwrap() ^= 1;
    fs::write(&old, &different)?;
    assert!(existing().is_err());
    let other = dir.join(format!("Other [{}].safetensors", &model.sha256[..12]));
    fs::rename(&old, &other)?;
    let installed = install_with(
        &model,
        &dir,
        &cancel,
        |_, _| {},
        |_, _| response(&data, None, false),
    )?;
    assert_eq!(fs::read(installed.path.unwrap())?, data);
    assert_eq!(fs::read(other)?, different);
    Ok(())
}
