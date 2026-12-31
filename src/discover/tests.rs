use super::*;
use anyhow::Result;
use std::time::Instant;

fn studio() -> Result<(tempfile::TempDir, Studio)> {
    let tmp = tempfile::tempdir()?;
    let app = Studio::new(&Context::default(), tmp.path().into(), Instant::now())?;
    Ok((tmp, app))
}

fn model(platform: usize, id: u64) -> Model {
    let mut m = Model::default();
    m.name = format!("Ink {id}");
    m.family = "SD 1.5".into();
    m.kind = Kind::Lora;
    m.source = SOURCES[platform].into();
    let host = ["civitai.com", "civitai.red", "tensor.art", "tensorhub.art"][platform];
    m.url = format!("https://{host}/models/{id}");
    if platform < 2 {
        m.sha256 = format!("{id:064x}");
        m.download = format!("https://{host}/api/download/models/{id}");
        m.bytes = 8192;
    }
    m
}

#[test]
fn popular_order_uses_each_platform_and_coalesces_shared_cards() -> Result<()> {
    let (_tmp, mut a) = studio()?;
    a.browser.loading = [true; 4];
    a.pending = 4;
    for (i, ids) in [(3, [30, 26]), (2, [20, 30]), (1, [1, 4]), (0, [1, 2])] {
        a.receive_catalog(0, i, Ok(ids.into_iter().map(|n| model(i, n)).collect()));
    }
    assert_eq!(a.pending, 0);
    assert_eq!(
        a.visible()
            .into_iter()
            .map(|i| a.models[i].name.as_str())
            .collect::<Vec<_>>(),
        ["Ink 1", "Ink 20", "Ink 30", "Ink 2", "Ink 4", "Ink 26"]
    );
    for (i, src) in SOURCES.iter().enumerate() {
        a.browser.source = Some(i);
        let visible = a.visible();
        assert_eq!(visible.len(), 2);
        for j in visible {
            let selected = a.view_model(&a.models[j]);
            assert_eq!(&selected.source, src);
            if i < 2 {
                assert!(selected.installable());
            }
        }
    }
    a.browser.source = None;
    a.s.discovery.enabled[1] = false;
    let first = a.view_model(&a.models[a.visible()[0]]);
    assert_eq!(first.source, "Civitai");
    assert!(first.download.starts_with("https://civitai.com/"));
    Ok(())
}

#[test]
fn stale_results_and_failed_sources_do_not_displace_cached_cards() -> Result<()> {
    let (_tmp, mut a) = studio()?;
    a.browser.loading[2] = true;
    a.serial = 6;
    a.pending = 1;
    a.receive_catalog(5, 2, Ok(vec![model(2, 1)]));
    assert_eq!(a.pending, 1);
    assert!(a.models.is_empty());
    a.receive_catalog(6, 2, Ok(vec![model(2, 2)]));
    a.browser.loading[2] = true;
    a.receive_catalog(6, 2, Err(anyhow::anyhow!("offline")));
    assert_eq!(a.visible(), [0]);
    assert!(a.browser.errors[2].is_some());
    a.s.discovery.enabled = [false; 4];
    assert!(a.visible().is_empty());
    Ok(())
}

#[test]
fn library_marks_listings_separately_and_never_queues_a_duplicate_install() -> Result<()> {
    let (_tmp, mut a) = studio()?;
    let file = model(0, 2);
    let page = model(3, 4);
    a.models = vec![page.clone(), file.clone()];
    a.add_model(&page);
    a.add_model(&page);
    assert!(a.s.jobs.is_empty());
    assert_eq!(a.s.discovery.library.len(), 1);
    a.s.page = Page::Library;
    assert_eq!(a.visible(), [0]);
    assert!(a.models[0].path.is_none());
    a.add_model(&file);
    a.add_model(&file);
    assert_eq!(a.s.jobs.len(), 1);
    assert!(matches!(&a.s.jobs[0].task,Task::Download(m) if m.id()==file.id()));
    let mut bad = model(3, 8);
    bad.url = "https://unrelated.invalid/models/8".into();
    a.add_model(&bad);
    assert_eq!(a.s.discovery.library.len(), 1);
    Ok(())
}

#[test]
fn click_card_favorite_and_library_are_independent() -> Result<()> {
    let (_tmp, mut app) = studio()?;
    let ctx = app.ctx.clone();
    let model = model(2, 13);
    app.models = vec![model.clone()];
    let frame = |app: &mut Studio, events| {
        let input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(900., 620.))),
            events,
            ..Default::default()
        };
        let _ = ctx.run(input, |ctx| app.draw(ctx));
    };
    for _ in 0..3 {
        frame(&mut app, vec![]);
    }
    let click = |app: &mut Studio, pos| {
        for pressed in [true, false] {
            frame(
                app,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        pressed,
                        button: PointerButton::Primary,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
    };
    click(&mut app, pos2(269., 186.));
    assert!(app.s.favorites.contains(model.id()));
    assert!(!app.right && app.s.discovery.library.is_empty());
    click(&mut app, pos2(267., 444.));
    assert!(app.s.discovery.library.contains(model.id()));
    assert!(!app.right && app.s.jobs.is_empty());
    click(&mut app, pos2(164., 263.));
    assert!(app.right && app.s.selected == model.id());
    Ok(())
}

#[test]
fn legacy_state_opens_in_grid_and_respects_discovery_preferences() -> Result<()> {
    let mut prefs: State = serde_json::from_str(r#"{"view":{"list":false}}"#)?;
    assert!(prefs.discovery.grid);
    prefs.discovery.automatic = false;
    prefs.discovery.enabled[2] = false;
    prefs.discovery.previews = false;
    let saved = serde_json::to_vec(&prefs)?;
    let (_tmp, mut a) = studio()?;
    a.s = serde_json::from_slice(&saved)?;
    a.start_discovery();
    assert!(!a.s.discovery.enabled[2] && !a.s.discovery.previews);
    assert_eq!(a.pending, 0);
    Ok(())
}

#[test]
fn shared_digest_uses_the_selected_sources_counts_and_install_endpoint() -> Result<()> {
    let (_tmp, mut app) = studio()?;
    for (slot, counts) in [(0, [10, 5]), (1, [19, 79])] {
        app.browser.loading[slot] = true;
        let entries = counts
            .into_iter()
            .enumerate()
            .map(|(index, likes)| {
                let mut m = model(slot, index as u64 + 1);
                m.likes = likes;
                m
            })
            .collect();
        app.receive_catalog(0, slot, Ok(entries));
    }
    app.browser.order = Order::Likes;
    app.browser.source = Some(0);
    assert_eq!(app.visible(), [0, 1]);
    app.browser.source = Some(1);
    assert_eq!(app.visible(), [1, 0]);
    let chosen = app.view_model(&app.models[app.visible()[0]]);
    assert_eq!(chosen.likes, 79);
    assert_eq!(chosen.source, "Civitai.red");
    app.add_model(&chosen);
    assert!(
        matches!(&app.s.jobs[0].task,Task::Download(m) if m.source=="Civitai.red" && m.download.starts_with("https://civitai.red/"))
    );
    Ok(())
}

#[test]
fn chips_combine_creator_tags_source_order_and_availability_in_both_pages() -> Result<()> {
    use filters::Availability::*;
    let (_tmp, mut app) = studio()?;
    let mut one = model(0, 1);
    one.creator = "Studio".into();
    one.tags = vec!["INK".into(), "Line Art".into()];
    let mut two = model(0, 2);
    two.creator = "Studio".into();
    two.tags = vec!["Ink".into(), "Motion".into()];
    two.likes = 10;
    let mut three = model(2, 3);
    three.tags = one.tags.clone();
    three.path = Some("three.safetensors".into());
    app.s.favorites.insert(one.id().into());
    app.s.discovery.library.insert(two.id().into());
    app.models = vec![one, two, three];
    for page in [Page::Library, Page::Discover] {
        app.s.page = page;
        app.clear_filters();
        app.kind = Kind::Lora;
        app.family = "SD 1.5".into();
        app.query = "Ink".into();
        app.browser.order = Order::Likes;
        app.browser.refine.toggle("#ink", false);
        app.browser.refine.toggle(" Line Art ", false);
        assert_eq!(app.visible(), [0, 2]);
        app.browser.refine.any = true;
        app.browser.refine.creator = "@STU".into();
        assert_eq!(app.visible(), [1, 0]);
        app.browser.refine.toggle("motion", true);
        assert_eq!(app.visible(), [0]);
        app.browser.refine.toggle("motion", false);
        assert_eq!(app.visible(), [1, 0]);
        app.browser.refine.creator.clear();
        app.browser.refine.availability = Saved;
        assert_eq!(app.visible(), [1, 0]);
        app.browser.refine.availability = Installed;
        assert_eq!(app.visible(), [2]);
        app.browser.refine.availability = Downloadable;
        assert_eq!(app.visible(), [1, 0]);
        app.browser.source = Some(2);
        assert!(app.visible().is_empty());
        app.browser.refine.availability = Any;
        assert_eq!(app.visible(), [2]);
    }
    Ok(())
}

#[test]
fn current_checkpoint_filter_only_keeps_confirmed_loras() -> Result<()> {
    let (_tmp, mut app) = studio()?;
    let mut base = model(0, 1);
    base.kind = Kind::Checkpoint;
    base.path = Some("base.safetensors".into());
    app.s.gen_settings.model = base.path.clone().unwrap();
    app.models.push(base);
    for (n, name) in ["SD 1.5", "SDXL", "Unknown", "SD 1.4"]
        .into_iter()
        .enumerate()
    {
        let mut lora = model(0, n as u64 + 2);
        lora.path = Some(format!("{n}.safetensors").into());
        lora.family = name.into();
        app.models.push(lora);
    }
    app.browse_loras();
    assert!(app.s.page == Page::Library);
    assert!(!app.browser.refine.compatible);
    assert_eq!(app.visible(), [1, 2, 3, 4]);
    app.browser.refine.compatible = true;
    assert_eq!(app.visible(), [1]);
    app.s.page = Page::Discover;
    assert_eq!(app.visible(), [1]);
    app.s.gen_settings.model.clear();
    app.browse_loras();
    assert!(!app.browser.refine.compatible);
    assert_eq!(app.visible(), [1, 2, 3, 4]);
    Ok(())
}

#[test]
fn remote_rank_and_cached_matches_apply_the_selected_providers_tags() -> Result<()> {
    let (_tmp, mut app) = studio()?;
    let mut main = model(0, 4);
    main.tags = vec!["night".into()];
    let mut red = model(1, 4);
    red.tags = vec!["day".into()];
    let mut cached = model(1, 7);
    cached.tags = red.tags.clone();
    app.models = vec![main, cached];
    app.browser.refine.toggle("day", false);
    app.browser.filter = Some((
        String::new(),
        "All".into(),
        Kind::Other,
        app.browser.refine.remote(),
    ));
    app.browser.loading[1] = true;
    app.receive_catalog(0, 1, Ok(vec![red]));
    app.browser.source = Some(1);
    assert_eq!(app.visible(), [0]);
    app.browser.order = Order::Cached;
    assert_eq!(app.visible(), [0, 1]);
    app.browser.source = Some(0);
    assert!(app.visible().is_empty());
    app.browser.refine.toggle("day", false);
    app.browser.refine.toggle("Night", false);
    assert_eq!(app.visible(), [0]);
    Ok(())
}

#[test]
fn versions_keep_different_families_selectable_without_merging_similar_titles() -> Result<()> {
    let (_tmp, mut app) = studio()?;
    let mut a = model(0, 31);
    a.url = "https://civitai.com/models/10?modelVersionId=31".into();
    let mut b = model(0, 32);
    b.family = "Illustrious".into();
    b.url = "https://civitai.com/models/10?modelVersionId=32".into();
    let mut c = model(1, 33);
    c.url = "https://civitai.red/models/10?modelVersionId=33".into();
    c.name = a.name.clone();
    app.s.selected = b.id().into();
    app.models = vec![a, b, c];
    let (cards, versions) = app.grouped(vec![0, 1, 2]);
    assert_eq!(cards, vec![1, 2]);
    assert_eq!(versions[&1], vec![0, 1]);
    app.s.page = Page::Library;
    assert_eq!(app.grouped(vec![0, 1, 2]).0, vec![0, 1, 2]);
    Ok(())
}

#[test]
fn broadening_family_preserves_words_tags_and_separate_library_filters() -> Result<()> {
    let (_tmp, mut a) = studio()?;
    a.s.page = Page::Discover;
    a.browser.intercept_requests = true;
    a.kind = Kind::Lora;
    a.query = "ink".into();
    a.browser.refine.toggle("blue", false);
    a.family = "SD 1.5".into();
    a.browser.refine.compatible = true;
    a.show_all_families();
    assert_eq!(a.family, "All");
    assert!(!a.browser.refine.compatible);
    assert_eq!(a.browser.refine.included, ["blue"]);
    assert_eq!(a.query, "ink");
    assert_eq!(a.pending, 4);
    a.remember_filters();
    a.restore_filters(Page::Library);
    assert!(a.query.is_empty());
    a.s.page = Page::Library;
    a.query = "stone".into();
    a.remember_filters();
    a.restore_filters(Page::Discover);
    assert_eq!(a.query, "ink");
    assert_eq!(a.kind, Kind::Lora);
    assert_eq!(a.browser.refine.included, ["blue"]);
    Ok(())
}
