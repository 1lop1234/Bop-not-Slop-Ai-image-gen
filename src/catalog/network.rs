use super::{Kind, Model, merge, tensor};
use std::{io::Read, sync::OnceLock, time::Duration};

use anyhow::{Context, Result, bail, ensure};
use reqwest::{
    StatusCode,
    blocking::{Client, RequestBuilder, Response},
    redirect::Policy,
};
use serde_json::Value;
use url::Url;

fn provider(source: &str) -> Result<&'static str> {
    match source {
        "Civitai" => Ok("civitai.com"),
        "Civitai.red" => Ok("civitai.red"),
        _ => bail!("Direct downloads require a supported Civitai provider."),
    }
}

pub fn search_url(source: &str, query: &str) -> Result<String> {
    let (base, key) = match source {
        "Tensor.Art" => ("https://tensor.art/search", "q"),
        "TensorHub" => ("https://tensorhub.art/search", "q"),
        "Civitai" => ("https://civitai.com/search/models", "query"),
        "Civitai.red" => ("https://civitai.red/search/models", "query"),
        _ => bail!("Unknown provider."),
    };
    let mut url = Url::parse(base)?;
    url.query_pairs_mut().append_pair(key, query.trim());
    Ok(url.into())
}

fn clean_url(url: &Url) -> bool {
    url.scheme() == "https"
        && url.port().is_none()
        && url.username().is_empty()
        && url.password().is_none()
        && url.fragment().is_none()
}

fn plain_id(value: &str) -> bool {
    !value.is_empty()
        && value.bytes().all(|v| v.is_ascii_digit())
        && value.parse::<u64>().is_ok_and(|v| v > 0)
}

/// Only generated HTTPS links to the correct platform can be opened, even if
/// an old on-disk catalog contains a foreign host, credentials or query.
pub fn valid_model_url(source: &str, value: &str) -> bool {
    let Ok(url) = Url::parse(value) else {
        return false;
    };
    let Ok(host) = provider(source).or_else(|_| tensor::host(source)) else {
        return false;
    };
    clean_url(&url)
        && url.host_str() == Some(host)
        && url.as_str() == value
        && url.path().strip_prefix("/models/").is_some_and(plain_id)
        && url.query().is_none_or(|q| {
            !tensor::supports(source) && q.strip_prefix("modelVersionId=").is_some_and(plain_id)
        })
}

pub fn valid_preview_url(source: &str, value: &str) -> bool {
    let Ok(url) = Url::parse(value) else {
        return false;
    };
    if !clean_url(&url) || url.query().is_some() || url.as_str() != value || value.len() > 1024 {
        return false;
    }
    let path = url.path();
    if ![".png", ".webp", ".jpg", ".jpeg"]
        .iter()
        .any(|ext| path.ends_with(ext))
        || !path
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_./=".contains(&c))
    {
        return false;
    }
    if tensor::supports(source) {
        return url.host_str() == Some("image.tensorartassets.com")
            && path.starts_with("/model_showcase/");
    }
    provider(source).is_ok()
        && matches!(
            url.host_str(),
            Some("image.civitai.com" | "image.civitai.red")
        )
}

fn permitted_url(url: &Url) -> bool {
    clean_url(url)
        && url.host_str().is_some_and(|host| {
            matches!(
                host,
                "civitai.com"
                    | "civitai.red"
                    | "b2.civitai.com"
                    | "image.civitai.com"
                    | "image.civitai.red"
            ) || host.ends_with(".r2.cloudflarestorage.com")
                || (host == "blobs-b2.civitai.com"
                    && url.path().starts_with("/file/blobs-managed-public/"))
        })
}

/// The first hop is always the selected provider. reqwest strips Authorization
/// on redirect to another host. Do not include signed CDN URLs in diagnostics.
pub(super) fn request(url: Url, token: Option<&str>) -> Result<RequestBuilder> {
    ensure!(permitted_url(&url), "Unrecognized model host.");
    static CLIENT: OnceLock<Client> = OnceLock::new();
    if CLIENT.get().is_none() {
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(12))
            .timeout(Duration::from_secs(45))
            .https_only(true)
            .referer(false)
            .user_agent(concat!(
                "BopNotSlop/",
                env!("CARGO_PKG_VERSION"),
                " (https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen)"
            ))
            .redirect(Policy::custom(|attempt| {
                if attempt.previous().len() >= 5 || !permitted_url(attempt.url()) {
                    return attempt.error("Unrecognized delivery host or too many redirects.");
                }
                attempt.follow()
            }))
            .build()?;
        let _ = CLIENT.set(client);
    }
    let authenticated = matches!(url.host_str(), Some("civitai.com" | "civitai.red"));
    let mut req = CLIENT.get().expect("initialized above").get(url);
    if let Some(secret) = token.map(str::trim).filter(|s| !s.is_empty()) {
        ensure!(
            authenticated,
            "Authentication is only available for Civitai."
        );
        req = req.bearer_auth(secret);
    }
    Ok(req)
}

pub(super) fn send(req: RequestBuilder) -> Result<Response> {
    let response = req.send().map_err(|e| e.without_url())?;
    match response.status() {
        StatusCode::OK | StatusCode::PARTIAL_CONTENT => Ok(response),
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
            bail!("Access denied. Check your provider account and the creator's terms.")
        }
        StatusCode::NOT_FOUND | StatusCode::GONE => {
            bail!("This file is unavailable. Refresh the catalog.")
        }
        StatusCode::TOO_MANY_REQUESTS => bail!("Provider rate limit reached. Try again later."),
        status => bail!("The provider returned {status}."),
    }
}

pub(super) fn read_limited(response: Response, max_bytes: u64) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    response.take(max_bytes + 1).read_to_end(&mut bytes)?;
    ensure!(
        (bytes.len() as u64) <= max_bytes,
        "The response exceeds the catalog size limit."
    );
    Ok(bytes)
}

pub fn preview(model: &Model) -> Result<Vec<u8>> {
    ensure!(
        valid_preview_url(&model.source, &model.preview),
        "Unsupported preview host or path."
    );
    let req = if tensor::supports(&model.source) {
        // Exact 480px srcset variant advertised by the provider. Fetching
        // original covers wastes bandwidth and can exceed our pixel budget.
        let url = Url::parse(&model.preview.replacen(
            "/model_showcase/",
            "/cdn-cgi/image/anim=false,plain=false,w=480,q=85/model_showcase/",
            1,
        ))?;
        tensor::public_request(url)?
    } else {
        let url = Url::parse(&model.preview.replace("/original=true/", "/width=512/"))?;
        request(url, None)?
    };
    let response = send(req.timeout(Duration::from_secs(12)))?;
    let data = read_limited(response, 5 * 1024 * 1024)?;
    let (w, h) = image::ImageReader::new(std::io::Cursor::new(&data))
        .with_guessed_format()?
        .into_dimensions()?;
    ensure!(
        u64::from(w) * u64::from(h) <= 8_000_000,
        "Preview dimensions are too large."
    );
    Ok(data)
}

/// Never trust an arbitrary URL from a catalog response or saved state. Only a
/// fixed HTTPS model endpoint can receive the user's bearer token.
pub(super) fn download_url(model: &Model) -> Result<Url> {
    let host = provider(&model.source)?;
    let url = Url::parse(&model.download)?;
    ensure!(
        permitted_url(&url) && url.host_str() == Some(host) && url.fragment().is_none(),
        "Unrecognized provider download host."
    );
    ensure!(
        url.path()
            .strip_prefix("/api/download/models/")
            .and_then(|id| id.parse::<u64>().ok())
            .is_some(),
        "Invalid model endpoint."
    );
    ensure!(
        url.query_pairs()
            .all(|(key, _)| matches!(key.as_ref(), "type" | "format" | "size" | "fp")),
        "Unsupported file parameters."
    );
    ensure!(
        model.sha256.len() == 64 && model.sha256.bytes().all(|b| b.is_ascii_hexdigit()),
        "No valid SHA-256 from provider."
    );
    ensure!(
        (10..=128 * 1024 * 1024 * 1024).contains(&model.bytes),
        "Invalid file size."
    );
    ensure!(model.kind != Kind::Other, "Unsupported model type.");
    Ok(url)
}

pub fn search(
    source: &str,
    query: &str,
    family: &str,
    kind: Kind,
    token: Option<&str>,
) -> Result<Vec<Model>> {
    if tensor::supports(source) {
        return tensor::feed(source, query, family, kind);
    }
    civitai(source, query, family, kind, token, false, ("", ""))
}

/// One representative version per model. Preserve the exact service ordering
/// rather than treating counts from different platforms as comparable.
pub fn popular(source: &str, family: &str, kind: Kind, token: Option<&str>) -> Result<Vec<Model>> {
    if tensor::supports(source) {
        return tensor::feed(source, "", family, kind);
    }
    Ok(representatives(popular_versions(
        source, family, kind, token,
    )?))
}

/// Preserve all matching versions for the in-app version switcher.
pub fn popular_versions(
    source: &str,
    family: &str,
    kind: Kind,
    token: Option<&str>,
) -> Result<Vec<Model>> {
    if tensor::supports(source) {
        return tensor::feed(source, "", family, kind);
    }
    civitai(source, "", family, kind, token, true, ("", ""))
}

/// Goal-specific candidates in the same monthly order as Discover.
pub fn monthly(
    source: &str,
    tag: &str,
    family: &str,
    kind: Kind,
    token: Option<&str>,
) -> Result<Vec<Model>> {
    civitai(source, "", family, kind, token, true, ("", tag))
}

/// Committed searches only. A platform can accept one tag at a time.
/// BNO checks all inclusion and exclusion conditions on each returned card.
#[derive(Default, Clone, PartialEq, Eq, Debug)]
pub struct Refinements {
    pub creator: String,
    pub tags: Vec<String>,
    pub any: bool,
}

impl Refinements {
    pub(super) fn seeds(&self, query: &str) -> Vec<&str> {
        if query.trim().starts_with('#')
            || self.tags.is_empty()
            || (self.any && self.tags.len() > 4)
        {
            vec![""]
        } else {
            self.tags
                .iter()
                .take(if self.any { 4 } else { 1 })
                .map(String::as_str)
                .collect()
        }
    }

    pub fn request(
        &self,
        source: &str,
        query: &str,
        family: &str,
        kind: Kind,
        token: Option<&str>,
    ) -> Result<Vec<Model>> {
        if tensor::supports(source) {
            return tensor::feed(source, query, family, kind);
        }
        let mut results = vec![];
        for tag in self.seeds(query) {
            let hits = civitai(
                source,
                query,
                family,
                kind,
                token,
                false,
                (&self.creator, tag),
            )?;
            merge(&mut results, hits);
        }
        Ok(results)
    }
}

fn civitai(
    source: &str,
    query: &str,
    family: &str,
    kind: Kind,
    token: Option<&str>,
    popular: bool,
    filters: (&str, &str),
) -> Result<Vec<Model>> {
    let url = catalog_url(source, query, family, kind, popular, filters)?;
    let response = send(request(url, token)?)?;
    let body = read_limited(response, 16 * 1024 * 1024)?;
    let value: Value =
        serde_json::from_slice(&body).context("Expected model metadata. Check provider access.")?;
    parse(source, &value, family)
}

pub(super) fn catalog_url(
    source: &str,
    query: &str,
    family: &str,
    kind: Kind,
    popular: bool,
    filters: (&str, &str),
) -> Result<Url> {
    let host = provider(source)?;
    let mut url = Url::parse(&format!("https://{host}/api/v1/models"))?;
    {
        let mut params = url.query_pairs_mut();
        params.append_pair("limit", "24");
        if kind != Kind::Checkpoint {
            params.append_pair("types", "LORA");
        }
        if kind != Kind::Lora {
            params.append_pair("types", "Checkpoint");
        }
        if !matches!(family, "" | "All" | "Any") {
            params.append_pair("baseModels", family);
        }
        let term = query.trim();
        if let Some(creator) = term.strip_prefix('@') {
            params.append_pair("username", creator.trim());
        } else if let Some(tag) = term.strip_prefix('#') {
            params.append_pair("tag", tag.trim());
        } else if !term.is_empty() {
            params.append_pair("query", term);
        }
        let (creator, tag) = filters;
        if !creator.is_empty() && !term.starts_with('@') {
            params.append_pair("username", creator);
        }
        if !tag.is_empty() && !term.starts_with('#') {
            params.append_pair("tag", tag);
        }
        if popular {
            params.append_pair("sort", "Most Downloaded");
            params.append_pair("period", "Month");
        }
        params.append_pair("nsfw", "false");
    }
    Ok(url)
}

pub(super) fn representatives(models: Vec<Model>) -> Vec<Model> {
    let mut chosen = Vec::<Model>::new();
    let mut indices = std::collections::HashMap::<String, usize>::new();
    for model in models {
        let id = model.url.split('?').next().unwrap_or_default();
        if let Some(&idx) = indices.get(id) {
            let score = |m: &Model| (m.installable(), !m.preview.is_empty());
            if score(&model) > score(&chosen[idx]) {
                chosen[idx] = model;
            }
        } else {
            indices.insert(id.to_owned(), chosen.len());
            chosen.push(model);
        }
    }
    chosen
}

fn strings(v: &Value) -> Vec<String> {
    v.as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .take(128)
        .map(str::to_owned)
        .collect()
}

fn text(v: &Value) -> String {
    v.as_str().unwrap_or_default().to_owned()
}

fn terms(item: &Value) -> String {
    let permission = |key: &str| match item[key].as_bool() {
        Some(true) => "allowed",
        Some(false) => "restricted",
        None => "unspecified",
    };
    let commercial = strings(&item["allowCommercialUse"]);
    let uses = if commercial.is_empty() {
        "check source".to_string()
    } else {
        commercial.join(", ")
    };
    format!(
        "Use without credit {}. Derivatives {}. Relicensing {}. Commercial uses {}. Check creator terms at source.",
        permission("allowNoCredit"),
        permission("allowDerivatives"),
        permission("allowDifferentLicense"),
        uses
    )
}

pub(super) fn parse(source: &str, value: &Value, family: &str) -> Result<Vec<Model>> {
    let host = provider(source)?;
    let mut models = Vec::new();
    for item in value["items"]
        .as_array()
        .context("Missing provider catalog.")?
    {
        let Some(id) = item["id"].as_u64().filter(|id| *id > 0) else {
            continue;
        };
        if item["nsfw"] == true || item["minor"] == true {
            continue;
        }
        let kind = match item["type"].as_str() {
            Some("LORA") => Kind::Lora,
            Some("Checkpoint") => Kind::Checkpoint,
            _ => continue,
        };
        for v in item["modelVersions"].as_array().into_iter().flatten() {
            let Some(version) = v["id"].as_u64().filter(|id| *id > 0) else {
                continue;
            };
            if v["minor"] == true
                || v["nsfw"] == true
                || !matches!(family, "" | "All" | "Any") && v["baseModel"] != family
            {
                continue;
            }
            let file = v["files"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|f| {
                    f["type"] == "Model"
                        && f["metadata"]["format"] == "SafeTensor"
                        && text(&f["name"])
                            .to_ascii_lowercase()
                            .ends_with(".safetensors")
                })
                .max_by_key(|f| f["primary"] == true);
            let mut model = Model {
                name: text(&item["name"]),
                creator: text(&item["creator"]["username"]),
                family: text(&v["baseModel"]),
                source: source.to_owned(),
                version: text(&v["name"]),
                published: text(&v["publishedAt"]),
                url: format!("https://{host}/models/{id}?modelVersionId={version}"),
                license: terms(item),
                downloads: item["stats"]["downloadCount"].as_u64().unwrap_or_default(),
                likes: item["stats"]["thumbsUpCount"].as_u64().unwrap_or_default(),
                tags: strings(&item["tags"]),
                triggers: strings(&v["trainedWords"]),
                kind,
                preview: v["images"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .find_map(|img| {
                        (img["type"] == "image" && img["nsfwLevel"] == 1 && img["minor"] != true)
                            .then(|| img["url"].as_str())
                            .flatten()
                            .filter(|value| valid_preview_url(source, value))
                            .map(str::to_owned)
                    })
                    .unwrap_or_default(),
                ..Model::default()
            };
            if let Some(file) = file {
                model.bytes = (file["sizeKB"].as_f64().unwrap_or(0.) * 1024.).round() as u64;
                let hash = text(&file["hashes"]["SHA256"]);
                if hash.len() == 64 && hash.bytes().all(|c| c.is_ascii_hexdigit()) {
                    model.sha256 = hash.to_ascii_lowercase();
                }
                if item["availability"] == "Public"
                    && v["availability"] == "Public"
                    && file["virusScanResult"] == "Success"
                    && file["pickleScanResult"] == "Success"
                {
                    model.download = text(&file["downloadUrl"]);
                    // Keep signed links and unexpected parameters out of both
                    // the catalog cache and serialized job history.
                    if download_url(&model).is_err() {
                        model.download.clear();
                    }
                }
            }
            models.push(model);
        }
    }
    let mut unique = Vec::new();
    merge(&mut unique, models);
    Ok(unique)
}
