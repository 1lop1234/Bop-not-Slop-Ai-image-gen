//! Read only published, anonymous HTML catalog metadata. Both sites include
//! their Hot Today items in an inert JSON script. No JavaScript, login,
//! platform tokens, private APIs or asset download links are used.
use super::{
    Kind, Model,
    network::{read_limited, send, valid_model_url, valid_preview_url},
};
use anyhow::{Context, Result, bail, ensure};
use reqwest::{
    blocking::{Client, RequestBuilder},
    redirect::Policy,
};
use serde_json::Value;
use std::{collections::HashSet, sync::OnceLock, time::Duration};
use url::Url;

pub(super) fn supports(source: &str) -> bool {
    matches!(source, "Tensor.Art" | "TensorHub")
}
pub(super) fn host(source: &str) -> Result<&'static str> {
    match source {
        "Tensor.Art" => Ok("tensor.art"),
        "TensorHub" => Ok("tensorhub.art"),
        _ => bail!("Unknown Tensor provider."),
    }
}

// Kept separate from the authenticated Civitai client and its CDN policy.
pub(super) fn public_request(url: Url) -> Result<RequestBuilder> {
    ensure!(
        matches!(
            url.host_str(),
            Some("tensor.art" | "tensorhub.art" | "image.tensorartassets.com")
        ) && url.scheme() == "https"
            && url.username().is_empty()
            && url.password().is_none()
            && url.port().is_none()
            && url.query().is_none()
            && url.fragment().is_none(),
        "Invalid Tensor catalog URL."
    );
    static CLIENT: OnceLock<Client> = OnceLock::new();
    if CLIENT.get().is_none() {
        let client = Client::builder()
            .connect_timeout(Duration::from_secs(6))
            .timeout(Duration::from_secs(15))
            .https_only(true)
            .redirect(Policy::none())
            .referer(false)
            .user_agent(concat!(
                "BopNotSlop/",
                env!("CARGO_PKG_VERSION"),
                " (https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen)"
            ))
            .build()?;
        let _ = CLIENT.set(client);
    }
    Ok(CLIENT.get().expect("initialized above").get(url))
}

pub(super) fn feed(source: &str, query: &str, family: &str, kind: Kind) -> Result<Vec<Model>> {
    let listing = Url::parse(&format!("https://{}/models", host(source)?))?;
    let page = Page::fetch(listing)?;
    page.models(source, query, family, kind)
}

pub(super) fn details(m: &Model, bytes: u64) -> Result<Vec<String>> {
    ensure!(
        valid_model_url(&m.source, &m.url) && supports(&m.source),
        "Invalid provider model page."
    );
    Page::fetch(Url::parse(&m.url)?)?.digests(m, bytes)
}

/// Nuxt state is a table of values and references. Follow only the fixed
/// schema for public cards and file hashes. Do not recursively expand the
/// reference graph, which may be cyclic or amplify untrusted content.
struct Page(Vec<Value>);
impl Page {
    fn fetch(url: Url) -> Result<Self> {
        let response = send(public_request(url)?)?;
        let bytes = read_limited(response, 4 * 1024 * 1024)?;
        Self::parse(&bytes)
    }
    fn parse(bytes: &[u8]) -> Result<Self> {
        let html = std::str::from_utf8(bytes)?;
        let payload = html
            .split("<script ")
            .find_map(|part| {
                let (attrs, rest) = part.split_once('>')?;
                if !attrs.contains("type=\"application/json\"")
                    || !attrs.contains("id=\"__NUXT_DATA__\"")
                {
                    return None;
                }
                rest.split_once("</script>").map(|(data, _)| data)
            })
            .context("Public catalog unavailable. Open the provider page.")?;
        let entries: Vec<Value> =
            serde_json::from_str(payload).context("Provider catalog format changed.")?;
        ensure!(entries.len() <= 100_000, "Oversized public catalog.");
        Ok(Self(entries))
    }
    fn get(&self, reference: &Value) -> &Value {
        reference
            .as_u64()
            .and_then(|i| usize::try_from(i).ok())
            .and_then(|i| self.0.get(i))
            .unwrap_or(&Value::Null)
    }
    fn field(&self, obj: &Value, name: &str) -> &Value {
        self.get(&obj[name])
    }
    fn text(&self, obj: &Value, name: &str) -> &str {
        self.field(obj, name)
            .as_str()
            .filter(|v| v.len() <= 1024 && !v.chars().any(char::is_control))
            .unwrap_or_default()
    }
    fn number(&self, obj: &Value, name: &str) -> u64 {
        self.field(obj, name)
            .as_u64()
            .or_else(|| self.text(obj, name).parse().ok())
            .unwrap_or(0)
    }
    fn query(&self, key: &str) -> Result<&Value> {
        self.0
            .iter()
            .find_map(|obj| {
                let query = self.field(obj, "queryKey");
                if self.get(&query[0]) != key {
                    return None;
                }
                let state = self.field(obj, "state");
                if self.field(state, "status") != "success" {
                    return None;
                }
                Some(self.field(state, "data"))
            })
            .context("Public catalog unavailable. Check the provider page.")
    }
    fn models(&self, source: &str, query: &str, family: &str, filter: Kind) -> Result<Vec<Model>> {
        let host = host(source)?;
        let data = self.query("models")?;
        let page = self.get(&self.field(data, "pages")[0]);
        let feed = self.field(page, "feedRequest");
        ensure!(
            self.text(feed, "feedSort") == "HOT_TODAY",
            "Provider popularity feed unavailable."
        );
        let items = self
            .field(page, "items")
            .as_array()
            .context("Provider model list unavailable.")?;
        let lower = query.trim().to_lowercase();
        let mut models = Vec::new();
        let mut seen = HashSet::new();
        for item in items.iter().take(64) {
            let item = self.get(item);
            let model = self.field(item, "model");
            let flags = self.field(model, "flags");
            let project = self.field(item, "flags");
            let cover = self.field(model, "cover");
            if self.text(item, "modality") != "IMAGE"
                || self.text(item, "status") != "DEFAULT"
                || self.field(flags, "isPrivate") == true
                || self.field(project, "onlyAccessibleBySelf") == true
                || self.text(cover, "contentRating") != "EVERYONE"
            {
                continue;
            }
            let Some(kind) = model_kind(self.text(item, "type")) else {
                continue;
            };
            let base = family_name(self.text(model, "baseModelDisplayName"));
            if (filter != Kind::Other && filter != kind)
                || (!matches!(family, "" | "All" | "Any") && base != family)
            {
                continue;
            }
            let id = self.number(model, "id");
            let name = self.text(item, "name");
            if id == 0 || name.is_empty() || !seen.insert(id) {
                continue;
            }
            let stats = self.field(item, "statisticInfo");
            let preview = self.text(cover, "url");
            let access = if self.field(flags, "forbidDownload") == true {
                "Creator has disabled downloads."
            } else if self.field(flags, "freeDownload") == true {
                "Free download listed on provider. Account or acceptance may be required."
            } else {
                "Access depends on creator permissions and provider account."
            };
            let tags = self
                .field(item, "projectTags")
                .as_array()
                .into_iter()
                .flatten()
                .take(32)
                .map(|tag| self.text(self.get(tag), "name"))
                .filter(|word| !word.is_empty() && !word.starts_with("__"))
                .map(str::to_owned)
                .collect();
            let entry = Model {
                source: source.into(),
                kind,
                family: base.into(),
                name: name.into(),
                url: format!("https://{host}/models/{id}"),
                creator: self.text(self.field(item, "owner"), "nickname").into(),
                version: self.text(model, "name").into(),
                downloads: self.number(stats, "downloadCount"),
                likes: self.number(stats, "likeCount"),
                tags,
                preview: if valid_preview_url(source, preview) {
                    preview.into()
                } else {
                    String::new()
                },
                license: format!("{access} Review creator terms at {source}."),
                ..Model::default()
            };
            if entry.matches(&lower) {
                models.push(entry);
            }
        }
        Ok(models)
    }
    fn digests(&self, listing: &Model, bytes: u64) -> Result<Vec<String>> {
        let detail = self.query("FETCH_MODEL_DETAIL")?;
        let model = self.field(detail, "model");
        let id = self.number(model, "id");
        ensure!(
            id > 0
                && listing.url == format!("https://{}/models/{id}", host(&listing.source)?)
                && model_kind(self.text(model, "type")) == Some(listing.kind)
                && self.text(model, "modelStatus") == "PUBLISHED"
                && self.field(self.field(model, "modelFlags"), "isPrivate") != true,
            "The provider did not return this published model version."
        );
        let mut result = vec![];
        for reference in self
            .field(model, "files")
            .as_array()
            .into_iter()
            .flatten()
            .take(64)
        {
            let file = self.get(reference);
            if self.text(file, "fileType") != "SAFE_TENSOR"
                || self.field(file, "verified") != true
                || self.number(file, "size") != bytes
            {
                continue;
            }
            for entry in self
                .field(file, "hash")
                .as_array()
                .into_iter()
                .flatten()
                .take(8)
            {
                let hash = self.get(entry);
                let digest = self.text(hash, "hash");
                if self.text(hash, "hashType") == "SHA256"
                    && digest.len() == 64
                    && digest.bytes().all(|b| b.is_ascii_hexdigit())
                {
                    result.push(digest.to_ascii_lowercase());
                }
            }
        }
        ensure!(
            !result.is_empty(),
            "No verified file with this size and SHA-256 listing. Check the version or import the file separately."
        );
        Ok(result)
    }
}
fn model_kind(value: &str) -> Option<Kind> {
    match value {
        "LORA" => Some(Kind::Lora),
        "CHECKPOINT" => Some(Kind::Checkpoint),
        _ => None,
    }
}
fn family_name(name: &str) -> &str {
    match name {
        "Z-Image-Turbo" => "ZImageTurbo",
        "KREA_2" => "Krea 2",
        "SDXL" | "SDXL1.0" => "SDXL 1.0",
        "SD1.5" => "SD 1.5",
        "SD2.1" => "SD 2.1",
        "" => "Unknown",
        other => other,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn listing() -> Page {
        Page(vec![
            json!({"queryKey":1,"state":3}),
            json!([2]),
            json!("models"),
            json!({"status":4,"data":5}),
            json!("success"),
            json!({"pages":6}),
            json!([7]),
            json!({"feedRequest":8,"items":10}),
            json!({"feedSort":9}),
            json!("HOT_TODAY"),
            json!([11, 11, -1, 9999999]),
            json!({"name":12,"type":13,"model":14,"modality":15,"status":16,"statisticInfo":17,"owner":18,"projectTags":19}),
            json!("Watercolor"),
            json!("LORA"),
            json!({"id":20,"baseModelDisplayName":21,"cover":22,"flags":23,"name":24}),
            json!("IMAGE"),
            json!("DEFAULT"),
            json!({"downloadCount":25,"likeCount":26}),
            json!({"nickname":27}),
            json!([28]),
            json!("1015578945501842388"),
            json!("Z-Image-Turbo"),
            json!({"url":29,"contentRating":30}),
            json!({"freeDownload":31}),
            json!("New"),
            json!(300),
            json!("120"),
            json!("Ink"),
            json!({"name":32}),
            json!("https://image.tensorartassets.com/model_showcase/123/card.webp"),
            json!("EVERYONE"),
            json!(true),
            json!("WASH"),
        ])
    }

    #[test]
    fn hot_today_requires_public_image_cards_and_a_safe_cover() -> Result<()> {
        let mut page = listing();
        let html = format!(
            r#"<script type="text/javascript">untrusted()</script>
          <script type="application/json" data-ssr="true" id="__NUXT_DATA__">{}</script>"#,
            serde_json::to_string(&page.0)?
        );
        let parsed = Page::parse(html.as_bytes())?;
        let records = parsed.models("Tensor.Art", "@ink", "ZImageTurbo", Kind::Lora)?;
        assert_eq!(records.len(), 1);
        let row = &records[0];
        assert_eq!(row.url, "https://tensor.art/models/1015578945501842388");
        assert_eq!(row.downloads, 300);
        assert_eq!(row.likes, 120);
        assert!(row.matches("#wash") && row.matches("watercolor"));
        assert!(!row.installable());
        assert!(!row.preview.is_empty());
        assert!(
            page.models("Tensor.Art", "other", "All", Kind::Other)?
                .is_empty()
        );
        assert!(
            page.models("Tensor.Art", "", "All", Kind::Checkpoint)?
                .is_empty()
        );
        assert!(
            page.models("Tensor.Art", "", "SDXL", Kind::Lora)?
                .is_empty()
        );
        for (i, value) in [
            (30, json!("MATURE")),
            (30, Value::Null),
            (23, json!({"isPrivate":31})),
            (15, json!("VIDEO")),
            (16, json!("REMOVED")),
        ] {
            let original = std::mem::replace(&mut page.0[i], value);
            assert!(page.models("TensorHub", "", "All", Kind::Other)?.is_empty());
            page.0[i] = original;
        }
        page.0[9] = json!("UNKNOWN");
        assert!(page.models("TensorHub", "", "All", Kind::Other).is_err());
        assert!(Page::parse(b"<html>Sign in</html>").is_err());
        Ok(())
    }

    #[test]
    fn require_hash_on_the_exact_public_version() -> Result<()> {
        let mut page = Page(vec![
            json!({"queryKey":1,"state":3}),
            json!([2]),
            json!("FETCH_MODEL_DETAIL"),
            json!({"status":4,"data":5}),
            json!("success"),
            json!({"model":6}),
            json!({"id":7,"type":8,"modelStatus":9,"files":10}),
            json!("789"),
            json!("LORA"),
            json!("PUBLISHED"),
            json!([11]),
            json!({"fileType":12,"verified":13,"size":14,"hash":15}),
            json!("SAFE_TENSOR"),
            json!(true),
            json!("100"),
            json!([16]),
            json!({"hashType":17,"hash":18}),
            json!("SHA256"),
            json!("A".repeat(64)),
        ]);
        let listing = Model {
            source: "TensorHub".into(),
            url: "https://tensorhub.art/models/789".into(),
            kind: Kind::Lora,
            ..Model::default()
        };
        assert_eq!(page.digests(&listing, 100)?, vec!["a".repeat(64)]);
        assert!(page.digests(&listing, 101).is_err());
        for (i, value) in [
            (7, json!("790")),
            (9, json!("DRAFT")),
            (12, json!("PICKLE")),
            (13, json!(false)),
            (17, json!("SHA1")),
            (18, json!("short")),
        ] {
            let original = std::mem::replace(&mut page.0[i], value);
            assert!(page.digests(&listing, 100).is_err());
            page.0[i] = original;
        }
        Ok(())
    }
}
