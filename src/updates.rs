//! Stable release notifications. No executable data is accepted from this endpoint.
use anyhow::{Result, ensure};
use semver::Version;
use serde::{Deserialize, Serialize};
use std::{io::Read, time::Duration};

pub const PAGE: &str = "https://github.com/1lop1234/Bop-not-Slop-Ai-image-gen/releases/latest";
const ENDPOINT: &str =
    "https://api.github.com/repos/1lop1234/Bop-not-Slop-Ai-image-gen/releases/latest";
pub const CURRENT: &str = env!("CARGO_PKG_VERSION");
const DAY: u64 = 24 * 60 * 60 * 1000;
const HOUR: u64 = 60 * 60 * 1000;

#[derive(Debug, Deserialize)]
struct Release {
    tag_name: String,
    draft: bool,
    prerelease: bool,
}

fn parse_tag(tag: &str) -> Result<Version> {
    ensure!(tag.len() <= 80, "Unexpected release tag");
    let v = Version::parse(tag.strip_prefix('v').unwrap_or(tag))?;
    ensure!(v.pre.is_empty(), "Skipping a pre-release");
    Ok(v)
}

fn decode(input: impl Read) -> Result<String> {
    let mut data = Vec::new();
    input.take(256 * 1024 + 1).read_to_end(&mut data)?;
    ensure!(data.len() <= 256 * 1024, "Unexpected release response size");
    let release: Release = serde_json::from_slice(&data)?;
    ensure!(!release.draft && !release.prerelease, "No stable release");
    Ok(parse_tag(&release.tag_name)?.to_string())
}

pub fn check() -> Result<String> {
    let response = reqwest::blocking::Client::builder()
        .user_agent(concat!("BopNotSlop/", env!("CARGO_PKG_VERSION")))
        .redirect(reqwest::redirect::Policy::none())
        .https_only(true)
        .connect_timeout(Duration::from_secs(4))
        .timeout(Duration::from_secs(10))
        .build()?
        .get(ENDPOINT)
        .header("Accept", "application/vnd.github+json")
        .send()?
        .error_for_status()?;
    decode(response)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Preferences {
    pub automatic: bool,
    latest: Option<String>,
    checked_ms: Option<u64>,
    failed_ms: Option<u64>,
}
impl Default for Preferences {
    fn default() -> Self {
        Self {
            automatic: true,
            latest: None,
            checked_ms: None,
            failed_ms: None,
        }
    }
}
impl Preferences {
    pub fn available(&self) -> Option<&str> {
        let tag = self.latest.as_deref()?;
        let v = parse_tag(tag).ok()?;
        v.cmp_precedence(&Version::parse(CURRENT).ok()?)
            .is_gt()
            .then_some(tag)
    }
    pub fn next_check(&self, now: u64) -> Option<Duration> {
        if !self.automatic {
            return None;
        }
        let (at, period) = if self.failed_ms.is_some() {
            (self.failed_ms, HOUR)
        } else {
            (self.checked_ms, DAY)
        };
        let wait = at
            .and_then(|t| now.checked_sub(t))
            .map_or(0, |elapsed| period.saturating_sub(elapsed));
        Some(Duration::from_millis(wait))
    }
    pub fn record(&mut self, now: u64, result: Result<String>) {
        match result {
            Ok(tag) => {
                self.latest = Some(tag);
                self.checked_ms = Some(now);
                self.failed_ms = None;
            }
            Err(_) => self.failed_ms = Some(now),
        }
    }
    pub fn status(&self, now: u64) -> String {
        if self.failed_ms.is_some() {
            return "GitHub is unavailable. Local work can continue.".into();
        }
        if let Some(tag) = self.available() {
            return format!("Version {tag} is available.");
        }
        let Some(t) = self.checked_ms else {
            return "No update check yet.".into();
        };
        match now.saturating_sub(t) / 60_000 {
            0 => "Up to date at the last check, just now.".into(),
            n if n < 60 => format!("No update found {n} min ago."),
            n => format!("No update found {} h ago.", n / 60),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ignores_preview_and_malformed_versions() {
        let bad = [
            r#"{"tag_name":"v3.1.0-rc.2","draft":false,"prerelease":false}"#,
            r#"{"tag_name":"v3.1.0","draft":true,"prerelease":false}"#,
            r#"{"tag_name":"v3.1.0","draft":false,"prerelease":true}"#,
            r#"{"tag_name":"https://other.invalid/","draft":false,"prerelease":false}"#,
        ];
        for input in bad {
            assert!(decode(input.as_bytes()).is_err());
        }
        let good=br#"{"tag_name":"v0.10.1","draft":false,"prerelease":false,"html_url":"https://other.invalid/"}"#;
        assert_eq!(decode(&good[..]).unwrap(), "0.10.1");
        let mut prefs = Preferences::default();
        for v in ["0.0.1", CURRENT, &format!("{CURRENT}+local")] {
            prefs.record(1, Ok(v.to_owned()));
            assert_eq!(prefs.available(), None);
        }
    }
    #[test]
    fn restart_and_offline_backoff() {
        let mut p = Preferences::default();
        assert_eq!(p.next_check(7), Some(Duration::ZERO));
        p.record(7, Ok("99.1.2".into()));
        let mut p: Preferences = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(p.next_check(7), Some(Duration::from_millis(DAY)));
        assert_eq!(p.next_check(7 + DAY), Some(Duration::ZERO));
        assert_eq!(p.next_check(5), Some(Duration::ZERO));
        p.record(7 + DAY, Err(anyhow::anyhow!("offline")));
        assert_eq!(p.next_check(7 + DAY), Some(Duration::from_millis(HOUR)));
        assert_eq!(p.available(), Some("99.1.2"));
        p.automatic = false;
        assert_eq!(p.next_check(8 * DAY), None);
    }
}

#[test]
#[ignore = "Check the published GitHub release over HTTPS"]
fn live_update_endpoint() -> Result<()> {
    let tag = check()?;
    eprintln!("Published release {tag}");
    let mut before = Preferences::default();
    before.record(1, Ok(tag.clone()));
    assert_eq!(before.next_check(2), Some(Duration::from_millis(DAY - 1)));
    ensure!(
        parse_tag(&tag)?
            .cmp_precedence(&parse_tag("0.1.0")?)
            .is_gt(),
        "No post-0.1.0 release"
    );
    Ok(())
}
