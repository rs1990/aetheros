//! Agent manifest: what to run and what it is allowed to use.
//!
//! ```toml
//! name = "researcher"
//! description = "Finds and summarises sources."   # optional; shown to other systems
//! exec = ["/usr/bin/aether-agent"]
//!
//! [limits]
//! memory_mb = 256
//! cpu_percent = 100      # of one core
//! pids = 64
//! tmp_mb = 64
//!
//! [network]
//! allow = ["api.example.com:443", "*.example.org:443"]
//!
//! [peers]
//! allow = ["files"]      # other AI systems whose tools it may call
//!
//! [env]
//! MODE = "fast"
//! ```
//!
//! Anything not granted is denied: an agent with no `network.allow` entries
//! has no network access at all.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub name: String,
    /// What the agent does, for those who may give it tasks.
    #[serde(default)]
    pub description: String,
    pub exec: Vec<String>,
    #[serde(default)]
    pub limits: Limits,
    #[serde(default)]
    pub network: Network,
    #[serde(default)]
    pub models: Models,
    #[serde(default)]
    pub store: StoreSpaces,
    #[serde(default)]
    pub peers: PeerAccess,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Limits {
    pub memory_mb: u64,
    /// Percent of one CPU core; 200 means two full cores.
    pub cpu_percent: u32,
    pub pids: u32,
    /// Size of the agent's private `/tmp`; counted against `memory_mb`.
    pub tmp_mb: u64,
}

impl Default for Limits {
    fn default() -> Self {
        Self { memory_mb: 256, cpu_percent: 100, pids: 64, tmp_mb: 64 }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Network {
    /// `host:port` or `*.domain:port`. The port defaults to 443.
    pub allow: Vec<String>,
}

/// Which models the agent may use, through `http://aether/v1` in its sandbox.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Models {
    /// Aliases or models the agent may use. Empty: no model access.
    pub allow: Vec<String>,
    /// Tokens (input plus output) the agent may use in one run; 0 means no limit.
    pub token_budget: u64,
    /// Name the agent asks for -> alias or model it gets instead.
    pub map: BTreeMap<String, String>,
}

/// Namespaces of the semantic store the agent may use, through
/// `http://aether/v1/store` in its sandbox. Writing does not imply reading.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct StoreSpaces {
    pub read: Vec<String>,
    pub write: Vec<String>,
}

/// Other AI systems (registered with `aether peer add`) whose tools the
/// agent may call, through `http://aether/v1/peers` in its sandbox.
#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct PeerAccess {
    pub allow: Vec<String>,
}

impl Manifest {
    pub fn parse(text: &str) -> Result<Self, String> {
        let manifest: Manifest = toml::from_str(text).map_err(|e| e.message().to_owned())?;
        manifest.validate()?;
        Ok(manifest)
    }

    fn validate(&self) -> Result<(), String> {
        if !valid_name(&self.name) {
            return Err(
                "name must be 1-32 characters of a-z, 0-9 or '-', starting with a letter".into()
            );
        }
        if self.description.len() > 1000 {
            return Err("description must be at most 1000 bytes".into());
        }
        match self.exec.first() {
            None => return Err("exec must not be empty".into()),
            Some(program) if !program.starts_with('/') => {
                return Err("exec[0] must be an absolute path".into())
            }
            Some(_) => {}
        }
        if self.exec.iter().any(|a| a.contains('\0')) {
            return Err("exec arguments must not contain NUL".into());
        }
        let l = &self.limits;
        check_range("limits.memory_mb", l.memory_mb, 8, 1 << 20)?;
        check_range("limits.cpu_percent", l.cpu_percent.into(), 1, 6400)?;
        check_range("limits.pids", l.pids.into(), 1, 4096)?;
        check_range("limits.tmp_mb", l.tmp_mb, 1, l.memory_mb)?;
        for (key, value) in &self.env {
            let key_ok = !key.is_empty()
                && !key.starts_with(|c: char| c.is_ascii_digit())
                && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            if !key_ok || value.contains('\0') {
                return Err(format!("env: invalid variable '{key}'"));
            }
        }
        let m = &self.models;
        let name_ok = |n: &String| {
            (1..=64).contains(&n.len())
                && n.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        };
        if m.allow.len() > 32 || m.map.len() > 32 {
            return Err("models: at most 32 entries".into());
        }
        if !m.allow.iter().chain(m.map.keys()).chain(m.map.values()).all(name_ok) {
            return Err("models: invalid model or alias name".into());
        }
        if let Some(target) = m.map.values().find(|target| !m.allow.contains(target)) {
            return Err(format!("models.map: '{target}' is not in models.allow"));
        }
        let spaces = &self.store;
        if spaces.read.len() > 32 || spaces.write.len() > 32 {
            return Err("store: at most 32 namespaces".into());
        }
        if let Some(bad) =
            spaces.read.iter().chain(&spaces.write).find(|ns| !crate::store::valid_namespace(ns))
        {
            return Err(format!("store: '{bad}' is not a namespace name"));
        }
        let peers = &self.peers.allow;
        if peers.len() > 16 {
            return Err("peers: at most 16 entries".into());
        }
        if let Some(bad) = peers.iter().find(|name| !crate::peers::valid_peer_name(name)) {
            return Err(format!("peers: '{bad}' is not a peer name"));
        }
        self.host_rules().map(|_| ())
    }

    pub fn host_rules(&self) -> Result<Vec<HostRule>, String> {
        self.network.allow.iter().map(|s| HostRule::parse(s)).collect()
    }
}

fn valid_name(name: &str) -> bool {
    (1..=32).contains(&name.len())
        && name.starts_with(|c: char| c.is_ascii_lowercase())
        && name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

fn check_range(what: &str, value: u64, min: u64, max: u64) -> Result<(), String> {
    if (min..=max).contains(&value) {
        Ok(())
    } else {
        Err(format!("{what} must be between {min} and {max}"))
    }
}

/// One allowed network destination.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostRule {
    /// Lower-case host, or the domain suffix (without `*.`) for a wildcard.
    host: String,
    wildcard: bool,
    port: u16,
}

impl HostRule {
    pub fn parse(spec: &str) -> Result<Self, String> {
        let bad = || format!("network.allow: invalid entry '{spec}'");
        let (host, port) = split_host_port(spec, 443).ok_or_else(bad)?;
        let (host, wildcard) = match host.strip_prefix("*.") {
            Some(domain) => (domain, true),
            None => (host.as_str(), false),
        };
        let host_ok = !host.is_empty()
            && host.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':'))
            && !host.starts_with('.')
            && !host.ends_with('.');
        if !host_ok || port == 0 {
            return Err(bad());
        }
        Ok(Self { host: host.to_owned(), wildcard, port })
    }

    fn matches(&self, host: &str, port: u16) -> bool {
        if port != self.port {
            return false;
        }
        if self.wildcard {
            // `*.example.org` covers subdomains only, not `example.org` itself.
            host.strip_suffix(self.host.as_str()).is_some_and(|rest| rest.ends_with('.'))
        } else {
            host == self.host
        }
    }
}

/// Whether any rule allows `host:port`. Host comparison ignores case.
pub fn allows(rules: &[HostRule], host: &str, port: u16) -> bool {
    let host = host.to_ascii_lowercase();
    rules.iter().any(|r| r.matches(&host, port))
}

/// Split `host`, `host:port` or `[v6]:port` into a lower-case host and port.
pub fn split_host_port(spec: &str, default_port: u16) -> Option<(String, u16)> {
    let (host, port) = if let Some(rest) = spec.strip_prefix('[') {
        let (host, after) = rest.split_once(']')?;
        match after.strip_prefix(':') {
            Some(port) => (host, port.parse().ok()?),
            None if after.is_empty() => (host, default_port),
            None => return None,
        }
    } else {
        match spec.rsplit_once(':') {
            // More than one colon without brackets is a bare IPv6 address.
            Some((host, _)) if host.contains(':') => (spec, default_port),
            Some((host, port)) => (host, port.parse().ok()?),
            None => (spec, default_port),
        }
    };
    (!host.is_empty()).then(|| (host.to_ascii_lowercase(), port))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MINIMAL: &str = "name = \"a\"\nexec = [\"/bin/true\"]\n";

    #[test]
    fn minimal_manifest_gets_defaults() {
        let m = Manifest::parse(MINIMAL).unwrap();
        assert_eq!(m.limits, Limits::default());
        assert!(m.network.allow.is_empty());
        assert!(m.env.is_empty());
    }

    #[test]
    fn full_manifest() {
        let m = Manifest::parse(
            r#"
            name = "researcher-2"
            exec = ["/bin/sh", "-c", "echo hi"]
            [limits]
            memory_mb = 64
            pids = 16
            [network]
            allow = ["API.example.com", "*.example.org:8443"]
            [env]
            MODE = "fast"
            "#,
        )
        .unwrap();
        assert_eq!(m.limits.memory_mb, 64);
        assert_eq!(m.limits.cpu_percent, 100, "unset limits keep their defaults");
        let rules = m.host_rules().unwrap();
        assert!(allows(&rules, "api.example.com", 443));
        assert!(allows(&rules, "a.b.example.org", 8443));
        assert_eq!(m.env["MODE"], "fast");
    }

    #[test]
    fn rejects_bad_manifests() {
        let cases = [
            ("exec = [\"/bin/true\"]", "missing name"),
            ("name = \"A\"\nexec = [\"/bin/true\"]", "upper-case name"),
            ("name = \"1a\"\nexec = [\"/bin/true\"]", "name starts with digit"),
            ("name = \"a/b\"\nexec = [\"/bin/true\"]", "path in name"),
            ("name = \"\"\nexec = [\"/bin/true\"]", "empty name"),
            ("name = \"a\"\nexec = []", "empty exec"),
            ("name = \"a\"\nexec = [\"true\"]", "relative exec"),
            ("name = \"a\"\nexec = [\"/bin/true\"]\nextra = 1", "unknown field"),
            ("name = \"a\"\nexec = [\"/bin/true\"]\n[limits]\nmemory_mb = 7", "memory too low"),
            ("name = \"a\"\nexec = [\"/bin/true\"]\n[limits]\npids = 0", "zero pids"),
            (
                "name = \"a\"\nexec = [\"/bin/true\"]\n[limits]\nmemory_mb = 16\ntmp_mb = 17",
                "tmp larger than memory",
            ),
            ("name = \"a\"\nexec = [\"/bin/true\"]\n[limits]\nnope = 1", "unknown limit"),
            ("name = \"a\"\nexec = [\"/bin/true\"]\n[network]\nallow = [\"\"]", "empty host"),
            ("name = \"a\"\nexec = [\"/bin/true\"]\n[network]\nallow = [\"h:0\"]", "port zero"),
            ("name = \"a\"\nexec = [\"/bin/true\"]\n[network]\nallow = [\"h:x\"]", "bad port"),
            ("name = \"a\"\nexec = [\"/bin/true\"]\n[network]\nallow = [\"a b:1\"]", "bad host"),
            ("name = \"a\"\nexec = [\"/bin/true\"]\n[env]\n\"1X\" = \"v\"", "bad env key"),
            ("not toml at all [", "syntax error"),
        ];
        for (text, why) in cases {
            assert!(Manifest::parse(text).is_err(), "should reject: {why}");
        }
    }

    #[test]
    fn name_length_boundary() {
        let ok = format!("name = \"{}\"\nexec = [\"/bin/true\"]", "a".repeat(32));
        let too_long = format!("name = \"{}\"\nexec = [\"/bin/true\"]", "a".repeat(33));
        assert!(Manifest::parse(&ok).is_ok());
        assert!(Manifest::parse(&too_long).is_err());
    }

    #[test]
    fn host_rules_match_exactly() {
        let rules = [
            HostRule::parse("example.com:443").unwrap(),
            HostRule::parse("*.example.org:80").unwrap(),
            HostRule::parse("10.0.2.2:8000").unwrap(),
        ];
        assert!(allows(&rules, "example.com", 443));
        assert!(allows(&rules, "EXAMPLE.com", 443), "case-insensitive");
        assert!(!allows(&rules, "example.com", 80), "port must match");
        assert!(!allows(&rules, "evil-example.com", 443), "no suffix match on exact rules");
        assert!(!allows(&rules, "sub.example.com", 443), "exact rule excludes subdomains");
        assert!(allows(&rules, "a.example.org", 80));
        assert!(!allows(&rules, "example.org", 80), "wildcard excludes the bare domain");
        assert!(!allows(&rules, "notexample.org", 80), "wildcard needs a dot boundary");
        assert!(allows(&rules, "10.0.2.2", 8000));
        assert!(!allows(&[], "example.com", 443), "no rules, no access");
    }

    #[test]
    fn host_port_splitting() {
        assert_eq!(split_host_port("Host:80", 443), Some(("host".into(), 80)));
        assert_eq!(split_host_port("host", 443), Some(("host".into(), 443)));
        assert_eq!(split_host_port("[::1]:80", 443), Some(("::1".into(), 80)));
        assert_eq!(split_host_port("[::1]", 443), Some(("::1".into(), 443)));
        assert_eq!(split_host_port("::1", 443), Some(("::1".into(), 443)));
        assert_eq!(split_host_port("host:", 443), None);
        assert_eq!(split_host_port("host:99999", 443), None);
        assert_eq!(split_host_port("", 443), None);
        assert_eq!(split_host_port("[::1]x", 443), None);
    }

    #[test]
    fn store_section() {
        let base = "name = \"a\"\nexec = [\"/bin/true\"]\n";
        assert_eq!(Manifest::parse(base).unwrap().store, StoreSpaces::default());
        let text =
            format!("{base}[store]\nread = [\"notes\", \"shared-1\"]\nwrite = [\"notes\"]\n");
        let spaces = Manifest::parse(&text).unwrap().store;
        assert_eq!((spaces.read.len(), spaces.write.as_slice()), (2, &["notes".to_owned()][..]));
        for bad in [
            "[store]\nread = [\"Notes\"]",
            "[store]\nwrite = [\"\"]",
            "[store]\nwrite = [\"a/b\"]",
            "[store]\nother = 1",
        ] {
            assert!(Manifest::parse(&format!("{base}{bad}\n")).is_err(), "{bad}");
        }
    }

    #[test]
    fn models_section() {
        let base = "name = \"a\"\nexec = [\"/bin/true\"]\n";
        assert_eq!(
            Manifest::parse(base).unwrap().models,
            Models::default(),
            "no access by default"
        );
        let text = format!(
            "{base}[models]\nallow = [\"default\", \"fast\"]\ntoken_budget = 5000\n\
             [models.map]\ndefault = \"fast\"\n"
        );
        let models = Manifest::parse(&text).unwrap().models;
        assert_eq!(models.allow, ["default", "fast"]);
        assert_eq!(models.token_budget, 5000);
        assert_eq!(models.map["default"], "fast");
        for bad in [
            "[models]\nallow = [\"a b\"]",
            "[models]\nallow = [\"\"]",
            "[models]\nallow = [\"x\"]\n[models.map]\ndefault = \"y\"",
            "[models]\nallow = [\"x\"]\ntoken_budget = -1",
            "[models]\nallow = [\"x\"]\nextra = 1",
        ] {
            assert!(Manifest::parse(&format!("{base}{bad}")).is_err(), "{bad}");
        }
    }
}
