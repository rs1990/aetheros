//! API tokens and the TLS identity for the network listener.
//!
//! The local Unix socket is protected by file permissions and needs no
//! token. Every request on the network listener must carry a bearer token.
//! Only SHA-256 hashes of tokens are stored.
//!
//! A token stands for one peer: a phone, a dashboard, another AI system.
//! It carries scopes, which say what the peer may do, and optionally a
//! limit on requests per minute.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::events::now_ms;

/// What a token can be allowed to do. `admin` includes all the others and
/// everything they do not cover (starting agents from any manifest,
/// changing configuration).
pub const SCOPES: [&str; 6] =
    ["admin", "models", "store.read", "store.write", "agents.read", "agents.run"];

fn admin() -> Vec<String> {
    vec!["admin".to_owned()]
}

#[derive(Clone, Serialize, Deserialize)]
struct TokenRecord {
    label: String,
    sha256: String,
    created_ms: u64,
    /// Tokens made before scopes existed had full control.
    #[serde(default = "admin")]
    scopes: Vec<String>,
    /// Requests per minute; 0 means no limit.
    #[serde(default)]
    rate_per_min: u32,
}

#[derive(Serialize)]
pub struct TokenInfo {
    pub label: String,
    pub created_ms: u64,
    pub scopes: Vec<String>,
    pub rate_per_min: u32,
}

/// The holder of a valid token.
#[derive(Clone, Debug, PartialEq)]
pub struct Peer {
    pub label: String,
    pub scopes: Vec<String>,
    pub rate_per_min: u32,
}

impl Peer {
    pub fn allows(&self, scope: &str) -> bool {
        self.scopes.iter().any(|s| s == scope || s == "admin")
    }
}

/// Requests a peer may still make: at most `rate_per_min` at once, refilled
/// evenly over a minute.
struct Allowance {
    left: f64,
    at: Instant,
}

pub struct Auth {
    path: PathBuf,
    tokens: Mutex<Vec<TokenRecord>>,
    allowances: Mutex<HashMap<String, Allowance>>,
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hash(token: &str) -> String {
    hex(&Sha256::digest(token.as_bytes()))
}

/// Compare without leaking, through timing, how many leading bytes match.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Write a file that only root can read, replacing it atomically.
pub fn write_private(path: &Path, contents: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    let mut file =
        fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
    file.write_all(contents)?;
    file.sync_all()?;
    fs::rename(tmp, path)
}

/// Create a directory only root can enter, or tighten an existing one.
pub fn write_private_dir(path: &Path) -> std::io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::create_dir_all(path)?;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))
}

impl Auth {
    /// Load tokens from `path`; a missing file means no tokens yet.
    pub fn load(path: PathBuf) -> std::io::Result<Self> {
        let tokens = match fs::read(&path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(std::io::Error::other)?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Vec::new(),
            Err(e) => return Err(e),
        };
        Ok(Self { path, tokens: Mutex::new(tokens), allowances: Mutex::default() })
    }

    fn tokens(&self) -> std::sync::MutexGuard<'_, Vec<TokenRecord>> {
        self.tokens.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn save(&self, tokens: &[TokenRecord]) -> std::io::Result<()> {
        write_private(
            &self.path,
            &serde_json::to_vec_pretty(tokens).map_err(std::io::Error::other)?,
        )
    }

    /// Whether a token with this label and these scopes could be created now.
    pub fn check_new(&self, label: &str, scopes: &[String]) -> Result<(), String> {
        let label_ok = (1..=64).contains(&label.len())
            && label.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
        if !label_ok {
            return Err("label must be 1-64 characters of letters, digits, '-', '_' or '.'".into());
        }
        if scopes.is_empty() {
            return Err("a token needs at least one scope".into());
        }
        if let Some(unknown) = scopes.iter().find(|s| !SCOPES.contains(&s.as_str())) {
            return Err(format!("unknown scope '{unknown}'; scopes are: {}", SCOPES.join(", ")));
        }
        if self.tokens().iter().any(|t| t.label == label) {
            return Err(format!("a token labelled '{label}' already exists"));
        }
        Ok(())
    }

    /// Create a token. The returned value is shown once and never stored.
    pub fn create(
        &self,
        label: &str,
        scopes: &[String],
        rate_per_min: u32,
    ) -> Result<String, String> {
        self.check_new(label, scopes)?;
        let mut tokens = self.tokens();
        if tokens.iter().any(|t| t.label == label) {
            return Err(format!("a token labelled '{label}' already exists"));
        }
        let mut secret = [0u8; 32];
        getrandom::getrandom(&mut secret).map_err(|e| format!("random source: {e}"))?;
        let token = format!("aeth_{}", hex(&secret));
        tokens.push(TokenRecord {
            label: label.to_owned(),
            sha256: hash(&token),
            created_ms: now_ms(),
            scopes: scopes.to_vec(),
            rate_per_min,
        });
        if let Err(e) = self.save(&tokens) {
            tokens.pop();
            return Err(format!("save tokens: {e}"));
        }
        Ok(token)
    }

    pub fn revoke(&self, label: &str) -> Result<bool, String> {
        let mut tokens = self.tokens();
        let before = tokens.len();
        let kept: Vec<TokenRecord> = tokens.iter().filter(|t| t.label != label).cloned().collect();
        if kept.len() == before {
            return Ok(false);
        }
        self.save(&kept).map_err(|e| format!("save tokens: {e}"))?;
        *tokens = kept;
        self.allowances.lock().unwrap_or_else(|e| e.into_inner()).remove(label);
        Ok(true)
    }

    pub fn list(&self) -> Vec<TokenInfo> {
        self.tokens()
            .iter()
            .map(|t| TokenInfo {
                label: t.label.clone(),
                created_ms: t.created_ms,
                scopes: t.scopes.clone(),
                rate_per_min: t.rate_per_min,
            })
            .collect()
    }

    /// Whose token this is, if it is valid.
    pub fn verify(&self, token: &str) -> Option<Peer> {
        let candidate = hash(token);
        // Check every record so timing does not depend on which one matches.
        self.tokens().iter().fold(None, |found, t| {
            match constant_time_eq(t.sha256.as_bytes(), candidate.as_bytes()) {
                true => Some(Peer {
                    label: t.label.clone(),
                    scopes: t.scopes.clone(),
                    rate_per_min: t.rate_per_min,
                }),
                false => found,
            }
        })
    }

    /// Count one request by `peer` against its rate limit. Refused with the
    /// seconds to wait when the peer has used up its allowance.
    pub fn admit(&self, peer: &Peer) -> Result<(), u64> {
        self.admit_at(peer, Instant::now())
    }

    fn admit_at(&self, peer: &Peer, now: Instant) -> Result<(), u64> {
        if peer.rate_per_min == 0 {
            return Ok(());
        }
        let full = f64::from(peer.rate_per_min);
        let per_second = full / 60.0;
        let mut allowances = self.allowances.lock().unwrap_or_else(|e| e.into_inner());
        let allowance =
            allowances.entry(peer.label.clone()).or_insert(Allowance { left: full, at: now });
        let gained = now.saturating_duration_since(allowance.at).as_secs_f64() * per_second;
        allowance.left = (allowance.left + gained).min(full);
        allowance.at = now;
        if allowance.left < 1.0 {
            return Err(((1.0 - allowance.left) / per_second).ceil() as u64);
        }
        allowance.left -= 1.0;
        Ok(())
    }
}

/// Load the TLS certificate and key from `dir`, creating a self-signed
/// pair on first use. Returns the server configuration and the SHA-256
/// fingerprint of the certificate, which clients pin when pairing.
pub fn tls_config(
    dir: &Path,
    hostname: &str,
) -> Result<(Arc<rustls::ServerConfig>, String), String> {
    let (cert_path, key_path) = (dir.join("tls.crt"), dir.join("tls.key"));
    if !cert_path.exists() || !key_path.exists() {
        let names = vec![hostname.to_owned(), "localhost".to_owned()];
        let generated = rcgen::generate_simple_self_signed(names)
            .map_err(|e| format!("generate certificate: {e}"))?;
        write_private(&key_path, generated.key_pair.serialize_pem().as_bytes())
            .map_err(|e| format!("write TLS key: {e}"))?;
        write_private(&cert_path, generated.cert.pem().as_bytes())
            .map_err(|e| format!("write TLS certificate: {e}"))?;
    }
    let cert = CertificateDer::from_pem_file(&cert_path)
        .map_err(|e| format!("read TLS certificate: {e}"))?;
    let key = PrivateKeyDer::from_pem_file(&key_path).map_err(|e| format!("read TLS key: {e}"))?;
    let fingerprint = hex(&Sha256::digest(cert.as_ref()));
    // ring keeps the static musl build small and free of cmake; rustls marks
    // it deprecated only for lacking post-quantum key exchange.
    #[allow(deprecated)]
    let mut config = rustls::ServerConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .map_err(|e| format!("TLS versions: {e}"))?
    .with_no_client_auth()
    .with_single_cert(vec![cert], key)
    .map_err(|e| format!("TLS identity: {e}"))?;
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok((Arc::new(config), fingerprint))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;
    use std::time::Duration;

    fn temp(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("aether-auth-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn tokens_verify_persist_and_revoke() {
        let dir = temp("tokens");
        let path = dir.join("tokens.json");
        let auth = Auth::load(path.clone()).unwrap();
        assert!(auth.verify("anything").is_none(), "no tokens, nothing verifies");
        assert!(auth.verify("").is_none());

        let token = auth.create("phone", &admin(), 0).unwrap();
        assert!(token.starts_with("aeth_") && token.len() == 5 + 64);
        assert_eq!(auth.verify(&token).unwrap().label, "phone");
        assert!(auth.verify(&token[..token.len() - 1]).is_none(), "truncated token");
        assert!(auth.verify(&format!("{token}0")).is_none(), "extended token");
        assert!(auth.create("phone", &admin(), 0).is_err(), "duplicate label");
        assert!(auth.create("", &admin(), 0).is_err());
        assert!(auth.create("bad label", &admin(), 0).is_err());
        assert!(auth.create("nothing", &[], 0).is_err(), "no scopes");
        assert!(auth.create("typo", &["store.raed".to_owned()], 0).is_err(), "unknown scope");

        // Only the hash is on disk, in a file readable by its owner alone.
        let stored = fs::read_to_string(&path).unwrap();
        assert!(!stored.contains(&token));
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);

        let reloaded = Auth::load(path.clone()).unwrap();
        assert!(reloaded.verify(&token).is_some());
        assert_eq!(reloaded.list().len(), 1);

        assert_eq!(reloaded.revoke("phone"), Ok(true));
        assert_eq!(reloaded.revoke("phone"), Ok(false));
        assert!(reloaded.verify(&token).is_none());
        assert!(Auth::load(path).unwrap().verify(&token).is_none(), "revocation is persisted");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn scopes_limit_what_a_token_allows() {
        let dir = temp("scopes");
        let path = dir.join("tokens.json");
        // A token stored before scopes existed has full control.
        fs::write(&path, format!(r#"[{{"label":"old","sha256":"{}","created_ms":1}}]"#, hash("t")))
            .unwrap();
        let auth = Auth::load(path.clone()).unwrap();
        let old = auth.verify("t").unwrap();
        assert!(old.allows("admin") && old.allows("store.write") && old.rate_per_min == 0);

        let scopes = ["store.read".to_owned(), "models".to_owned()];
        let token = auth.create("reader", &scopes, 30).unwrap();
        let peer = Auth::load(path).unwrap().verify(&token).unwrap();
        assert_eq!((peer.label.as_str(), peer.rate_per_min), ("reader", 30));
        assert!(peer.allows("store.read") && peer.allows("models"));
        assert!(!peer.allows("store.write") && !peer.allows("admin") && !peer.allows("agents.run"));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn rate_limit_allows_a_burst_then_refills_evenly() {
        let dir = temp("rate");
        let auth = Auth::load(dir.join("tokens.json")).unwrap();
        let peer = |label: &str, rate| Peer {
            label: label.to_owned(),
            scopes: admin(),
            rate_per_min: rate,
        };
        let start = Instant::now();
        let limited = peer("limited", 6); // one every ten seconds
        for _ in 0..6 {
            assert_eq!(auth.admit_at(&limited, start), Ok(()));
        }
        assert_eq!(auth.admit_at(&limited, start), Err(10), "used up: wait for one request");
        assert_eq!(auth.admit_at(&limited, start + Duration::from_secs(4)), Err(6));
        assert_eq!(auth.admit_at(&limited, start + Duration::from_secs(10)), Ok(()));
        assert_eq!(auth.admit_at(&limited, start + Duration::from_secs(10)), Err(10));
        // A long pause never allows more than a minute's worth at once.
        let later = start + Duration::from_secs(3600);
        for _ in 0..6 {
            assert_eq!(auth.admit_at(&limited, later), Ok(()));
        }
        assert!(auth.admit_at(&limited, later).is_err());
        // Peers are counted separately, and 0 means no limit.
        assert_eq!(auth.admit_at(&peer("other", 1), later), Ok(()));
        for _ in 0..1000 {
            assert_eq!(auth.admit_at(&peer("free", 0), later), Ok(()));
        }
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn tls_identity_is_created_once_and_reused() {
        let dir = temp("tls");
        let (_, first) = tls_config(&dir, "aether").unwrap();
        assert_eq!(first.len(), 64);
        assert_eq!(fs::metadata(dir.join("tls.key")).unwrap().permissions().mode() & 0o777, 0o600);
        let (_, second) = tls_config(&dir, "aether").unwrap();
        assert_eq!(first, second, "existing certificate must be reused");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn constant_time_compare() {
        assert!(constant_time_eq(b"abc", b"abc"));
        assert!(!constant_time_eq(b"abc", b"abd"));
        assert!(!constant_time_eq(b"abc", b"ab"));
        assert!(constant_time_eq(b"", b""));
    }
}
