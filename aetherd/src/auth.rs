//! API tokens and the TLS identity for the network listener.
//!
//! The local Unix socket is protected by file permissions and needs no
//! token. Every request on the network listener must carry a bearer token.
//! Only SHA-256 hashes of tokens are stored.

use std::fs;
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::events::now_ms;

#[derive(Clone, Serialize, Deserialize)]
struct TokenRecord {
    label: String,
    sha256: String,
    created_ms: u64,
}

#[derive(Serialize)]
pub struct TokenInfo {
    pub label: String,
    pub created_ms: u64,
}

pub struct Auth {
    path: PathBuf,
    tokens: Mutex<Vec<TokenRecord>>,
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
        Ok(Self { path, tokens: Mutex::new(tokens) })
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

    /// Create a token. The returned value is shown once and never stored.
    pub fn create(&self, label: &str) -> Result<String, String> {
        let label_ok = (1..=64).contains(&label.len())
            && label.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'));
        if !label_ok {
            return Err("label must be 1-64 characters of letters, digits, '-', '_' or '.'".into());
        }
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
        Ok(true)
    }

    pub fn list(&self) -> Vec<TokenInfo> {
        self.tokens()
            .iter()
            .map(|t| TokenInfo { label: t.label.clone(), created_ms: t.created_ms })
            .collect()
    }

    pub fn verify(&self, token: &str) -> bool {
        let candidate = hash(token);
        // Check every record so timing does not depend on which one matches.
        self.tokens()
            .iter()
            .fold(false, |ok, t| ok | constant_time_eq(t.sha256.as_bytes(), candidate.as_bytes()))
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
        assert!(!auth.verify("anything"), "no tokens, nothing verifies");
        assert!(!auth.verify(""));

        let token = auth.create("phone").unwrap();
        assert!(token.starts_with("aeth_") && token.len() == 5 + 64);
        assert!(auth.verify(&token));
        assert!(!auth.verify(&token[..token.len() - 1]), "truncated token");
        assert!(!auth.verify(&format!("{token}0")), "extended token");
        assert!(auth.create("phone").is_err(), "duplicate label");
        assert!(auth.create("").is_err());
        assert!(auth.create("bad label").is_err());

        // Only the hash is on disk, in a file readable by its owner alone.
        let stored = fs::read_to_string(&path).unwrap();
        assert!(!stored.contains(&token));
        assert_eq!(fs::metadata(&path).unwrap().permissions().mode() & 0o777, 0o600);

        let reloaded = Auth::load(path.clone()).unwrap();
        assert!(reloaded.verify(&token));
        assert_eq!(reloaded.list().len(), 1);

        assert_eq!(reloaded.revoke("phone"), Ok(true));
        assert_eq!(reloaded.revoke("phone"), Ok(false));
        assert!(!reloaded.verify(&token));
        assert!(!Auth::load(path).unwrap().verify(&token), "revocation is persisted");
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
