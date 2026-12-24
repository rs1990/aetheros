//! Pairing a new device (a phone, a browser) with the machine.
//!
//! The operator starts a pairing on the machine (`aether pair`), which
//! shows a one-time code as a QR code. The device presents the code once,
//! over the network and without a token, and gets a token of its own.
//! A code is valid for a few minutes and for one use; one pairing can be
//! in progress at a time, and wrong guesses end it.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How long a code can be used.
pub const VALID_FOR: Duration = Duration::from_secs(300);
/// Wrong codes after which the pairing in progress is abandoned.
const MAX_FAILURES: u32 = 5;

/// What the device gets when it presents the code.
#[derive(Clone, Debug, PartialEq)]
pub struct Grant {
    pub label: String,
    pub scopes: Vec<String>,
}

struct Pending {
    code: String,
    grant: Grant,
    until: Instant,
    failures: u32,
}

#[derive(Default)]
pub struct Pairing {
    pending: Mutex<Option<Pending>>,
}

#[derive(Debug, PartialEq)]
pub enum Refused {
    /// Nothing to pair with: never started, used, expired or abandoned.
    NotInProgress,
    WrongCode,
}

fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

impl Pairing {
    fn pending(&self) -> std::sync::MutexGuard<'_, Option<Pending>> {
        self.pending.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Begin a pairing and return its code. Replaces one in progress.
    pub fn start(&self, grant: Grant) -> Result<String, String> {
        self.start_at(grant, Instant::now())
    }

    fn start_at(&self, grant: Grant, now: Instant) -> Result<String, String> {
        let mut secret = [0u8; 16];
        getrandom::getrandom(&mut secret).map_err(|e| format!("random source: {e}"))?;
        let code: String = secret.iter().map(|b| format!("{b:02x}")).collect();
        let until = now + VALID_FOR;
        *self.pending() = Some(Pending { code: code.clone(), grant, until, failures: 0 });
        Ok(code)
    }

    /// Use up the code. Succeeds once.
    pub fn redeem(&self, code: &str) -> Result<Grant, Refused> {
        self.redeem_at(code, Instant::now())
    }

    fn redeem_at(&self, code: &str, now: Instant) -> Result<Grant, Refused> {
        let mut pending = self.pending();
        let Some(current) = pending.as_mut().filter(|current| now < current.until) else {
            *pending = None;
            return Err(Refused::NotInProgress);
        };
        if same(current.code.as_bytes(), code.as_bytes()) {
            return Ok(pending.take().expect("checked above").grant);
        }
        current.failures += 1;
        if current.failures >= MAX_FAILURES {
            *pending = None;
        }
        Err(Refused::WrongCode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn grant() -> Grant {
        Grant { label: "phone".into(), scopes: vec!["admin".into()] }
    }

    #[test]
    fn a_code_works_once_and_only_while_valid() {
        let pairing = Pairing::default();
        assert_eq!(pairing.redeem("anything"), Err(Refused::NotInProgress));
        let code = pairing.start(grant()).unwrap();
        assert_eq!(code.len(), 32);
        assert_eq!(pairing.redeem(&code), Ok(grant()));
        assert_eq!(pairing.redeem(&code), Err(Refused::NotInProgress), "used up");

        // A new pairing replaces the one in progress.
        let first = pairing.start(grant()).unwrap();
        let second = pairing.start(grant()).unwrap();
        assert_ne!(first, second);
        assert_eq!(pairing.redeem(&first), Err(Refused::WrongCode));
        assert_eq!(pairing.redeem(&second), Ok(grant()));

        let start = Instant::now();
        let code = pairing.start_at(grant(), start).unwrap();
        let late = start + VALID_FOR;
        assert_eq!(pairing.redeem_at(&code, late), Err(Refused::NotInProgress), "expired");
        let code = pairing.start_at(grant(), start).unwrap();
        assert_eq!(pairing.redeem_at(&code, late - Duration::from_secs(1)), Ok(grant()));
    }

    #[test]
    fn wrong_guesses_end_the_pairing() {
        let pairing = Pairing::default();
        let code = pairing.start(grant()).unwrap();
        for _ in 0..MAX_FAILURES {
            assert_eq!(pairing.redeem("0".repeat(32).as_str()), Err(Refused::WrongCode));
        }
        assert_eq!(pairing.redeem(&code), Err(Refused::NotInProgress), "abandoned");
        // Fewer wrong guesses leave it usable.
        let code = pairing.start(grant()).unwrap();
        for wrong in ["", "x", &code[..31]] {
            assert_eq!(pairing.redeem(wrong), Err(Refused::WrongCode));
        }
        assert_eq!(pairing.redeem(&code), Ok(grant()));
    }
}
