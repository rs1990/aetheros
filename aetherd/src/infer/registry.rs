//! Model registry: providers, models, and the aliases agents use.
//!
//! Agents and API clients name an alias (`default`, `fast`, `vision`,
//! `embed`, or any other), never a concrete model. An alias maps to an
//! ordered list of models: the first is used, the rest are fallbacks if it
//! is unavailable. Changing one alias retargets every caller on its next
//! request, with nothing restarted.
//!
//! ```toml
//! [providers.lab]
//! kind = "openai"                       # any OpenAI-compatible server,
//!                                       # or "anthropic" (base_url https://api.anthropic.com/v1)
//! base_url = "http://10.0.0.5:8080/v1"
//! secret = "lab"                        # optional: key in /data/secrets/providers/lab
//! max_concurrent = 4
//!
//! [models.small]
//! provider = "lab"
//! name = "qwen2.5-0.5b-instruct"        # the provider's name for it
//! input_cost = 0.0                      # optional, USD per million tokens
//! output_cost = 0.0
//!
//! [providers.here]                      # a model file on this machine, served by
//! kind = "local"                        # a model server aetherd starts on demand
//! context = 4096                        # optional: tokens of context per request
//! idle_unload_s = 600                   # optional: unload after this long unused (0 = never)
//!
//! [models.tiny]
//! provider = "here"
//! name = "qwen2.5-0.5b-instruct-q4_k_m.gguf"   # file in /data/models
//!
//! [aliases]
//! default = ["small"]
//! ```

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields, default)]
pub struct Registry {
    pub providers: BTreeMap<String, Provider>,
    pub models: BTreeMap<String, Model>,
    pub aliases: BTreeMap<String, Vec<String>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    /// Speaks the OpenAI chat-completions protocol.
    Openai,
    /// The Anthropic Messages API; requests and replies are translated.
    Anthropic,
    /// Model files on this machine. One model is loaded at a time per
    /// provider; asking for another loads it, then releases the first.
    Local,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Provider {
    pub kind: Kind,
    /// Without a trailing slash, e.g. `https://host/v1`. Not used by `local`.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub base_url: String,
    /// Name of the key file under `/data/secrets/providers`, if a key is needed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret: Option<String>,
    /// Requests sent to this provider at once; the rest wait in priority order.
    #[serde(default = "default_concurrency")]
    pub max_concurrent: u32,
    /// `local` only: context length per request, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<u32>,
    /// `local` only: seconds unused before the model is unloaded; 0 keeps it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub idle_unload_s: Option<u32>,
}

pub const DEFAULT_CONTEXT: u32 = 4096;
pub const DEFAULT_IDLE_UNLOAD_S: u32 = 600;

/// File names accepted for local models.
pub fn valid_model_file(name: &str) -> bool {
    valid_id(name) && name.len() > ".gguf".len() && name.ends_with(".gguf")
}

fn default_concurrency() -> u32 {
    4
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Model {
    pub provider: String,
    /// The provider's own name for the model.
    pub name: String,
    /// USD per million input tokens.
    #[serde(default)]
    pub input_cost: f64,
    /// USD per million output tokens.
    #[serde(default)]
    pub output_cost: f64,
    /// A model that produces embeddings instead of chat replies. A model
    /// server on this machine is started in embedding mode for it.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub embedding: bool,
}

/// One model an alias resolved to, with everything needed to call it.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub model_id: String,
    pub provider_id: String,
    pub model: Model,
    pub provider: Provider,
}

/// Names of providers, models, aliases and secrets.
pub fn valid_id(id: &str) -> bool {
    (1..=64).contains(&id.len())
        && id.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        && !id.starts_with('.')
}

impl Registry {
    pub fn parse(text: &str) -> Result<Self, String> {
        let registry: Registry = toml::from_str(text).map_err(|e| e.message().to_owned())?;
        registry.validate()?;
        Ok(registry)
    }

    pub fn to_toml(&self) -> String {
        toml::to_string(self).expect("registry serialises: maps of plain values")
    }

    pub fn validate(&self) -> Result<(), String> {
        for (id, provider) in &self.providers {
            if !valid_id(id) {
                return Err(format!("provider '{id}': invalid name"));
            }
            let url = &provider.base_url;
            if provider.kind == Kind::Local {
                if !url.is_empty() || provider.secret.is_some() {
                    return Err(format!(
                        "provider '{id}': a local provider has no base_url or secret"
                    ));
                }
                if provider.context.is_some_and(|c| !(256..=1_048_576).contains(&c)) {
                    return Err(format!(
                        "provider '{id}': context must be between 256 and 1048576"
                    ));
                }
                if provider.max_concurrent > 16 {
                    return Err(format!(
                        "provider '{id}': a local provider allows at most 16 at once"
                    ));
                }
            } else {
                let rest = url.strip_prefix("https://").or_else(|| url.strip_prefix("http://"));
                let url_ok = rest.is_some_and(|r| !r.is_empty() && !r.starts_with('/'))
                    && !url.ends_with('/')
                    && !url.contains(|c: char| c.is_whitespace() || c == '?' || c == '#');
                if !url_ok {
                    return Err(format!(
                        "provider '{id}': base_url must be http(s)://host[/path] without a trailing slash"
                    ));
                }
                if provider.context.is_some() || provider.idle_unload_s.is_some() {
                    return Err(format!(
                        "provider '{id}': context and idle_unload_s apply to local providers only"
                    ));
                }
            }
            if provider.secret.as_deref().is_some_and(|s| !valid_id(s)) {
                return Err(format!("provider '{id}': invalid secret name"));
            }
            if !(1..=256).contains(&provider.max_concurrent) {
                return Err(format!("provider '{id}': max_concurrent must be between 1 and 256"));
            }
        }
        for (id, model) in &self.models {
            if !valid_id(id) {
                return Err(format!("model '{id}': invalid name"));
            }
            let Some(provider) = self.providers.get(&model.provider) else {
                return Err(format!("model '{id}': unknown provider '{}'", model.provider));
            };
            if provider.kind == Kind::Local && !valid_model_file(&model.name) {
                return Err(format!(
                    "model '{id}': name must be a .gguf file name (letters, digits, '-', '_', '.')"
                ));
            }
            if model.name.is_empty() {
                return Err(format!("model '{id}': name must not be empty"));
            }
            let cost_ok = |c: f64| c.is_finite() && c >= 0.0;
            if !cost_ok(model.input_cost) || !cost_ok(model.output_cost) {
                return Err(format!("model '{id}': costs must be zero or positive"));
            }
        }
        for (alias, chain) in &self.aliases {
            if !valid_id(alias) {
                return Err(format!("alias '{alias}': invalid name"));
            }
            if self.models.contains_key(alias) {
                return Err(format!("alias '{alias}': a model already has this name"));
            }
            self.check_chain(alias, chain)?;
        }
        Ok(())
    }

    fn check_chain(&self, alias: &str, chain: &[String]) -> Result<(), String> {
        if chain.is_empty() || chain.len() > 8 {
            return Err(format!("alias '{alias}': needs between 1 and 8 models"));
        }
        for (i, model) in chain.iter().enumerate() {
            if !self.models.contains_key(model) {
                return Err(format!("alias '{alias}': unknown model '{model}'"));
            }
            if chain[..i].contains(model) {
                return Err(format!("alias '{alias}': model '{model}' is listed twice"));
            }
        }
        Ok(())
    }

    /// A copy of the registry with `alias` pointing at `chain`.
    pub fn with_alias(&self, alias: &str, chain: Vec<String>) -> Result<Self, String> {
        let mut next = self.clone();
        next.aliases.insert(alias.to_owned(), chain);
        next.validate()?;
        Ok(next)
    }

    /// The models to try, in order, for an alias or a model named directly.
    pub fn resolve(&self, name: &str) -> Option<Vec<Target>> {
        let direct = [name.to_owned()];
        let chain: &[String] = match self.aliases.get(name) {
            Some(chain) => chain,
            None if self.models.contains_key(name) => &direct,
            None => return None,
        };
        chain
            .iter()
            .map(|id| {
                let model = self.models.get(id)?;
                Some(Target {
                    model_id: id.clone(),
                    provider_id: model.provider.clone(),
                    model: model.clone(),
                    provider: self.providers.get(&model.provider)?.clone(),
                })
            })
            .collect()
    }
}

impl Model {
    /// Cost in USD of a request with these token counts.
    pub fn cost(&self, input_tokens: u64, output_tokens: u64) -> f64 {
        (input_tokens as f64 * self.input_cost + output_tokens as f64 * self.output_cost) / 1e6
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
        [providers.lab]
        kind = "openai"
        base_url = "http://10.0.0.5:8080/v1"

        [providers.cloud]
        kind = "openai"
        base_url = "https://api.example.com/v1"
        secret = "cloud"
        max_concurrent = 2

        [models.small]
        provider = "lab"
        name = "qwen-small"

        [models.big]
        provider = "cloud"
        name = "big-1"
        input_cost = 3.0
        output_cost = 15.0

        [aliases]
        default = ["small", "big"]
        fast = ["small"]
    "#;

    #[test]
    fn parses_and_resolves() {
        let r = Registry::parse(SAMPLE).unwrap();
        assert_eq!(r.providers["lab"].max_concurrent, 4, "default concurrency");
        let chain = r.resolve("default").unwrap();
        assert_eq!(chain.iter().map(|t| t.model_id.as_str()).collect::<Vec<_>>(), ["small", "big"]);
        assert_eq!(chain[1].provider.secret.as_deref(), Some("cloud"));
        assert_eq!(chain[1].model.name, "big-1");
        // A model can be named directly, without fallbacks.
        assert_eq!(r.resolve("big").unwrap().len(), 1);
        assert!(r.resolve("nope").is_none());
    }

    #[test]
    fn empty_registry_is_valid_and_resolves_nothing() {
        let r = Registry::parse("").unwrap();
        assert_eq!(r, Registry::default());
        assert!(r.resolve("default").is_none());
    }

    #[test]
    fn round_trips_through_toml() {
        let r = Registry::parse(SAMPLE).unwrap();
        assert_eq!(Registry::parse(&r.to_toml()).unwrap(), r);
    }

    #[test]
    fn switching_an_alias_is_validated_and_leaves_the_original_alone() {
        let r = Registry::parse(SAMPLE).unwrap();
        let next = r.with_alias("default", vec!["big".into()]).unwrap();
        assert_eq!(next.resolve("default").unwrap()[0].model_id, "big");
        assert_eq!(r.resolve("default").unwrap()[0].model_id, "small");
        assert!(r.with_alias("vision", vec!["big".into()]).is_ok(), "new aliases can be added");
        assert!(r.with_alias("default", vec![]).is_err(), "empty chain");
        assert!(r.with_alias("default", vec!["ghost".into()]).is_err(), "unknown model");
        assert!(r.with_alias("default", vec!["big".into(), "big".into()]).is_err(), "duplicate");
        assert!(r.with_alias("small", vec!["big".into()]).is_err(), "alias shadows a model");
        assert!(r.with_alias("a/b", vec!["big".into()]).is_err(), "bad alias name");
    }

    #[test]
    fn rejects_bad_configuration() {
        let provider = "[providers.p]\nkind = \"openai\"\nbase_url = \"http://h/v1\"\n";
        let cases = [
            ("[providers.p]\nkind = \"other\"\nbase_url = \"http://h\"", "unknown kind"),
            ("[providers.p]\nkind = \"openai\"", "missing base_url"),
            ("[providers.p]\nkind = \"openai\"\nbase_url = \"ftp://h\"", "bad scheme"),
            ("[providers.p]\nkind = \"openai\"\nbase_url = \"http://\"", "no host"),
            ("[providers.p]\nkind = \"openai\"\nbase_url = \"http://h/\"", "trailing slash"),
            ("[providers.p]\nkind = \"openai\"\nbase_url = \"http://h?x=1\"", "query"),
            (
                "[providers.p]\nkind = \"openai\"\nbase_url = \"http://h\"\nmax_concurrent = 0",
                "zero",
            ),
            (
                "[providers.p]\nkind = \"openai\"\nbase_url = \"http://h\"\nsecret = \"../x\"",
                "secret",
            ),
            (
                "[providers.p]\nkind = \"openai\"\nbase_url = \"http://h\"\nextra = 1",
                "unknown field",
            ),
            ("[models.m]\nprovider = \"ghost\"\nname = \"x\"", "unknown provider"),
            ("[providers.p]\nkind = \"local\"\nbase_url = \"http://h\"", "local with a url"),
            ("[providers.p]\nkind = \"local\"\nsecret = \"k\"", "local with a key"),
            ("[providers.p]\nkind = \"local\"\ncontext = 10", "tiny context"),
            ("[providers.p]\nkind = \"local\"\nmax_concurrent = 17", "too many at once"),
            (
                "[providers.p]\nkind = \"openai\"\nbase_url = \"http://h\"\ncontext = 4096",
                "context on a remote provider",
            ),
            (
                "[providers.p]\nkind = \"local\"\n[models.m]\nprovider = \"p\"\nname = \"../x.gguf\"",
                "path in a model file name",
            ),
            (
                "[providers.p]\nkind = \"local\"\n[models.m]\nprovider = \"p\"\nname = \"x.bin\"",
                "not a gguf file",
            ),
            ("[aliases]\ndefault = [\"ghost\"]", "unknown model"),
            ("[aliases]\ndefault = []", "empty chain"),
            ("nonsense = 1", "unknown table"),
        ];
        for (text, why) in cases {
            assert!(Registry::parse(text).is_err(), "should reject: {why}");
        }
        let local = "[providers.p]\nkind = \"local\"\nidle_unload_s = 0\n\
                     [models.m]\nprovider = \"p\"\nname = \"x-1.Q4.gguf\"";
        let parsed = Registry::parse(local).unwrap();
        assert_eq!(
            Registry::parse(&parsed.to_toml()).unwrap(),
            parsed,
            "local provider round-trips"
        );
        assert!(!parsed.to_toml().contains("base_url"));
        let bad_model = format!("{provider}[models.m]\nprovider = \"p\"\nname = \"\"");
        assert!(Registry::parse(&bad_model).is_err(), "empty model name");
        let bad_cost =
            format!("{provider}[models.m]\nprovider = \"p\"\nname = \"x\"\ninput_cost = -1.0");
        assert!(Registry::parse(&bad_cost).is_err(), "negative cost");
    }

    #[test]
    fn ids_are_restricted() {
        assert!(valid_id("claude-sonnet_5.6"));
        for bad in ["", ".hidden", "a/b", "a b", "..", &"x".repeat(65)] {
            assert!(!valid_id(bad), "{bad:?}");
        }
        assert!(valid_id(&"x".repeat(64)));
    }

    #[test]
    fn cost_is_per_million_tokens() {
        let r = Registry::parse(SAMPLE).unwrap();
        let big = &r.models["big"];
        assert!((big.cost(1_000_000, 0) - 3.0).abs() < 1e-9);
        assert!((big.cost(1000, 2000) - 0.033).abs() < 1e-9);
        assert_eq!(r.models["small"].cost(1000, 1000), 0.0);
    }
}
