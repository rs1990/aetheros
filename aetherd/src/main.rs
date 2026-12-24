//! aetherd: the AetherOS control plane.
//!
//! One daemon owns agent supervision, the event bus and the API. It runs
//! as root, supervised by aether-init, and serves:
//!   * a Unix socket for local tools (`aether`, `aesh`), and
//!   * a TLS listener for remote clients, with bearer-token auth.
//!
//! Invoked as `aetherd sandbox-exec <fd> <fd>` it is instead the launcher
//! that builds one agent's sandbox (see `sandbox`).

// The egress proxy is only wired up by the Linux agent supervisor.
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]

mod api;
mod auth;
mod events;
mod gateway;
mod infer;
mod manifest;
mod pairing;
mod peers;
mod proxy;
mod services;
mod store;

#[cfg(target_os = "linux")]
mod agents;
#[cfg(target_os = "linux")]
mod cgroup;
#[cfg(target_os = "linux")]
mod sandbox;
#[cfg(target_os = "linux")]
mod storefs;

// Agents need Linux namespaces and cgroups. Elsewhere a stand-in keeps the
// portable parts (API, events, proxy, auth) buildable and testable.
#[cfg(not(target_os = "linux"))]
#[path = "agents_unsupported.rs"]
mod agents;
mod webapp;

use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::service::TowerToHyperService;
use serde_json::json;
use tokio::net::{TcpListener, UnixListener};
use tokio::signal::unix::{signal, SignalKind};
use tokio::sync::Semaphore;

const RUN_DIR: &str = "/run/aether";
const DATA_DIR: &str = "/data";
const LLAMA_SERVER: &str = "/usr/bin/llama-server";
const LISTEN: &str = "[::]:8443";
#[cfg(target_os = "linux")]
const STORE_MOUNT: &str = "/aether/fs";
/// Simultaneous remote connections, handshakes included.
const MAX_REMOTE_CONNECTIONS: usize = 256;
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// One structured log line on stderr.
fn log(level: &str, message: &str) {
    eprintln!("{}", json!({ "ts_ms": events::now_ms(), "level": level, "msg": message }));
}

fn env_or(key: &str, default: &str) -> String {
    std::env::var(key).unwrap_or_else(|_| default.to_owned())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some("sandbox-exec") {
        #[cfg(target_os = "linux")]
        {
            let fd = |i: usize| args.get(i).and_then(|a| a.parse::<i32>().ok());
            if let (Some(status), Some(control)) = (fd(2), fd(3)) {
                sandbox::main(status, control);
            }
        }
        eprintln!("usage: aetherd sandbox-exec <status-fd> <control-fd>");
        std::process::exit(2);
    }

    // An I/O-bound daemon: two workers keep memory low and still let a
    // blocked task not stall the API.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(8)
        .enable_all()
        .build()
        .expect("start runtime");
    if let Err(e) = runtime.block_on(serve()) {
        log("error", &e);
        std::process::exit(1);
    }
}

async fn serve() -> Result<(), String> {
    let run_dir = PathBuf::from(env_or("AETHERD_RUN", RUN_DIR));
    let data_dir = PathBuf::from(env_or("AETHERD_DATA", DATA_DIR));
    let listen = env_or("AETHERD_LISTEN", LISTEN);
    let secrets = data_dir.join("secrets");
    for dir in [&run_dir, &secrets] {
        std::fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    }
    std::fs::set_permissions(&secrets, std::fs::Permissions::from_mode(0o700))
        .map_err(|e| format!("protect secrets: {e}"))?;

    let bus = Arc::new(
        events::EventBus::with_log(&data_dir.join("events"))
            .map_err(|e| format!("event log: {e}"))?,
    );
    let auth = Arc::new(
        auth::Auth::load(secrets.join("tokens.json")).map_err(|e| format!("load tokens: {e}"))?,
    );
    let hostname = std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default();
    let (tls, fingerprint) = auth::tls_config(&secrets, hostname.trim())?;
    let infer = infer::Inference::load(
        bus.clone(),
        data_dir.join("etc/models.toml"),
        secrets.join("providers"),
        hostname.trim().to_owned(),
        infer::local::Config {
            binary: PathBuf::from(env_or("AETHERD_LLAMA", LLAMA_SERVER)),
            models_dir: data_dir.join("models"),
            log: run_dir.join("llama-server.log"),
        },
    )?;
    let app_infer = Arc::new(infer);
    let store_dir = data_dir.join("store");
    std::fs::create_dir_all(&store_dir)
        .and_then(|()| std::fs::set_permissions(&store_dir, std::fs::Permissions::from_mode(0o700)))
        .map_err(|e| format!("{}: {e}", store_dir.display()))?;
    let store = store::Store::open(&store_dir.join("store.db"), app_infer.clone(), bus.clone())
        .map_err(|e| format!("semantic store: {e}"))?;
    store.start();
    // The store as files, for the operator's ordinary tools. Optional: the
    // API works without it.
    #[cfg(target_os = "linux")]
    let _store_view = {
        let at = PathBuf::from(env_or("AETHERD_STORE_MOUNT", STORE_MOUNT));
        match storefs::mount_view(store.clone(), &at) {
            Ok(session) => Some(session),
            Err(e) => {
                log("warn", &format!("store file view not mounted at {}: {e}", at.display()));
                None
            }
        }
    };
    let peers =
        peers::Peers::load(data_dir.join("etc/peers.toml"), app_infer.clone(), bus.clone())?;
    let agents = Arc::new(
        agents::Agents::new(
            bus.clone(),
            app_infer.clone(),
            store.clone(),
            peers.clone(),
            data_dir.join("agents"),
            run_dir.join("sandbox"),
        )
        .map_err(|e| format!("agent supervisor: {e}"))?,
    );
    let (services, skipped) =
        services::Services::load(data_dir.join("services"), Arc::new(agents.clone()), bus.clone())
            .map_err(|e| format!("services: {e}"))?;
    for problem in skipped {
        log("warn", &format!("service not loaded: {problem}"));
    }
    let app = api::App {
        infer: app_infer.clone(),
        store,
        services,
        peers,
        agents: agents.clone(),
        bus: bus.clone(),
        auth,
        pairing: Arc::default(),
        port: listen.rsplit(':').next().and_then(|port| port.parse().ok()).unwrap_or(0),
        started: Instant::now(),
        tls_fingerprint: fingerprint.into(),
    };

    // Local socket: reachable by root only.
    let socket_path = run_dir.join("aetherd.sock");
    let _ = std::fs::remove_file(&socket_path);
    let local = UnixListener::bind(&socket_path).map_err(|e| format!("bind local socket: {e}"))?;
    std::fs::set_permissions(&socket_path, std::fs::Permissions::from_mode(0o600))
        .map_err(|e| format!("protect local socket: {e}"))?;
    let local_app = api::local_router(app.clone());
    tokio::spawn(async move {
        if let Err(e) = axum::serve(local, local_app).await {
            log("error", &format!("local API stopped: {e}"));
        }
    });

    let remote = TcpListener::bind(&listen).await.map_err(|e| format!("bind {listen}: {e}"))?;
    tokio::spawn(serve_tls(remote, tokio_rustls::TlsAcceptor::from(tls), api::remote_router(app)));

    bus.emit(
        "system.started",
        None,
        json!({ "version": env!("CARGO_PKG_VERSION"), "listen": listen }),
    );
    log("info", &format!("ready: {} and {listen}", socket_path.display()));

    let mut terminate = signal(SignalKind::terminate()).map_err(|e| format!("signals: {e}"))?;
    let mut interrupt = signal(SignalKind::interrupt()).map_err(|e| format!("signals: {e}"))?;
    // At shutdown init sends SIGHUP right after SIGTERM (for shells).
    // Holding a listener keeps it from cutting the clean stop short.
    let _hangup = signal(SignalKind::hangup()).map_err(|e| format!("signals: {e}"))?;
    tokio::select! {
        _ = terminate.recv() => {}
        _ = interrupt.recv() => {}
    }

    log("info", "stopping");
    agents.kill_all();
    app_infer.local.unload_all();
    // Give exit events a moment to be recorded, then flush the log to disk.
    for _ in 0..50 {
        if agents.running_count() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    bus.emit("system.stopped", None, serde_json::Value::Null);
    bus.close();
    let _ = std::fs::remove_file(&socket_path);
    Ok(())
}

/// Accept TLS connections and serve the API on each. The handshake runs in
/// the connection's own task so a slow client cannot hold up others.
async fn serve_tls(listener: TcpListener, acceptor: tokio_rustls::TlsAcceptor, app: axum::Router) {
    let slots = Arc::new(Semaphore::new(MAX_REMOTE_CONNECTIONS));
    loop {
        let Ok((tcp, _)) = listener.accept().await else {
            tokio::time::sleep(Duration::from_millis(100)).await;
            continue;
        };
        let Ok(slot) = slots.clone().try_acquire_owned() else {
            continue; // at the connection limit: refuse by closing
        };
        let (acceptor, app) = (acceptor.clone(), app.clone());
        tokio::spawn(async move {
            let _slot = slot;
            let Ok(Ok(stream)) =
                tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(tcp)).await
            else {
                return;
            };
            let _ = hyper_util::server::conn::auto::Builder::new(TokioExecutor::new())
                .serve_connection_with_upgrades(TokioIo::new(stream), TowerToHyperService::new(app))
                .await;
        });
    }
}
