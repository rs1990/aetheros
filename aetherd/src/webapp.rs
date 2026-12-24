//! The web app: a handful of static files built into this binary and
//! served on the network listener without a token. They hold nothing
//! about this machine; everything the app shows comes from the API,
//! under the token the device was paired with.

use axum::http::{header, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;

/// Only this origin's own files may load or be contacted, and no other
/// site may frame the app.
const POLICY: &str =
    "default-src 'self'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'";

fn file(kind: &'static str, body: &'static str) -> Response {
    let headers = [
        (header::CONTENT_TYPE, kind),
        // Always revalidate: the files change with the system image.
        (header::CACHE_CONTROL, "no-cache"),
        (header::CONTENT_SECURITY_POLICY, POLICY),
        (header::X_CONTENT_TYPE_OPTIONS, "nosniff"),
        (header::REFERRER_POLICY, "no-referrer"),
    ];
    let mut response = (StatusCode::OK, body).into_response();
    for (name, value) in headers {
        response.headers_mut().insert(name, HeaderValue::from_static(value));
    }
    response
}

macro_rules! asset {
    ($kind:literal, $path:literal) => {
        get(|| async { file($kind, include_str!(concat!("../../web/", $path))) })
    };
}

pub fn routes<S: Clone + Send + Sync + 'static>() -> Router<S> {
    Router::new()
        .route("/", asset!("text/html; charset=utf-8", "index.html"))
        .route("/app.js", asset!("text/javascript; charset=utf-8", "app.js"))
        .route("/style.css", asset!("text/css; charset=utf-8", "style.css"))
        .route("/manifest.webmanifest", asset!("application/manifest+json", "manifest.webmanifest"))
        .route("/icon.svg", asset!("image/svg+xml", "icon.svg"))
}
