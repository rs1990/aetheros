use std::sync::atomic::Ordering;

use super::*;
use crate::infer::tests::{rig, start_fake, Rig};

const NORMAL: TaskPriority = TaskPriority::NpuInfer;

/// Two embedding providers; `embed` names the model the store should use.
fn config(url_a: &str, url_b: &str, embed: &str) -> String {
    format!(
        r#"
        [providers.pa]
        kind = "openai"
        base_url = "{url_a}"
        [providers.pb]
        kind = "openai"
        base_url = "{url_b}"
        [models.ea]
        provider = "pa"
        name = "embedder-a"
        [models.eb]
        provider = "pb"
        name = "embedder-b"
        {embed}
        "#
    )
}

const EMBED_A: &str = "[aliases]\nembed = [\"ea\"]";

fn open(rig: &Rig) -> Arc<Store> {
    Store::open(&rig.dir.join("store.db"), rig.infer.clone(), rig.bus.clone()).unwrap()
}

async fn put(store: &Store, ns: &str, path: &str, text: &str) -> Value {
    store.put(None, ns, path, text.as_bytes(), NORMAL).await.unwrap()
}

/// `ns/path` of the search results, best first, and the model used.
async fn found(store: &Store, query: &str, spaces: Option<&[&str]>) -> (Vec<String>, String) {
    let spaces: Option<Vec<String>> = spaces.map(|s| s.iter().map(|s| s.to_string()).collect());
    let reply = store.search(query, spaces.as_deref(), 10, NORMAL).await.unwrap();
    let names = reply["results"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| format!("{}/{}", r["ns"].as_str().unwrap(), r["path"].as_str().unwrap()))
        .collect();
    (names, reply["model"].as_str().unwrap().to_owned())
}

fn paths(store: &Store, ns: &str) -> Vec<String> {
    let list = store.list(ns, "", 100).unwrap();
    list.iter().map(|e| e["path"].as_str().unwrap().to_owned()).collect()
}

fn kinds(rig: &Rig, kind: &str) -> usize {
    rig.bus.since(0, 1000).iter().filter(|e| e.kind == kind).count()
}

async fn tick() {
    // Use order is kept in milliseconds.
    tokio::time::sleep(Duration::from_millis(3)).await;
}

#[test]
fn names() {
    for good in ["a", "notes", "agent-7_x", &"n".repeat(32)] {
        assert!(valid_namespace(good), "{good}");
    }
    for bad in ["", "Notes", "a b", "a/b", "é", &"n".repeat(33)] {
        assert!(!valid_namespace(bad), "{bad}");
    }
    for good in ["a", "dir/file.txt", "with space/ü.md", &"p".repeat(512)] {
        assert!(valid_path(good), "{good}");
    }
    for bad in ["", "/a", "a/", "a//b", "a/../b", "./a", "a\nb", &"p".repeat(513)] {
        assert!(!valid_path(bad), "{bad}");
    }
    assert_eq!(percent_decode("a%20b/%C3%BC").as_deref(), Some("a b/ü"));
    for bad in ["%", "%2", "%zz", "%ff"] {
        assert_eq!(percent_decode(bad), None, "{bad}");
    }
}

#[tokio::test]
async fn entries_are_stored_listed_replaced_and_removed() {
    let (_a, url) = start_fake("a").await;
    let rig = rig("store-basic", &config(&url, &url, EMBED_A));
    let store = open(&rig);

    let summary = put(&store, "notes", "dir/a.txt", "hello there").await;
    assert_eq!(summary["bytes"], 11);
    assert_eq!((summary["chunks"].as_u64(), summary["indexed"].as_bool()), (Some(1), Some(true)));
    assert_eq!(store.get("notes", "dir/a.txt").unwrap(), Some((b"hello there".to_vec(), true)));
    assert_eq!(store.get("notes", "dir/missing").unwrap(), None);
    assert_eq!(store.get("other", "dir/a.txt").unwrap(), None);

    // Bytes that are not text are kept but not searchable.
    let binary = store.put(None, "notes", "dir/b.bin", &[0xff, 0x00, 0x80], NORMAL).await.unwrap();
    assert_eq!((binary["chunks"].as_u64(), binary["indexed"].as_bool()), (Some(0), Some(false)));
    assert_eq!(store.get("notes", "dir/b.bin").unwrap(), Some((vec![0xff, 0x00, 0x80], false)));
    let empty = put(&store, "notes", "empty", "").await;
    assert_eq!(empty["chunks"], 0);

    put(&store, "notes", "z.txt", "last").await;
    assert_eq!(paths(&store, "notes"), ["dir/a.txt", "dir/b.bin", "empty", "z.txt"]);
    let in_dir = store.list("notes", "dir/", 100).unwrap();
    assert_eq!(in_dir.len(), 2);
    assert_eq!((in_dir[0]["bytes"].as_i64(), in_dir[0]["text"].as_bool()), (Some(11), Some(true)));
    assert_eq!(store.list("notes", "", 1).unwrap().len(), 1);
    assert!(paths(&store, "nowhere").is_empty());

    // Replacing keeps one entry and drops the old text from search.
    put(&store, "notes", "dir/a.txt", "entirely different words").await;
    assert_eq!(paths(&store, "notes").len(), 4);
    assert_eq!(store.get("notes", "dir/a.txt").unwrap().unwrap().0, b"entirely different words");
    let status = store.status().unwrap();
    assert_eq!(status["index"]["vectors"], 2, "one piece each for a.txt and z.txt");

    assert!(store.delete(None, "notes", "dir/a.txt").unwrap());
    assert!(!store.delete(None, "notes", "dir/a.txt").unwrap());
    assert_eq!(store.get("notes", "dir/a.txt").unwrap(), None);
    assert_eq!(found(&store, "entirely different words", None).await.0, ["notes/z.txt"]);

    let too_big = vec![b'x'; MAX_ENTRY_BYTES + 1];
    assert_eq!(store.put(None, "notes", "big", &too_big, NORMAL).await.unwrap_err().0, 413);
    assert_eq!(kinds(&rig, "store.put"), 5);
    assert_eq!(kinds(&rig, "store.deleted"), 1);
}

#[tokio::test]
async fn search_finds_by_meaning_and_survives_a_restart() {
    let (a, url) = start_fake("a").await;
    let rig = rig("store-search", &config(&url, &url, EMBED_A));
    let store = open(&rig);
    put(&store, "notes", "fruit", "apples pears and oranges are fruit").await;
    put(&store, "notes", "cars", "engines wheels and brakes").await;
    put(&store, "work", "plan", "the quarterly plan lists apples").await;
    // A long entry is searched piece by piece.
    let long = format!(
        "{}\n\nthe zebra crossing was repainted\n\n{}",
        "filler words. ".repeat(150),
        "more padding. ".repeat(150)
    );
    let summary = put(&store, "notes", "long", &long).await;
    assert!(summary["chunks"].as_u64().unwrap() >= 4, "{summary}");

    let check = |store: Arc<Store>| async move {
        assert_eq!(found(&store, "pears oranges", None).await.0[0], "notes/fruit");
        assert_eq!(found(&store, "brakes and wheels", None).await.0[0], "notes/cars");
        assert_eq!(found(&store, "apples", Some(&["work"])).await.0, ["work/plan"]);
        assert!(found(&store, "apples", Some(&["empty"])).await.0.is_empty());
        let reply = store.search("zebra crossing repainted", None, 1, NORMAL).await.unwrap();
        let best = &reply["results"][0];
        assert_eq!(best["path"], "long");
        assert!(
            best["text"].as_str().unwrap().contains("the zebra crossing was repainted"),
            "{best}"
        );
        assert!(best["text"].as_str().unwrap().len() <= SNIPPET_BYTES);
        assert_eq!(reply["results"].as_array().unwrap().len(), 1, "limit");
    };
    check(store.clone()).await;
    let status = store.status().unwrap();
    assert_eq!(
        (status["entries"].as_i64(), status["index"]["pending"].as_i64()),
        (Some(4), Some(0))
    );
    assert_eq!(status["index"]["model"], "ea");

    // A new process: same results, and nothing is embedded again but the
    // queries themselves.
    drop(store);
    let before = a.served.load(Ordering::SeqCst);
    let store = open(&rig);
    assert_eq!(store.status().unwrap()["index"]["vectors"], status["index"]["vectors"]);
    check(store.clone()).await;
    assert!(!store.index_step().await.unwrap(), "nothing left to index");
    assert_eq!(a.served.load(Ordering::SeqCst) - before, 5, "the five queries");
}

#[tokio::test]
async fn the_least_recently_used_entries_make_room_and_pinned_ones_stay() {
    let (_a, url) = start_fake("a").await;
    let rig = rig("store-retention", &config(&url, &url, EMBED_A));
    let store = open(&rig);
    store.set_limit(1000).unwrap();
    let text = |word: &str| format!("{word} {}", "x".repeat(299 - word.len()));
    for name in ["a", "b", "c"] {
        put(&store, "n", name, &text(name)).await;
        tick().await;
    }
    // `a` was used most recently; `b` is now the oldest.
    store.get("n", "a").unwrap();
    tick().await;

    // 900 + 300 passes the limit of 1000. Room is made down to 850: `b`
    // alone leaves 900, so `c` goes too.
    let summary = put(&store, "n", "d", &text("d")).await;
    assert_eq!(summary["evicted"], 2);
    assert_eq!(paths(&store, "n"), ["a", "d"]);
    assert_eq!(kinds(&rig, "store.evicted"), 2);
    assert!(
        !found(&store, "b", None).await.0.contains(&"n/b".to_owned()),
        "evicted entries are not found"
    );

    // Replacing an entry counts its new size, not both.
    tick().await;
    put(&store, "n", "a", &"y".repeat(700)).await;
    assert_eq!(paths(&store, "n"), ["a", "d"], "700 + 300 is not over 1000");

    // Pinned entries are never removed; a write that cannot fit is refused
    // and removes nothing.
    assert!(store.pin("n", "a", true).unwrap());
    assert!(!store.pin("n", "nothing", true).unwrap());
    let refused = store.put(None, "n", "e", &[b'z'; 400], NORMAL).await.unwrap_err();
    assert_eq!(refused.0, 507, "{}", refused.1);
    assert_eq!(paths(&store, "n"), ["a", "d"], "the refused write evicted nothing");
    store.pin("n", "a", false).unwrap();
    put(&store, "n", "e", &"z".repeat(400)).await;
    assert_eq!(paths(&store, "n"), ["e"], "unpinned: a and d made room");

    // Lowering the limit makes room at once.
    put(&store, "n", "f", "small").await;
    store.set_limit(300).unwrap();
    assert_eq!(paths(&store, "n"), ["f"]);
    assert_eq!(store.status().unwrap()["limit_bytes"], 300);
}

#[tokio::test]
async fn changing_the_embedding_model_reindexes_while_search_keeps_working() {
    let (a, url_a) = start_fake("a").await;
    let (b, url_b) = start_fake("bb").await;
    let rig = rig("store-switch", &config(&url_a, &url_b, EMBED_A));
    let store = open(&rig);
    for i in 0..40 {
        put(&store, "n", &format!("doc{i}"), &format!("document number{i} about topic{i}")).await;
    }
    let (names, model) = found(&store, "document number7 about topic7", None).await;
    assert_eq!((names[0].as_str(), model.as_str()), ("n/doc7", "ea"));

    // The new model is not answering yet: nothing changes for searches.
    b.fail_with.store(500, Ordering::SeqCst);
    rig.infer.set_alias("embed", vec!["eb".into()]).unwrap();
    assert!(store.index_step().await.is_err());
    let (names, model) = found(&store, "document number7 about topic7", None).await;
    assert_eq!((names[0].as_str(), model.as_str()), ("n/doc7", "ea"));
    assert_eq!(store.status().unwrap()["index"]["pending"], 40);

    // It answers: the pieces are embedded again, a batch a step, and
    // searches still use the old model until the last one is done.
    b.fail_with.store(0, Ordering::SeqCst);
    assert!(store.index_step().await.unwrap());
    assert_eq!(store.status().unwrap()["index"]["pending"], 40 - EMBED_BATCH as i64);
    assert_eq!(found(&store, "document number7 about topic7", None).await.1, "ea");
    // An entry written meanwhile is searchable at once, and is carried over.
    put(&store, "n", "late", "a latecomer about penguins").await;
    assert_eq!(found(&store, "penguins", None).await.0[0], "n/late");
    let served_a = a.served.load(Ordering::SeqCst);
    while store.index_step().await.unwrap() {}

    let (names, model) = found(&store, "document number7 about topic7", None).await;
    assert_eq!((names[0].as_str(), model.as_str()), ("n/doc7", "eb"));
    assert_eq!(found(&store, "penguins", None).await.0[0], "n/late");
    assert_eq!(a.served.load(Ordering::SeqCst), served_a, "the old model is no longer asked");
    let status = store.status().unwrap();
    assert_eq!(
        (status["index"]["vectors"].as_i64(), status["index"]["pending"].as_i64()),
        (Some(41), Some(0))
    );
    let old: i64 = store
        .db()
        .query_row("SELECT COUNT(*) FROM vectors WHERE model = 'ea'", [], |r| r.get(0))
        .unwrap();
    assert_eq!(old, 0, "the old model's vectors are deleted");
    let events = rig.bus.since(0, 1000);
    let done = events.iter().find(|e| e.kind == "store.reindexed").unwrap();
    assert_eq!(done.data, json!({ "model": "eb", "previous": "ea", "vectors": 41 }));

    // The state survives a restart.
    drop(store);
    assert_eq!(found(&open(&rig), "document number7 about topic7", None).await.1, "eb");
}

#[tokio::test]
async fn entries_are_kept_when_embedding_fails_and_indexed_later() {
    let (a, url) = start_fake("a").await;
    let rig = rig("store-failures", &config(&url, &url, EMBED_A));
    let store = open(&rig);

    // The model is down: the entry is stored, not searchable yet.
    a.fail_with.store(500, Ordering::SeqCst);
    let summary = put(&store, "n", "kept", "written while the model was down").await;
    assert_eq!(summary["indexed"], false);
    assert_eq!(store.get("n", "kept").unwrap().unwrap().0, b"written while the model was down");
    assert_eq!(store.search("model down", None, 5, NORMAL).await.unwrap_err().0, 503);
    assert!(store.index_step().await.is_err());
    a.fail_with.store(0, Ordering::SeqCst);
    assert!(store.index_step().await.unwrap());
    assert_eq!(found(&store, "model was down", None).await.0, ["n/kept"]);

    // A text the working model refuses is recorded as such, not retried
    // for ever, and does not hold up the others.
    let summary = put(&store, "n", "odd", "UNEMBEDDABLE text").await;
    assert_eq!(summary["indexed"], true, "the model works; this text has no vector");
    put(&store, "n", "fine", "ordinary text").await;
    let mixed = format!(
        "{}\n\n{}\n\n{}",
        "start words. ".repeat(60),
        "UNEMBEDDABLE middle. ".repeat(12),
        "end words about llamas. ".repeat(30)
    );
    put(&store, "n", "mixed", &mixed).await;
    assert_eq!(found(&store, "llamas", None).await.0[0], "n/mixed");
    assert!(!store.index_step().await.unwrap(), "nothing is left to try");
    assert_eq!(store.status().unwrap()["index"]["pending"], 0);
    let served = a.served.load(Ordering::SeqCst);
    assert!(!store.index_step().await.unwrap());
    assert_eq!(a.served.load(Ordering::SeqCst), served, "no further attempts");
}

#[tokio::test]
async fn without_an_embedding_model_entries_are_stored_but_search_says_why() {
    let (_a, url) = start_fake("a").await;
    let rig = rig("store-noembed", &config(&url, &url, ""));
    let store = open(&rig);
    assert_eq!(put(&store, "n", "a", "some text").await["indexed"], false);
    let refused = store.search("text", None, 5, NORMAL).await.unwrap_err();
    assert_eq!(refused, (503, "no embedding model: point the alias `embed` at one".to_owned()));
    assert!(!store.index_step().await.unwrap());

    // Once the alias exists, what is already stored becomes searchable.
    rig.infer.set_alias("embed", vec!["ea".into()]).unwrap();
    while store.index_step().await.unwrap() {}
    assert_eq!(found(&store, "some text", None).await.0, ["n/a"]);
}

#[tokio::test]
async fn http_interface_and_agent_permissions() {
    let (_a, url) = start_fake("a").await;
    let rig = rig("store-http", &config(&url, &url, EMBED_A));
    let store = open(&rig);
    let ask = |agent: Option<(&'static str, &'static Access)>,
               method: &'static str,
               target: &'static str,
               body: &'static str| {
        let store = store.clone();
        async move {
            let reply = store.handle(agent, method, target, body.as_bytes(), NORMAL).await;
            (reply.status, reply.content_type, String::from_utf8_lossy(&reply.body).into_owned())
        }
    };

    // The operator may do everything.
    let (status, _, body) = ask(None, "PUT", "/entries/notes/dir/a%20b.txt", "red apples").await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["path"], "dir/a b.txt");
    let (status, kind, body) = ask(None, "GET", "/entries/notes/dir/a%20b.txt", "").await;
    assert_eq!((status, kind, body.as_str()), (200, "text/plain; charset=utf-8", "red apples"));
    ask(None, "PUT", "/entries/notes/other.txt", "green pears").await;
    ask(None, "PUT", "/entries/scratch/s.txt", "red apples again").await;
    let (_, _, body) = ask(None, "GET", "/entries/notes?prefix=dir%2F&limit=5", "").await;
    let listed: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(listed["entries"].as_array().unwrap().len(), 1);
    let (status, _, body) = ask(None, "GET", "", "").await;
    assert_eq!(status, 200);
    assert_eq!(serde_json::from_str::<Value>(&body).unwrap()["entries"], 3);
    assert_eq!(ask(None, "PUT", "/pins/notes/other.txt", "").await.2, r#"{"pinned":true}"#);
    assert_eq!(ask(None, "DELETE", "/pins/notes/other.txt", "").await.2, r#"{"pinned":false}"#);
    assert_eq!(ask(None, "PUT", "/limit", r#"{"mb":8}"#).await.2, r#"{"limit_bytes":8388608}"#);
    assert_eq!(ask(None, "PUT", "/limit", r#"{"mb":0}"#).await.0, 400);

    // Malformed and unknown requests.
    for (method, target, body, expected) in [
        ("GET", "/entries/Notes/a", "", 400),
        ("GET", "/entries/notes/a/../b", "", 400),
        ("GET", "/entries/notes/%zz", "", 400),
        ("PUT", "/entries/notes/", "x", 400),
        ("GET", "/entries/notes/absent", "", 404),
        ("DELETE", "/entries/notes/absent", "", 404),
        ("PUT", "/pins/notes/absent", "", 404),
        ("PATCH", "/entries/notes/a", "", 405),
        ("DELETE", "", "", 405),
        ("GET", "/nothing", "", 404),
        ("POST", "/search", "{}", 400),
        ("POST", "/search", "not json", 400),
        ("POST", "/search", r#"{"query":"x","namespaces":"notes"}"#, 400),
    ] {
        let (status, _, reply) = ask(None, method, target, body).await;
        assert_eq!(status, expected, "{method} {target}: {reply}");
        assert!(reply.starts_with(r#"{"error":"#), "{reply}");
    }

    // An agent is held to its manifest. Writing does not imply reading.
    static WORKER: std::sync::LazyLock<Access> = std::sync::LazyLock::new(|| Access {
        read: vec!["notes".into()],
        write: vec!["scratch".into()],
    });
    let worker = Some(("worker", &*WORKER));
    assert_eq!(ask(worker, "GET", "/entries/notes/other.txt", "").await.2, "green pears");
    assert_eq!(ask(worker, "GET", "/entries/notes", "").await.0, 200);
    assert_eq!(
        ask(worker, "PUT", "/entries/scratch/mine.txt", "worker's note on apples").await.0,
        200
    );
    assert_eq!(ask(worker, "DELETE", "/entries/scratch/mine.txt", "").await.0, 200);
    let denied = [
        ("PUT", "/entries/notes/other.txt", "overwrite"),
        ("DELETE", "/entries/notes/other.txt", ""),
        ("PUT", "/pins/notes/other.txt", ""),
        ("GET", "/entries/scratch/s.txt", ""),
        ("GET", "/entries/scratch", ""),
        ("GET", "/entries/secret/x", ""),
        ("POST", "/search", r#"{"query":"apples","namespaces":["notes","scratch"]}"#),
        ("GET", "", ""),
        ("PUT", "/limit", r#"{"mb":1}"#),
    ];
    for (method, target, body) in denied {
        let (status, _, reply) = ask(worker, method, target, body).await;
        assert_eq!(status, 403, "{method} {target}: {reply}");
    }
    assert_eq!(
        ask(None, "GET", "/entries/notes/other.txt", "").await.2,
        "green pears",
        "untouched"
    );
    // A search with no namespaces named covers what the agent may read.
    let (status, _, body) = ask(worker, "POST", "/search", r#"{"query":"red apples"}"#).await;
    assert_eq!(status, 200, "{body}");
    let results: Value = serde_json::from_str(&body).unwrap();
    let spaces: Vec<&str> =
        results["results"].as_array().unwrap().iter().map(|r| r["ns"].as_str().unwrap()).collect();
    assert_eq!(spaces, ["notes", "notes"], "nothing from scratch: {body}");
    // An agent with no store section can do nothing.
    static NOBODY: std::sync::LazyLock<Access> = std::sync::LazyLock::new(Access::default);
    assert_eq!(
        ask(Some(("mute", &*NOBODY)), "POST", "/search", r#"{"query":"apples"}"#).await.0,
        403
    );

    let events = rig.bus.since(0, 1000);
    let refusals: Vec<_> = events.iter().filter(|e| e.kind == "store.denied").collect();
    assert_eq!(refusals.len(), denied.len() + 1);
    assert_eq!(refusals[0].agent.as_deref(), Some("worker"));
    assert_eq!(refusals[0].data["request"], "PUT /entries/notes/other.txt");
    let written = events.iter().rfind(|e| e.kind == "store.put").unwrap();
    assert_eq!(written.agent.as_deref(), Some("worker"));
}

#[tokio::test]
async fn file_view_queries() {
    let (_a, url) = start_fake("a").await;
    let rig = rig("store-view", &config(&url, &url, ""));
    let store = open(&rig);
    for (ns, path, text) in [
        ("notes", "top.txt", "0123456789"),
        ("notes", "dir/a.txt", "a"),
        ("notes", "dir/sub/b.txt", "bb"),
        ("notes", "dir2", "an entry"),
        ("notes", "dir2/inside", "and a directory of the same name"),
        ("work", "x", "x"),
    ] {
        put(&store, ns, path, text).await;
    }
    assert_eq!(store.namespaces(), ["notes", "work"]);
    let names = |ns: &str, dir: &str| -> Vec<(String, bool)> {
        store.children(ns, dir).into_iter().map(|c| (c.0, c.1)).collect()
    };
    let named = |list: &[(&str, bool)]| -> Vec<(String, bool)> {
        list.iter().map(|(n, d)| (n.to_string(), *d)).collect()
    };
    assert_eq!(names("notes", ""), named(&[("dir", true), ("dir2", true), ("top.txt", false)]));
    assert_eq!(names("notes", "dir"), named(&[("a.txt", false), ("sub", true)]));
    assert_eq!(names("notes", "dir/sub"), named(&[("b.txt", false)]));
    assert!(names("notes", "di").is_empty(), "a name prefix is not a directory");
    assert!(names("nowhere", "").is_empty());
    assert_eq!(store.children("notes", "")[2].2, 10, "size");

    assert_eq!(store.stat("notes", "top.txt").map(|s| s.0), Some(10));
    assert_eq!(store.stat("notes", "dir"), None);
    assert_eq!(store.read_at("notes", "top.txt", 0, 4).as_deref(), Some(&b"0123"[..]));
    assert_eq!(store.read_at("notes", "top.txt", 8, 100).as_deref(), Some(&b"89"[..]));
    assert_eq!(store.read_at("notes", "top.txt", 10, 100).as_deref(), Some(&b""[..]));
    assert_eq!(store.read_at("notes", "absent", 0, 1), None);
}
