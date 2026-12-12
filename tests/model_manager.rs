use rand::{rngs::StdRng, RngCore, SeedableRng};
use sha2::{Digest, Sha256};
use std::sync::{Mutex, OnceLock};
use tempfile::tempdir;

use httpmock::prelude::*;

use stem_splitter_core::{ensure_model, refresh_model};

fn env_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

struct CacheHomeGuard {
    previous: Option<String>,
}

impl CacheHomeGuard {
    fn set(path: &std::path::Path) -> Self {
        let previous = std::env::var("XDG_CACHE_HOME").ok();
        std::env::set_var("XDG_CACHE_HOME", path);
        Self { previous }
    }
}

impl Drop for CacheHomeGuard {
    fn drop(&mut self) {
        if let Some(previous) = &self.previous {
            std::env::set_var("XDG_CACHE_HOME", previous);
        } else {
            std::env::remove_var("XDG_CACHE_HOME");
        }
    }
}

fn make_fake_model_bytes(len: usize) -> (Vec<u8>, String, u64) {
    let mut data = vec![0u8; len];

    let mut rng = StdRng::seed_from_u64(42);
    rng.fill_bytes(&mut data);

    let mut h = Sha256::new();
    h.update(&data);
    let sha = hex::encode(h.finalize());

    (data, sha, len as u64)
}

fn manifest_json(
    model_name: &str,
    file_name: &str,
    model_url: &str,
    sha256_hex: &str,
    size: u64,
) -> String {
    format!(
        r#"{{
  "name": "{name}",
  "version": "1.0.0",
  "backend": "onnx",
  "sample_rate": 44100,
  "window": 343980,
  "hop": 171990,
  "stems": ["vocals", "drums", "bass", "other"],
  "input_layout": "BCT",
  "output_layout": "BSCT",
  "artifacts": [
    {{
      "file": "{file}",
      "url": "{url}",
      "sha256": "{sha}",
      "size_bytes": {size}
    }}
  ]
}}"#,
        name = model_name,
        file = file_name,
        url = model_url,
        sha = sha256_hex,
        size = size
    )
}

#[test]
fn downloads_and_caches_model_then_reuses_cache() {
    let _lock = env_lock().lock().unwrap();
    let tmp_cache = tempdir().unwrap();
    let _cache_home = CacheHomeGuard::set(tmp_cache.path());

    let unique = tmp_cache
        .path()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let (mut model_bytes, _, _) = make_fake_model_bytes(256 * 1024);
    model_bytes.extend_from_slice(unique.as_bytes());
    let sha_hex = hex::encode(Sha256::digest(&model_bytes));
    let size = model_bytes.len() as u64;

    let server = MockServer::start();

    let model_name = format!("mdx_4stem_v1_{unique}");
    let file_name = format!("mdx_4stem_v1_{unique}.onnx");
    let model_path = format!("/{file_name}");
    let model_url = format!("{}/{}", server.base_url(), file_name);

    let model_mock = server.mock(|when, then| {
        when.method(GET).path(model_path.as_str());
        then.status(200)
            .header("Content-Length", size.to_string().as_str())
            .body(model_bytes.clone());
    });

    let manifest_body = manifest_json(&model_name, &file_name, &model_url, &sha_hex, size);
    let manifest_path = format!("/{model_name}.json");

    let mut manifest_mock = server.mock(|when, then| {
        when.method(GET).path(manifest_path.as_str());
        then.status(200)
            .header("Content-Type", "application/json")
            .body(manifest_body.clone());
    });

    let manifest_url = format!("{}{}", server.base_url(), manifest_path);

    let handle = ensure_model("ignored", Some(&manifest_url)).expect("first ensure_model failed");
    assert!(handle.local_path.exists(), "cached model should exist");

    manifest_mock.assert_hits(1);
    model_mock.assert_hits(1);
    manifest_mock.delete();

    let mut unavailable = server.mock(|when, then| {
        when.method(GET).path(manifest_path.as_str());
        then.status(503);
    });

    let handle2 = ensure_model("ignored", Some(&manifest_url)).expect("second ensure_model failed");
    assert_eq!(
        handle.local_path, handle2.local_path,
        "cache path should be stable"
    );

    model_mock.assert_hits(1);
    unavailable.assert_hits(0);

    // An explicit refresh contacts the server, but a failure must leave the cache usable.
    assert!(refresh_model("ignored", Some(&manifest_url)).is_err());
    unavailable.assert_hits(1);
    assert_eq!(
        ensure_model("ignored", Some(&manifest_url))
            .unwrap()
            .local_path,
        handle.local_path
    );
    unavailable.assert_hits(1);
    unavailable.delete();

    let updated_body = format!("updated test artifact {unique}");
    let updated_sha = hex::encode(Sha256::digest(updated_body.as_bytes()));
    let updated_url = format!("{}/updated.onnx", server.base_url());
    let updated_model = server.mock(|when, then| {
        when.method(GET).path("/updated.onnx");
        then.status(200).body(updated_body.as_bytes());
    });
    let mut updated_manifest = server.mock(|when, then| {
        when.method(GET).path(manifest_path.as_str());
        then.status(200).body(manifest_json(
            &model_name,
            &file_name,
            &updated_url,
            &updated_sha,
            updated_body.len() as u64,
        ));
    });

    let updated = refresh_model("ignored", Some(&manifest_url)).unwrap();
    assert_ne!(updated.local_path, handle.local_path);
    assert_eq!(
        std::fs::read(&updated.local_path).unwrap(),
        updated_body.as_bytes()
    );
    updated_manifest.assert_hits(1);
    updated_model.assert_hits(1);
    updated_manifest.delete();
    assert_eq!(
        ensure_model("ignored", Some(&manifest_url))
            .unwrap()
            .local_path,
        updated.local_path
    );

    #[cfg(not(feature = "engine-mock"))]
    {
        let rejected_body = format!("not an ONNX model {unique}");
        let rejected_sha = hex::encode(Sha256::digest(rejected_body.as_bytes()));
        let rejected_url = format!("{}/rejected.onnx", server.base_url());
        let rejected_model = server.mock(|when, then| {
            when.method(GET).path("/rejected.onnx");
            then.status(200).body(rejected_body.as_bytes());
        });
        let mut rejected_manifest = server.mock(|when, then| {
            when.method(GET).path(manifest_path.as_str());
            then.status(200).body(manifest_json(
                &model_name,
                &file_name,
                &rejected_url,
                &rejected_sha,
                rejected_body.len() as u64,
            ));
        });
        let result = std::process::Command::new(env!("CARGO_BIN_EXE_stem-splitter"))
            .args([
                "prepare",
                "--refresh",
                "--quiet",
                "--manifest-url",
                &manifest_url,
            ])
            .env("STEMMER_FORCE_CPU", "1")
            .output()
            .unwrap();
        assert!(!result.status.success());
        rejected_model.assert_hits(1);
        rejected_manifest.delete();
        assert_eq!(
            ensure_model("ignored", Some(&manifest_url))
                .unwrap()
                .local_path,
            updated.local_path,
            "engine rejection must not replace the cached manifest"
        );
    }

    // A matching manifest is not enough if the artifact on disk is damaged.
    std::fs::write(&updated.local_path, b"damaged").unwrap();
    assert!(ensure_model("ignored", Some(&manifest_url)).is_err());
}

#[test]
fn checksum_mismatch_returns_error() {
    let _lock = env_lock().lock().unwrap();
    let tmp_cache = tempdir().unwrap();
    let _cache_home = CacheHomeGuard::set(tmp_cache.path());

    let unique = tmp_cache
        .path()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let (model_bytes, sha_hex, size) = make_fake_model_bytes(64 * 1024);
    let mut bad_sha = sha_hex.clone();
    let first = &bad_sha[0..1];
    bad_sha.replace_range(0..1, if first == "a" { "b" } else { "a" });

    let server = MockServer::start();

    let model_name = format!("bad_model_{unique}");
    let file_name = format!("bad_{unique}.onnx");
    let model_path = format!("/{file_name}");
    let model_url = format!("{}/{}", server.base_url(), file_name);

    let _model_mock = server.mock(|when, then| {
        when.method(GET).path(model_path.as_str());
        then.status(200)
            .header("Content-Length", size.to_string().as_str())
            .body(model_bytes.clone());
    });

    let manifest_body = manifest_json(&model_name, &file_name, &model_url, &bad_sha, size);
    let manifest_path = format!("/bad_{unique}.json");

    let _manifest_mock = server.mock(|when, then| {
        when.method(GET).path(manifest_path.as_str());
        then.status(200)
            .header("Content-Type", "application/json")
            .body(manifest_body.clone());
    });

    let manifest_url = format!("{}{}", server.base_url(), manifest_path);

    match ensure_model("ignored", Some(&manifest_url)) {
        Ok(_) => panic!("expected checksum error, but got Ok"),
        Err(e) => {
            let msg = e.to_string().to_lowercase();
            assert!(
                msg.contains("checksum"),
                "expected checksum error, got: {msg}"
            );
        }
    }
}

#[test]
fn refresh_waits_for_existing_cache_writer() {
    let _lock = env_lock().lock().unwrap();
    let tmp_cache = tempdir().unwrap();
    let _cache_home = CacheHomeGuard::set(tmp_cache.path());
    let unique = tmp_cache.path().file_name().unwrap().to_string_lossy();
    let server = MockServer::start();
    let path = format!("/{unique}.json");
    let manifest_url = format!("{}{path}", server.base_url());
    let unavailable = server.mock(|when, then| {
        when.method(GET).path(path.as_str());
        then.status(503);
    });

    // Simulate another process already writing this manifest entry.
    let cache_dir = stem_splitter_core::io::paths::models_cache_dir().unwrap();
    std::fs::create_dir_all(&cache_dir).unwrap();
    let key = hex::encode(Sha256::digest(manifest_url.as_bytes()));
    let writer = std::fs::File::create(cache_dir.join(format!("manifest-{key}.lock"))).unwrap();
    writer.lock().unwrap();

    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (result_tx, result_rx) = std::sync::mpsc::channel();
    let refresh = std::thread::spawn(move || {
        started_tx.send(()).unwrap();
        result_tx
            .send(refresh_model("ignored", Some(&manifest_url)).is_err())
            .unwrap();
    });
    started_rx.recv().unwrap();
    let before_release = result_rx.recv_timeout(std::time::Duration::from_secs(1));
    drop(writer);
    refresh.join().unwrap();
    assert_eq!(
        before_release,
        Err(std::sync::mpsc::RecvTimeoutError::Timeout),
        "refresh must wait before contacting the server"
    );
    assert!(result_rx.recv().unwrap());
    unavailable.assert_hits(1);
}

#[test]
fn hydrates_manifest_without_redownloading_legacy_artifact() {
    let _lock = env_lock().lock().unwrap();
    let tmp_cache = tempdir().unwrap();
    let _cache_home = CacheHomeGuard::set(tmp_cache.path());
    let name = tmp_cache.path().file_name().unwrap().to_string_lossy();
    let bytes = format!("legacy model for {name}");
    let digest = hex::encode(Sha256::digest(bytes.as_bytes()));
    let cache_dir = stem_splitter_core::io::paths::models_cache_dir().unwrap();
    std::fs::create_dir_all(&cache_dir).unwrap();
    let legacy_path = cache_dir.join(format!("{name}-{}.onnx", &digest[..8]));
    std::fs::write(&legacy_path, &bytes).unwrap();

    let server = MockServer::start();
    let path = format!("/{name}.json");
    let url = format!("{}{path}", server.base_url());
    let mut manifest = server.mock(|when, then| {
        when.method(GET).path(path.as_str());
        then.status(200).body(manifest_json(
            &name,
            "model.onnx",
            &format!("{}/must-not-download", server.base_url()),
            &digest,
            bytes.len() as u64,
        ));
    });
    assert_eq!(
        ensure_model("ignored", Some(&url)).unwrap().local_path,
        legacy_path
    );
    manifest.assert_hits(1);
    manifest.delete();
    assert_eq!(
        ensure_model("ignored", Some(&url)).unwrap().local_path,
        legacy_path
    );
}
