#[cfg(not(feature = "engine-mock"))]
#[test]
fn run_window_demucs_rejects_len_mismatch() {
    use stem_splitter_core::core::engine::run_window_demucs;
    let left = vec![0.0f32; 1000];
    let right = vec![0.0f32; 999];
    let _ = run_window_demucs(&left, &right).unwrap_err();
}

#[cfg(not(feature = "engine-mock"))]
#[test]
fn run_window_demucs_rejects_wrong_t() {
    use stem_splitter_core::core::engine::run_window_demucs;
    // any T ≠ DEMUCS_T should error in real engine
    let left = vec![0.0f32; 1024];
    let right = vec![0.0f32; 1024];
    let _ = run_window_demucs(&left, &right).unwrap_err();
}

#[cfg(feature = "engine-mock")]
#[test]
fn engine_mock_accepts_any_t_and_returns_identity_stems() {
    use stem_splitter_core::core::engine::run_window_demucs;
    let t = 1024;
    let left = vec![1.0f32; t];
    let right = vec![0.5f32; t];
    let out = run_window_demucs(&left, &right).unwrap();
    assert_eq!(out.shape(), &[4, 2, t]);

    for s in 0..4 {
        assert_eq!(out[(s, 0, 0)], 1.0);
        assert_eq!(out[(s, 1, 0)], 0.5);
    }
}

#[cfg(feature = "engine-mock")]
#[test]
fn concurrent_preloads_only_accept_the_active_model() {
    use std::{path::PathBuf, sync::Barrier, thread};
    use stem_splitter_core::core::engine::{manifest, preload};
    use stem_splitter_core::{ModelHandle, ModelManifest};

    let model = |name: &str| ModelHandle {
        manifest: serde_json::from_str::<ModelManifest>(&format!(
            r#"{{"name":"{name}","sample_rate":44100,"window":4096,"hop":2048}}"#
        ))
        .unwrap(),
        local_path: PathBuf::from(format!("{name}.onnx")),
    };
    let a = model("model-a");
    let b = model("model-b");
    let start = Barrier::new(2);
    let (a_result, b_result) = thread::scope(|scope| {
        let first = scope.spawn(|| {
            start.wait();
            preload(&a)
        });
        start.wait();
        let second = preload(&b);
        (first.join().unwrap(), second)
    });
    let a_ok = a_result.is_ok();
    assert_ne!(
        a_ok,
        b_result.is_ok(),
        "exactly one model should be accepted"
    );
    let (active, inactive) = if a_ok { (&a, &b) } else { (&b, &a) };
    preload(active).expect("active model should be reusable");
    assert!(preload(inactive).is_err());
    let mut changed = model(&active.manifest.name);
    changed.manifest.hop /= 2;
    assert!(preload(&changed).is_err());
    assert_eq!(manifest().name, active.manifest.name);
}

#[cfg(feature = "engine-mock")]
#[test]
fn relative_model_path_is_pinned_to_its_working_directory() {
    use std::{env, fs, path::PathBuf, process::Command};
    use stem_splitter_core::{core::engine::preload, ModelHandle};

    const NEXT_DIR: &str = "STEM_SPLITTER_TEST_NEXT_DIR";
    if let Some(next) = env::var_os(NEXT_DIR) {
        let first_dir = env::current_dir().unwrap();
        let mut handle = ModelHandle {
            manifest: serde_json::from_str(
                r#"{"name":"test","sample_rate":44100,"window":4096,"hop":2048}"#,
            )
            .unwrap(),
            local_path: PathBuf::from("model.onnx"),
        };
        preload(&handle).unwrap();
        env::set_current_dir(next).unwrap();
        assert!(
            preload(&handle).is_err(),
            "the relative path now names another file"
        );
        handle.local_path = first_dir.join("model.onnx");
        preload(&handle).expect("the original absolute path should reuse the engine");
        return;
    }

    // Changing directory is process-wide, so isolate it from the other tests.
    let first = tempfile::tempdir().unwrap();
    let second = tempfile::tempdir().unwrap();
    fs::write(first.path().join("model.onnx"), b"first model").unwrap();
    fs::write(second.path().join("model.onnx"), b"second model").unwrap();
    let result = Command::new(env::current_exe().unwrap())
        .args([
            "--exact",
            "relative_model_path_is_pinned_to_its_working_directory",
        ])
        .current_dir(first.path())
        .env(NEXT_DIR, second.path())
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}\n{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
}
