#![cfg(feature = "engine-mock")]

use httpmock::prelude::*;
use sha2::{Digest, Sha256};
use std::f32::consts::PI;
use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tempfile::tempdir;

use hound;
use stem_splitter_core::core::audio::write_audio;
use stem_splitter_core::core::splitter::split_file;
use stem_splitter_core::{
    extract_file, set_split_progress_callback, split_file_range, AudioData, SplitOptions,
    SplitProgress, Stem,
};

// Compute hex sha256 for arbitrary bytes
fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    hex::encode(h.finalize())
}

fn manifest_json(model_name: &str, model_url: &str, sha_hex: &str) -> String {
    format!(
        r#"{{
  "name": "{model_name}",
  "version": "1.0.0",
  "backend": "onnx",
  "sample_rate": 44100,
  "window": 4096,
  "hop": 2048,
  "stems": ["vocals","drums","bass","other"],
  "input_layout": "BCT",
  "output_layout": "BSCT",
  "artifacts": [
    {{
      "file": "mock.onnx",
      "url": "{url}",
      "sha256": "{sha}",
      "size_bytes": 0
    }}
  ]
}}"#,
        url = model_url,
        sha = sha_hex
    )
}

#[test]
fn split_file_preserves_duration_and_alignment_across_sample_rates() {
    let tmp = tempdir().unwrap();
    std::env::set_var("XDG_CACHE_HOME", tmp.path());

    let out_dir = tmp.path().join("out");
    fs::create_dir_all(&out_dir).unwrap();
    let saw_chunk = Arc::new(AtomicBool::new(false));
    let chunk_progress = Arc::new(Mutex::new(Vec::new()));
    let writing_progress = Arc::new(Mutex::new(Vec::new()));
    let finished = Arc::new(AtomicUsize::new(0));
    let late_collision = Arc::new(Mutex::new(None::<std::path::PathBuf>));
    set_split_progress_callback({
        let out_dir = out_dir.clone();
        let saw_chunk = Arc::clone(&saw_chunk);
        let chunk_progress = Arc::clone(&chunk_progress);
        let writing_progress = Arc::clone(&writing_progress);
        let finished = Arc::clone(&finished);
        let late_collision = Arc::clone(&late_collision);
        move |progress| {
            if let SplitProgress::Chunks { done, total, .. } = progress {
                chunk_progress.lock().unwrap().push((done, total));
            }
            if let SplitProgress::Writing {
                ref stem,
                done,
                total,
                percent,
            } = progress
            {
                writing_progress
                    .lock()
                    .unwrap()
                    .push((stem.clone(), done, total, percent));
            }
            if matches!(progress, SplitProgress::Chunks { .. })
                && !saw_chunk.swap(true, Ordering::Relaxed)
            {
                assert!(
                    fs::read_dir(&out_dir).unwrap().all(|entry| entry
                        .unwrap()
                        .file_name()
                        .to_string_lossy()
                        .starts_with('.')),
                    "the first export must not be published while inference is running"
                );
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let staging = fs::read_dir(&out_dir).unwrap().next().unwrap().unwrap();
                    assert!(staging.file_type().unwrap().is_dir());
                    assert_eq!(
                        staging.metadata().unwrap().permissions().mode() & 0o077,
                        0,
                        "the staging directory must be accessible only to its owner"
                    );
                }
            }
            if matches!(progress, SplitProgress::Stage("finalize")) {
                if let Some(path) = late_collision.lock().unwrap().take() {
                    fs::write(path, b"created by another exporter").unwrap();
                }
            }
            if matches!(progress, SplitProgress::Finished) {
                finished.fetch_add(1, Ordering::Relaxed);
            }
        }
    });

    let server = MockServer::start();
    let model_name = tmp.path().file_name().unwrap().to_string_lossy();
    let manifest_path = format!("/{model_name}.json");
    let model_body = format!("this is the mock onnx payload for {model_name}");
    let model_sha = sha256_hex(model_body.as_bytes());

    let mut model = server.mock(|when, then| {
        when.method(GET).path("/mock.onnx");
        then.status(200)
            .header("Content-Length", model_body.len().to_string().as_str())
            .body(model_body.as_bytes());
    });

    let mut manifest = server.mock(|when, then| {
        when.method(GET).path(manifest_path.as_str());
        then.status(200)
            .header("Content-Type", "application/json")
            .body(manifest_json(
                &model_name,
                &format!("{}/mock.onnx", server.base_url()),
                &model_sha,
            ));
    });

    let manifest_url = format!("{}{manifest_path}", server.base_url());

    let opts = SplitOptions {
        model_name: "ignored".into(),
        manifest_url_override: Some(manifest_url.clone()),
        output_dir: out_dir.to_string_lossy().into(),
    };

    for (sample_rate, frames, channels, expected_frames) in [
        (44_100, 8000, 2, 8000),
        (48_000, 9601, 2, 8821),
        // Long enough for the comparison to include samples from the flush block.
        (48_000, 10_080, 2, 9261),
        (96_000, 19_203, 1, 8821),
        (22_050, 2206, 1, 4412),
        (96_000, 1, 1, 1),
    ] {
        let in_wav = tmp.path().join(format!("in_{sample_rate}_{frames}.wav"));
        let mut samples = Vec::with_capacity(frames * usize::from(channels));
        for i in 0..frames {
            let t = i as f32 / sample_rate as f32;
            samples.push(if frames == 1 {
                0.2
            } else {
                (2.0 * PI * 440.0 * t).sin() * 0.2
            });
            if channels == 2 {
                samples.push((2.0 * PI * 660.0 * t).sin() * 0.2);
            }
        }
        write_audio(
            in_wav.to_str().unwrap(),
            &AudioData {
                samples,
                sample_rate,
                channels,
            },
        )
        .unwrap();

        let res = split_file(in_wav.to_str().unwrap(), opts.clone()).expect("split_file failed");
        for p in [
            res.vocals_path,
            res.drums_path,
            res.bass_path,
            res.other_path,
        ] {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let input_mode = fs::metadata(&in_wav).unwrap().permissions().mode() & 0o777;
                let output_mode = fs::metadata(&p).unwrap().permissions().mode() & 0o777;
                assert_eq!(output_mode, input_mode, "WAV exports must honor the umask");
            }
            let reader = hound::WavReader::open(&p).unwrap();
            assert_eq!(reader.spec().channels, 2);
            assert_eq!(reader.spec().sample_rate, 44_100);
            let samples: Vec<i16> = reader
                .into_samples()
                .map(|sample| sample.unwrap())
                .collect();
            assert_eq!(samples.len() / 2, expected_frames, "wrong duration: {p}");
            if frames == 1 {
                assert!(samples[0] > 1000 && samples[0] == samples[1], "{p}");
            }

            // Compare both channels to the original tones on the 44.1 kHz timeline.
            // Skip the edges, where filtering a finite signal can affect the waveform.
            for i in 256..expected_frames.saturating_sub(256) {
                let t = i as f32 / 44_100.0;
                let right_hz = if channels == 2 { 660.0 } else { 440.0 };
                for (channel, hz) in [440.0, right_hz].into_iter().enumerate() {
                    let expected = (2.0 * PI * hz * t).sin() * 0.2;
                    let actual = f32::from(samples[2 * i + channel]) / f32::from(i16::MAX);
                    assert!((actual - expected).abs() < 0.002, "misaligned {p} at frame {i}, channel {channel}: expected {expected}, got {actual}");
                }
            }
        }
    }
    assert!(saw_chunk.load(Ordering::Relaxed));

    let range_input = tmp.path().join("in_48000_9601.wav");
    let input = range_input.to_str().unwrap();
    let read_pcm = |path| {
        let reader = hound::WavReader::open(path).unwrap();
        assert_eq!(reader.spec().sample_rate, 44_100);
        assert_eq!(reader.spec().channels, 2);
        reader
            .into_samples::<i16>()
            .collect::<Result<Vec<_>, _>>()
            .unwrap()
    };
    // Source endpoints are rounded independently onto the 44.1 kHz timeline.
    // The first case skips the initial hop and crosses a seam; the second ends at EOF.
    for (range, expected, expected_progress) in [
        (3001..5660, 2757..5200, &[(1, 2), (2, 2)][..]),
        (9600..9601, 8820..8821, &[(1, 1)][..]),
    ] {
        let preview_dir = tmp.path().join(format!("preview-{}", range.start));
        let preview_opts = SplitOptions {
            output_dir: preview_dir.to_str().unwrap().into(),
            ..opts.clone()
        };
        chunk_progress.lock().unwrap().clear();
        let preview = split_file_range(input, range, preview_opts).unwrap();
        assert_eq!(*chunk_progress.lock().unwrap(), expected_progress);
        for (stem, path) in [
            ("vocals", preview.vocals_path),
            ("drums", preview.drums_path),
            ("bass", preview.bass_path),
            ("other", preview.other_path),
        ] {
            assert_eq!(
                std::path::Path::new(&path).parent(),
                Some(preview_dir.as_path())
            );
            let full = read_pcm(out_dir.join(format!("in_48000_9601_{stem}.wav")));
            assert_eq!(
                read_pcm(path.into()),
                full[2 * expected.start..2 * expected.end],
                "{stem} range was not an exactly aligned crop"
            );
        }
    }

    let extracts_dir = tmp.path().join("extracts");
    fs::create_dir(&extracts_dir).unwrap();
    let omitted = extracts_dir.join("in_48000_9601_frames-3001-5660_drums.wav");
    fs::write(&omitted, b"not part of this job").unwrap();
    let extract_opts = SplitOptions {
        output_dir: extracts_dir.to_str().unwrap().into(),
        ..opts.clone()
    };
    chunk_progress.lock().unwrap().clear();
    writing_progress.lock().unwrap().clear();
    let exports = extract_file(
        input,
        Some(3001..5660),
        &[Stem::Bass, Stem::Vocals],
        extract_opts.clone(),
    )
    .unwrap();
    assert_eq!(*chunk_progress.lock().unwrap(), [(1, 2), (2, 2)]);
    assert_eq!(
        *writing_progress.lock().unwrap(),
        [("bass".into(), 1, 2, 50.0), ("vocals".into(), 2, 2, 100.0),]
    );
    assert_eq!(
        exports.iter().map(|export| export.stem).collect::<Vec<_>>(),
        [Stem::Bass, Stem::Vocals]
    );
    for (export, stem) in exports.into_iter().zip(["bass", "vocals"]) {
        assert_eq!(
            std::path::Path::new(&export.path),
            extracts_dir.join(format!("in_48000_9601_frames-3001-5660_{stem}.wav"))
        );
        let full = read_pcm(out_dir.join(format!("in_48000_9601_{stem}.wav")));
        assert_eq!(read_pcm(export.path.into()), full[2 * 2757..2 * 5200]);
    }
    assert_eq!(fs::read(&omitted).unwrap(), b"not part of this job");
    assert_eq!(fs::read_dir(&extracts_dir).unwrap().count(), 3);

    let second =
        extract_file(input, Some(9600..9601), &[Stem::Bass], extract_opts.clone()).unwrap();
    assert_eq!(second.len(), 1);
    assert!(second[0]
        .path
        .ends_with("in_48000_9601_frames-9600-9601_bass.wav"));
    let whole = extract_file(input, None, &[Stem::Bass], extract_opts.clone()).unwrap();
    let whole_path = extracts_dir.join("in_48000_9601_bass.wav");
    assert_eq!(std::path::Path::new(&whole[0].path), whole_path);
    assert_eq!(
        read_pcm(whole_path),
        read_pcm(out_dir.join("in_48000_9601_bass.wav"))
    );
    let err =
        extract_file(input, Some(3001..5660), &[Stem::Bass], extract_opts.clone()).unwrap_err();
    assert!(err.to_string().contains("Stem output already exists"));

    let collision = extracts_dir.join("in_48000_9601_frames-4000-4200_bass.wav");
    *late_collision.lock().unwrap() = Some(collision.clone());
    let err = extract_file(
        input,
        Some(4000..4200),
        &[Stem::Other, Stem::Bass],
        extract_opts,
    )
    .unwrap_err();
    assert!(err.to_string().contains("Could not publish stem"));
    assert_eq!(
        fs::read(&collision).unwrap(),
        b"created by another exporter"
    );
    assert!(!extracts_dir
        .join("in_48000_9601_frames-4000-4200_other.wav")
        .exists());
    assert_eq!(fs::read_dir(&extracts_dir).unwrap().count(), 6);

    let invalid_dir = tmp.path().join("invalid-preview");
    for (range, reason) in [
        (5..5, "start must be before"),
        (std::ops::Range { start: 6, end: 5 }, "start must be before"),
        (9601..9602, "outside"),
        (0..u64::MAX, "outside"),
        (6..7, "no frames"),
    ] {
        let err = split_file_range(
            input,
            range,
            SplitOptions {
                output_dir: invalid_dir.to_str().unwrap().into(),
                ..opts.clone()
            },
        )
        .unwrap_err();
        assert!(err.to_string().contains(reason), "{err}");
        assert!(!invalid_dir.exists());
    }

    let first_input = tmp.path().join("in_44100_8000.wav");
    let original_stem = out_dir.join("in_44100_8000_vocals.wav");
    let original_bytes = fs::read(&original_stem).unwrap();
    let other_input = tmp
        .path()
        .join("another_album")
        .join(first_input.file_name().unwrap());
    fs::create_dir(other_input.parent().unwrap()).unwrap();
    fs::copy(&first_input, &other_input).unwrap();
    let error = split_file(other_input.to_str().unwrap(), opts.clone()).unwrap_err();
    assert!(error.to_string().contains("Stem output already exists"));
    assert_eq!(fs::read(&original_stem).unwrap(), original_bytes);

    let late_dir = tmp.path().join("late_collision");
    let occupied = late_dir.join("in_44100_8000_drums.wav");
    *late_collision.lock().unwrap() = Some(occupied.clone());
    let finished_before = finished.load(Ordering::Relaxed);
    let error = split_file(
        first_input.to_str().unwrap(),
        SplitOptions {
            output_dir: late_dir.to_string_lossy().into_owned(),
            ..opts.clone()
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("Could not publish stem"));
    assert_eq!(fs::read(&occupied).unwrap(), b"created by another exporter");
    assert_eq!(fs::read_dir(&late_dir).unwrap().count(), 1);
    assert_eq!(finished.load(Ordering::Relaxed), finished_before);

    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let mut long_dir = tmp.path().join("long");
        while long_dir.as_os_str().encode_wide().count() < 280 {
            long_dir.push("nested-output-directory");
        }
        let result = split_file(
            first_input.to_str().unwrap(),
            SplitOptions {
                output_dir: long_dir.to_str().unwrap().into(),
                ..opts.clone()
            },
        )
        .expect("publishing WAVs in a long Windows path must work");
        let expected = long_dir.join("in_44100_8000_vocals.wav");
        assert_eq!(std::path::Path::new(&result.vocals_path), expected);
        assert!(expected.is_file());
    }

    let unsupported_wav = tmp.path().join("unsupported_rate.wav");
    write_audio(
        unsupported_wav.to_str().unwrap(),
        &AudioData {
            samples: vec![0.2; 16],
            sample_rate: 133_001,
            channels: 1,
        },
    )
    .unwrap();
    let error = split_file(unsupported_wav.to_str().unwrap(), opts.clone()).unwrap_err();
    assert!(error.to_string().contains("Unsupported resampling ratio"));

    manifest.delete();
    let mut incompatible = server.mock(|when, then| {
        when.method(GET).path(manifest_path.as_str());
        then.status(200).body(
            manifest_json(
                &model_name,
                &format!("{}/mock.onnx", server.base_url()),
                &model_sha,
            )
            .replace("\"sample_rate\": 44100", "\"sample_rate\": 48000"),
        );
    });
    let result = Command::new(env!("CARGO_BIN_EXE_stem-splitter"))
        .args([
            "prepare",
            "--refresh",
            "--quiet",
            "--manifest-url",
            &manifest_url,
        ])
        .output()
        .unwrap();
    assert!(!result.status.success(), "refresh accepted a 48 kHz model");
    assert!(String::from_utf8_lossy(&result.stderr).contains("44.1k"));
    incompatible.assert_hits(1);
    incompatible.delete();

    model.delete();
    let unavailable = server.mock(|when, then| {
        when.method(GET);
        then.status(503);
    });
    let output_dir = tmp.path().join("offline");
    let output = Command::new(env!("CARGO_BIN_EXE_stem-splitter"))
        .args(["split", "--quiet", "--manifest-url", &manifest_url])
        .arg("--input")
        .arg(tmp.path().join("in_44100_8000.wav"))
        .arg("--output")
        .arg(&output_dir)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "fresh process could not split offline: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    unavailable.assert_hits(0);
    assert!(output_dir.join("in_44100_8000_vocals.wav").is_file());
}
