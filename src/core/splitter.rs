use crate::{
    core::{
        audio::{read_audio, sample_to_i16, wav_writer_for_file, WavWriter, MAX_STEREO_WAV_FRAMES},
        dsp::{resample_audio, resampled_frame_index},
        engine,
    },
    error::Result,
    io::progress::{emit_split_progress, SplitProgress},
    model::model_manager::ensure_model,
    types::{AudioData, ModelManifest, SplitOptions, SplitResult},
};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;
use std::{
    collections::HashMap,
    fs,
    io::ErrorKind,
    ops::Range,
    path::{Path, PathBuf},
};
use tempfile::TempPath;

const STEM_NAMES: [&str; 4] = ["vocals", "drums", "bass", "other"];

struct StemOutput {
    stem_idx: usize,
    stem_name: &'static str,
    writer: WavWriter,
    staged_path: TempPath,
}

fn audio_frame_count(samples: &[f32], channels: u16) -> usize {
    let channels = usize::from(channels.max(1));
    samples.len() / channels
}

fn fill_stereo_window(
    samples: &[f32],
    channels: u16,
    start_frame: usize,
    left_raw: &mut [f32],
    right_raw: &mut [f32],
) {
    let channels = usize::from(channels.max(1));

    for i in 0..left_raw.len() {
        let frame = start_frame + i;
        let base = frame * channels;
        if base >= samples.len() {
            left_raw[i] = 0.0;
            right_raw[i] = 0.0;
            continue;
        }

        let left = samples[base];
        let right = if channels == 1 {
            left
        } else {
            samples.get(base + 1).copied().unwrap_or(left)
        };

        left_raw[i] = left;
        right_raw[i] = right;
    }
}

fn build_output_paths(input_path: &str, output_dir: &Path) -> [PathBuf; 4] {
    let file_stem = Path::new(input_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    STEM_NAMES.map(|stem| output_dir.join(format!("{file_stem}_{stem}.wav")))
}

#[cfg(windows)]
fn extended_windows_path(path: &Path) -> PathBuf {
    use std::ffi::OsString;
    use std::path::{Component, Prefix};

    let mut components = path.components();
    let Some(Component::Prefix(prefix)) = components.next() else {
        return path.to_owned();
    };
    let mut root = OsString::from(r"\\?\");
    match prefix.kind() {
        Prefix::Disk(drive) => root.push(format!("{}:\\", char::from(drive))),
        Prefix::UNC(server, share) => {
            root.push("UNC\\");
            root.push(server);
            root.push("\\");
            root.push(share);
            root.push("\\");
        }
        _ => return path.to_owned(),
    }
    let mut result = PathBuf::from(root);
    for component in components {
        if component != Component::RootDir {
            result.push(component.as_os_str());
        }
    }
    result
}

fn ensure_targets_vacant(paths: &[PathBuf]) -> Result<()> {
    for path in paths {
        match fs::symlink_metadata(path) {
            Err(err) if err.kind() == ErrorKind::NotFound => {}
            Err(err) => {
                return Err(anyhow::Error::from(err)
                    .context(format!("Check stem output {}", path.display()))
                    .into())
            }
            Ok(_) => {
                return Err(anyhow::anyhow!(
                    "Stem output already exists: {}. Choose another output directory.",
                    path.display()
                )
                .into())
            }
        }
    }
    Ok(())
}

fn publish_stems(finalized: Vec<TempPath>, destinations: &[PathBuf]) -> Result<()> {
    if finalized.len() != destinations.len() {
        return Err(anyhow::anyhow!("Not all stems were finalized").into());
    }
    let mut published: Vec<&PathBuf> = Vec::with_capacity(destinations.len());
    for (staged, destination) in finalized.into_iter().zip(destinations) {
        // A vacancy check alone would race with another export creating this path.
        if let Err(err) = staged.persist_noclobber(destination) {
            let mut error = anyhow::Error::from(err.error)
                .context(format!("Could not publish stem {}", destination.display()));
            for path in published.into_iter().rev() {
                if let Err(rollback) = fs::remove_file(path) {
                    if rollback.kind() != ErrorKind::NotFound {
                        error = error.context(format!(
                            "Could not roll back stem {}: {rollback}",
                            path.display()
                        ));
                    }
                }
            }
            return Err(error.into());
        }
        published.push(destination);
    }
    Ok(())
}

fn build_stem_outputs(
    names: &[String],
    stems_count: usize,
    sample_rate: u32,
    staging_dir: &Path,
) -> Result<Vec<StemOutput>> {
    let mut name_idx: HashMap<String, usize> = HashMap::new();
    for (i, name) in names.iter().enumerate() {
        name_idx.insert(name.to_lowercase(), i);
    }

    let get_idx = |key: &str, fallback: usize| -> usize {
        name_idx
            .get(key)
            .copied()
            .unwrap_or(fallback.min(stems_count.saturating_sub(1)))
    };

    let mut builder = tempfile::Builder::new();
    builder.prefix("wav-");
    #[cfg(unix)]
    builder.permissions(fs::Permissions::from_mode(0o666));

    STEM_NAMES
        .into_iter()
        .enumerate()
        .map(|(idx, stem_name)| {
            let (file, staged_path) = builder.tempfile_in(staging_dir)?.into_parts();
            let writer = wav_writer_for_file(file, sample_rate, 2)?;
            Ok(StemOutput {
                stem_idx: get_idx(stem_name, idx),
                stem_name,
                writer,
                staged_path,
            })
        })
        .collect()
}

pub(crate) fn validate_manifest(manifest: &ModelManifest) -> Result<()> {
    if manifest.sample_rate != 44100 {
        return Err(anyhow::anyhow!("Currently expecting 44.1k model").into());
    }
    if manifest.window == 0 || manifest.hop == 0 || manifest.hop > manifest.window {
        return Err(anyhow::anyhow!("Bad win/hop in manifest").into());
    }
    #[cfg(not(feature = "engine-mock"))]
    if manifest.window != engine::DEMUCS_T {
        return Err(anyhow::anyhow!(
            "Bad window length {} (expected {})",
            manifest.window,
            engine::DEMUCS_T
        )
        .into());
    }
    Ok(())
}

pub fn split_file(input_path: &str, opts: SplitOptions) -> Result<SplitResult> {
    split_file_impl(input_path, opts, None)
}

/// Split a half-open range (`start..end`) in decoded source frames, before
/// resampling. Endpoints are rounded independently onto the model's timeline.
/// Empty, reversed, out-of-bounds, or sub-frame selections are errors.
///
/// Only windows that contribute to the selection are inferred, using the
/// original track's window grid and audio context. Input is still decoded and
/// resampled in full. Use a separate `opts.output_dir` for preview artifacts.
pub fn split_file_range(
    input_path: &str,
    range: Range<u64>,
    opts: SplitOptions,
) -> Result<SplitResult> {
    if range.start >= range.end {
        return Err(anyhow::anyhow!("Range start must be before its end").into());
    }
    split_file_impl(input_path, opts, Some(range))
}

fn read_split_audio(input_path: &str) -> Result<AudioData> {
    emit_split_progress(SplitProgress::Stage("read_audio"));
    let audio = read_audio(input_path)?;
    if audio_frame_count(&audio.samples, audio.channels) == 0 {
        return Err(anyhow::anyhow!("Empty audio").into());
    }
    Ok(audio)
}

fn split_file_impl(
    input_path: &str,
    opts: SplitOptions,
    source_range: Option<Range<u64>>,
) -> Result<SplitResult> {
    let output_dir = Path::new(&opts.output_dir);
    let output_root = std::path::absolute(if opts.output_dir.is_empty() {
        Path::new(".")
    } else {
        output_dir
    })?;
    let output_paths = build_output_paths(input_path, output_dir);
    ensure_targets_vacant(&build_output_paths(input_path, &output_root))?;

    // Reject out-of-bounds previews before resolving the model. Keep the
    // existing full split's initialization and progress stages in order.
    let range_audio = if let Some(range) = source_range {
        let audio = read_split_audio(input_path)?;
        let frames = audio_frame_count(&audio.samples, audio.channels);
        if range.end > frames as u64 {
            return Err(anyhow::anyhow!(
                "Range {}..{} is outside the decoded input ({} frames)",
                range.start,
                range.end,
                frames
            )
            .into());
        }
        Some((audio, range.start as usize..range.end as usize))
    } else {
        None
    };

    emit_split_progress(SplitProgress::Stage("resolve_model"));
    let handle = ensure_model(&opts.model_name, opts.manifest_url_override.as_deref())?;

    emit_split_progress(SplitProgress::Stage("engine_preload"));
    engine::preload(&handle)?;

    let mf = engine::manifest();
    validate_manifest(mf)?;

    let (audio, range) = match range_audio {
        Some((audio, range)) => (audio, Some(range)),
        None => (read_split_audio(input_path)?, None),
    };
    let source_frames = audio_frame_count(&audio.samples, audio.channels);
    let source_rate = audio.sample_rate;
    let audio = resample_audio(audio, mf.sample_rate, MAX_STEREO_WAV_FRAMES)?;
    let n = audio_frame_count(&audio.samples, audio.channels);
    let selection = if let Some(range) = range {
        // Bounds were checked on the source timeline and the entire resampled
        // buffer fits in usize, so the mapped offsets fit as well.
        let to_frame = |i| resampled_frame_index(i, source_rate, mf.sample_rate) as usize;
        let start = to_frame(range.start);
        let end = if range.end == source_frames {
            // A nonempty input that rounds below one frame retains one frame
            // at EOF, just as in a full export.
            n
        } else {
            to_frame(range.end)
        };
        if start >= end {
            return Err(anyhow::anyhow!(
                "Selected range contains no frames at {} Hz",
                mf.sample_rate
            )
            .into());
        }
        start..end
    } else {
        0..n
    };

    let win = mf.window;
    let hop = mf.hop;

    if std::env::var("DEBUG_STEMS").is_ok() {
        eprintln!(
            "Window settings: win={}, hop={}, overlap={}",
            win,
            hop,
            win - hop
        );
    }

    let names = if mf.stems.is_empty() {
        vec![
            "vocals".into(),
            "drums".into(),
            "bass".into(),
            "other".into(),
        ]
    } else {
        mf.stems.clone()
    };

    fs::create_dir_all(&output_root)?;
    // Use extended-length paths for tempfile's native Windows rename without
    // asking a network share for the canonical names of its ancestors.
    #[cfg(windows)]
    let output_root = extended_windows_path(&output_root);
    let destinations = build_output_paths(input_path, &output_root);
    let mut staging_builder = tempfile::Builder::new();
    staging_builder.prefix(".stem-splitter-");
    #[cfg(unix)]
    staging_builder.permissions(fs::Permissions::from_mode(0o700));
    let staging = staging_builder.tempdir_in(&output_root)?;

    let mut left_raw = vec![0f32; win];
    let mut right_raw = vec![0f32; win];
    let mut stem_outputs: Vec<StemOutput> = Vec::new();

    // Keep the same hop grid as a full split. A window reads through its
    // normal end (past the requested end when possible), and only its
    // intersection with the selection is written.
    let first_pos = selection.start / hop * hop;
    let total_chunks = (selection.end - first_pos).div_ceil(hop);

    emit_split_progress(SplitProgress::Stage("infer"));
    for (chunk_index, pos) in (first_pos..selection.end).step_by(hop).enumerate() {
        fill_stereo_window(
            &audio.samples,
            audio.channels,
            pos,
            &mut left_raw,
            &mut right_raw,
        );

        let out = engine::run_window_demucs(&left_raw, &right_raw)?;
        let (stems_count, _, t_out) = (out.shape()[0], out.shape()[1], out.shape()[2]);

        if chunk_index == 0 {
            stem_outputs = build_stem_outputs(&names, stems_count, mf.sample_rate, staging.path())?;
        }

        let copy_start = selection.start.saturating_sub(pos);
        let copy_end = hop.min(selection.end - pos);
        if t_out < copy_end {
            return Err(anyhow::anyhow!("Inference returned fewer frames than needed").into());
        }
        for stem_output in &mut stem_outputs {
            for i in copy_start..copy_end {
                stem_output
                    .writer
                    .write_sample(sample_to_i16(out[(stem_output.stem_idx, 0, i)]))
                    .map_err(anyhow::Error::from)?;
                stem_output
                    .writer
                    .write_sample(sample_to_i16(out[(stem_output.stem_idx, 1, i)]))
                    .map_err(anyhow::Error::from)?;
            }
        }

        let chunk_done = chunk_index + 1;
        emit_split_progress(SplitProgress::Chunks {
            done: chunk_done,
            total: total_chunks,
            percent: chunk_done as f32 / total_chunks as f32 * 100.0,
        });
    }

    emit_split_progress(SplitProgress::Stage("write_stems"));
    let mut finalized = Vec::with_capacity(stem_outputs.len());
    for (idx, stem_output) in stem_outputs.into_iter().enumerate() {
        emit_split_progress(SplitProgress::Writing {
            stem: stem_output.stem_name.into(),
            done: idx + 1,
            total: 4,
            percent: (idx + 1) as f32 / 4.0 * 100.0,
        });
        stem_output.writer.finalize().map_err(anyhow::Error::from)?;
        finalized.push(stem_output.staged_path);
    }

    emit_split_progress(SplitProgress::Stage("finalize"));
    publish_stems(finalized, &destinations)?;
    drop(staging);
    emit_split_progress(SplitProgress::Finished);

    let [vocals_path, drums_path, bass_path, other_path] =
        output_paths.map(|path| path.to_string_lossy().into_owned());
    Ok(SplitResult {
        vocals_path,
        drums_path,
        bass_path,
        other_path,
    })
}

#[cfg(test)]
mod export_tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[cfg(windows)]
    #[test]
    fn windows_publication_paths_keep_drive_and_unc_roots() {
        for (path, expected) in [
            (r"C:/exports/song", r"\\?\C:\exports\song"),
            (r"\\server\share\exports", r"\\?\UNC\server\share\exports"),
            (r"\\?\C:\exports", r"\\?\C:\exports"),
        ] {
            assert_eq!(
                extended_windows_path(Path::new(path)).as_os_str(),
                std::ffi::OsStr::new(expected)
            );
        }
    }

    #[test]
    fn racing_publishers_leave_one_complete_set() {
        let output_dir = tempfile::tempdir().unwrap();
        let paths = build_output_paths("song.wav", output_dir.path());
        let stage = |bytes: &[u8]| {
            paths
                .iter()
                .map(|_| {
                    let file = NamedTempFile::new_in(output_dir.path()).unwrap();
                    fs::write(file.path(), bytes).unwrap();
                    file.into_temp_path()
                })
                .collect()
        };
        let a = stage(b"export a");
        let b = stage(b"export b");
        let start = std::sync::Barrier::new(2);
        let (a, b) = std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                start.wait();
                publish_stems(a, &paths)
            });
            start.wait();
            let second = publish_stems(b, &paths);
            (first.join().unwrap(), second)
        });
        assert_ne!(a.is_ok(), b.is_ok());
        let expected = if a.is_ok() { b"export a" } else { b"export b" };
        for path in paths {
            assert_eq!(fs::read(path).unwrap(), expected);
        }
        assert_eq!(fs::read_dir(output_dir.path()).unwrap().count(), 4);
    }

    #[cfg(unix)]
    #[test]
    fn dangling_output_symlink_counts_as_occupied() {
        let output_dir = tempfile::tempdir().unwrap();
        let paths = build_output_paths("song.wav", output_dir.path());
        let missing = output_dir.path().join("missing");
        std::os::unix::fs::symlink(&missing, &paths[1]).unwrap();
        assert!(ensure_targets_vacant(&paths).is_err());
        assert_eq!(fs::read_link(&paths[1]).unwrap(), missing);
        assert!(!missing.exists());
    }
}
