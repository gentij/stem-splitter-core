#![cfg(not(feature = "engine-mock"))]

use std::{f64::consts::TAU, path::Path, process::Command, time::Instant};
use stem_splitter_core::{
    core::audio::write_audio, ensure_model, extract_file, io::crypto::verify_sha256, split_file,
    split_file_range, AudioData, SplitOptions, SplitResult, Stem,
};

const MANIFEST_URL: &str = "https://huggingface.co/gentij/htdemucs-ort/resolve/e658666494d741b77fdc0e95d223d541d3dc3a36/manifest.json";
const MODEL_SHA256: &str = "09dc165512d8ef7480bcb2cacea9dda82d571f8dbf421d8c44a2ca5568bec729";
const SAMPLE_RATE: u32 = 44_100;
const HOP: usize = 171_990;
const FRAMES: usize = 2 * HOP + 8_193;
const REGIONS: [usize; 7] = [
    0,
    88_200,
    HOP - 1024,
    HOP,
    2 * HOP - 1024,
    2 * HOP,
    FRAMES - 1024,
];
const POINTS_PER_REGION: usize = 16;
const STRIDE: usize = 67;
const SEAM_RADIUS: usize = 8;
const SEAM_STARTS: [usize; 2] = [HOP - SEAM_RADIUS, 2 * HOP - SEAM_RADIUS];
const SEAM_POINTS: usize = 2 * SEAM_RADIUS + 1;
const STEMS: [&str; 4] = ["vocals", "drums", "bass", "other"];
const RANGE_START: u64 = SAMPLE_RATE as u64 * 6 + 1_237;
const RANGE_END: u64 = RANGE_START + SAMPLE_RATE as u64 * 15;
const TIMING_FRAMES: usize = SAMPLE_RATE as usize * 32;
type StemSnapshot<const R: usize, const P: usize> = [[[i16; 2]; P]; R];
type Snapshot<const R: usize, const P: usize> = [StemSnapshot<R, P>; STEMS.len()];

#[derive(serde::Deserialize)]
struct CpuReference {
    regions: Snapshot<{ REGIONS.len() }, POINTS_PER_REGION>,
    seams: Snapshot<{ SEAM_STARTS.len() }, SEAM_POINTS>,
}

// A deterministic, non-silent stereo mix: different channel balances, pitched
// material and transients. No external recording or separate fixture download.
fn reference_input() -> AudioData {
    synthetic_input(FRAMES)
}

fn synthetic_input(frames: usize) -> AudioData {
    let mut samples = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        let t = i as f64 / f64::from(SAMPLE_RATE);
        let tone = |hz: f64| (TAU * hz * t).sin();
        let pulse = (t * 2.5).fract() / 2.5;
        let kick =
            0.29 * (TAU * (68.0 * pulse - 35.0 * pulse.powi(2))).sin() * (-32.0 * pulse).exp();
        let noise = ((i as u32).wrapping_mul(1_664_525).rotate_left(13) >> 16) as f64
            / f64::from(u16::MAX)
            - 0.5;
        let hat = noise * 0.21 * (-85.0 * (t * 5.0).fract() / 5.0).exp();
        let bass = 0.16 * (tone(55.0) + 0.3 * tone(110.0)) * (0.7 + 0.3 * tone(2.5));
        let chord = 0.06 * (tone(220.0) + tone(277.18) + tone(329.63));
        let lead = 0.09 * (TAU * 392.0 * t + 0.8 * tone(5.0)).sin() * (0.6 + 0.4 * tone(1.1));
        samples.push((kick + 0.7 * hat + 0.85 * bass + 0.95 * chord + 0.4 * lead) as f32);
        samples.push((0.8 * kick + hat + 0.65 * bass + 0.45 * chord + 1.1 * lead) as f32);
    }
    AudioData {
        samples,
        sample_rate: SAMPLE_RATE,
        channels: 2,
    }
}

fn read_stem(path: &Path, expected_frames: usize) -> Vec<i16> {
    let reader = hound::WavReader::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(reader.spec().sample_rate, SAMPLE_RATE);
    assert_eq!(reader.spec().channels, 2);
    assert_eq!(reader.spec().bits_per_sample, 16);
    assert_eq!(reader.spec().sample_format, hound::SampleFormat::Int);
    let pcm: Vec<i16> = reader
        .into_samples()
        .map(|sample| sample.unwrap())
        .collect();
    assert_eq!(
        pcm.len(),
        expected_frames * 2,
        "wrong duration: {}",
        path.display()
    );
    pcm
}

fn read_result(result: &SplitResult, expected_frames: usize) -> [Vec<i16>; STEMS.len()] {
    let paths = [
        Path::new(&result.vocals_path),
        Path::new(&result.drums_path),
        Path::new(&result.bass_path),
        Path::new(&result.other_path),
    ];
    paths.map(|path| read_stem(path, expected_frames))
}

fn snapshot<const R: usize, const P: usize>(
    samples: &[i16],
    starts: [usize; R],
    stride: usize,
) -> StemSnapshot<R, P> {
    starts.map(|start| {
        std::array::from_fn(|point| {
            let sample = 2 * (start + point * stride);
            [samples[sample], samples[sample + 1]]
        })
    })
}

fn compare_snapshots<const R: usize, const P: usize>(
    actual: &Snapshot<R, P>,
    reference: &Snapshot<R, P>,
    starts: [usize; R],
) -> Result<(), String> {
    for (stem, name) in STEMS.into_iter().enumerate() {
        for (region, start) in starts.into_iter().enumerate() {
            for channel in 0..2 {
                let mut squared_error = 0.0;
                let mut reference_energy = 0.0;
                let mut peak_error: f64 = 0.0;
                for (actual, reference) in actual[stem][region].iter().zip(&reference[stem][region])
                {
                    let expected = f64::from(reference[channel]);
                    let error = f64::from(actual[channel]) - expected;
                    squared_error += error * error;
                    reference_energy += expected * expected;
                    peak_error = peak_error.max(error.abs());
                }
                let reference_rms = (reference_energy / P as f64).sqrt();
                let rmse = (squared_error / P as f64).sqrt();
                // Small absolute floors in PCM units for quiet stems and
                // relative headroom for numeric variation on louder stems.
                let rmse_limit = 6.0 + 0.025 * reference_rms;
                let peak_limit = 15.0 + 0.06 * reference_rms;
                if rmse > rmse_limit || peak_error > peak_limit {
                    return Err(format!(
                        "{name} channel {channel} near frame {start}: RMSE {rmse:.2}/{rmse_limit:.2}, \
                         peak error {peak_error:.2}/{peak_limit:.2} (PCM16 units)"
                    ));
                }
            }
        }
    }
    Ok(())
}

fn assert_aligned_to_input(input: &[f32], stems: &[Vec<i16>; STEMS.len()]) {
    // The sum needn't equal the mixture sample for sample. Check its timing
    // independently of the recorded reference, allowing for imperfect separation.
    for start in REGIONS {
        let correlation = |lag: isize| {
            let mut sum_xy = 0.0;
            let mut sum_xx = 0.0;
            let mut sum_yy = 0.0;
            for i in (start + 32)..(start + 992) {
                for channel in 0..2 {
                    let j = i.checked_add_signed(lag).unwrap();
                    let x = f64::from(input[2 * i + channel]);
                    let y: f64 = stems
                        .iter()
                        .map(|samples| f64::from(samples[2 * j + channel]))
                        .sum();
                    sum_xy += x * y;
                    sum_xx += x * x;
                    sum_yy += y * y;
                }
            }
            sum_xy / (sum_xx * sum_yy).sqrt()
        };
        let peak = (-16..=16)
            .max_by(|a, b| correlation(*a).total_cmp(&correlation(*b)))
            .unwrap();
        let at_zero = correlation(0);
        assert!(
            at_zero >= 0.98 && peak.abs() <= 1,
            "misaligned near frame {start}: zero-lag correlation {at_zero:.4}, peak lag {peak} frames"
        );
    }
}

fn reference_snapshot() -> CpuReference {
    serde_json::from_str(include_str!("fixtures/htdemucs_cpu_pcm16.json")).unwrap()
}

#[test]
fn golden_comparison_allows_quantization_but_rejects_stem_and_boundary_changes() {
    let reference = reference_snapshot();
    let mut quantized = reference.regions;
    for frame in quantized.iter_mut().flatten().flatten() {
        frame[0] += 1;
        frame[1] -= 1;
    }
    compare_snapshots(&quantized, &reference.regions, REGIONS).unwrap();

    let mut swapped = reference.regions;
    swapped.swap(2, 3);
    assert!(compare_snapshots(&swapped, &reference.regions, REGIONS).is_err());

    let mut seam_glitch = reference.seams;
    // Change just one sample next to the hop (not the hop sample itself).
    seam_glitch[3][0][SEAM_RADIUS + 1][0] += 1000;
    assert!(compare_snapshots(&seam_glitch, &reference.seams, SEAM_STARTS).is_err());
}

#[test]
#[ignore = "real CPU inference; downloads the pinned ~200 MB HTDemucs artifact on a cache miss"]
fn real_model_cpu_matches_reference() {
    let handle = ensure_model("htdemucs_ort_v1", Some(MANIFEST_URL)).unwrap();
    assert!(
        verify_sha256(&handle.local_path, MODEL_SHA256).unwrap(),
        "unexpected baseline artifact: {}",
        handle.local_path.display()
    );
    assert_eq!(handle.manifest.hop, HOP);
    assert_eq!(handle.manifest.window, 2 * HOP);
    assert_eq!(handle.manifest.sample_rate, SAMPLE_RATE);

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("reference.wav");
    let output = dir.path().join("output");
    let audio = reference_input();
    write_audio(input.to_str().unwrap(), &audio).unwrap();

    let split = Command::new(env!("CARGO_BIN_EXE_stem-splitter"))
        .args([
            "split",
            "--quiet",
            "--manifest-url",
            MANIFEST_URL,
            "--input",
        ])
        .arg(&input)
        .arg("--output")
        .arg(&output)
        .env("STEMMER_FORCE_CPU", "1")
        .env_remove("STEMMER_EP_FORCE")
        .env_remove("STEMMER_EP_DISABLE")
        .env_remove("STEMMER_EP_CACHE_RESET")
        .env("STEMMER_ORT_INTRA_THREADS", "1")
        .env("STEMMER_ORT_INTER_THREADS", "1")
        .env("STEMMER_ORT_PARALLEL", "0")
        .env("RAYON_NUM_THREADS", "1")
        .output()
        .unwrap();
    assert!(
        split.status.success(),
        "real CPU split failed: {}",
        String::from_utf8_lossy(&split.stderr)
    );

    let pcm = STEMS.map(|stem| read_stem(&output.join(format!("reference_{stem}.wav")), FRAMES));
    let reference = reference_snapshot();
    let actual = pcm
        .each_ref()
        .map(|samples| snapshot(samples, REGIONS, STRIDE));
    let seams = pcm
        .each_ref()
        .map(|samples| snapshot(samples, SEAM_STARTS, 1));
    compare_snapshots(&actual, &reference.regions, REGIONS)
        .unwrap_or_else(|error| panic!("{error}"));
    compare_snapshots(&seams, &reference.seams, SEAM_STARTS)
        .unwrap_or_else(|error| panic!("{error}"));
    assert_aligned_to_input(&audio.samples, &pcm);

    // Confirm that the tolerance catches a one-frame shift in a real stem.
    let mut shifted = pcm[3].clone();
    shifted.rotate_left(2);
    let mut shifted_snapshot = actual;
    shifted_snapshot[3] = snapshot(&shifted, REGIONS, STRIDE);
    assert!(compare_snapshots(&shifted_snapshot, &reference.regions, REGIONS).is_err());
}

#[test]
#[ignore = "real CPU range inference and timing; downloads the pinned artifact on a cache miss"]
fn real_model_cpu_range_matches_full_split_and_measures_warm_latency() {
    const CHILD: &str = "STEMMER_TEST_REAL_CPU_RANGE_CHILD";
    // Set provider and thread options in a fresh process without changing the
    // parent test harness environment. Both timed calls reuse one warm engine.
    if std::env::var_os(CHILD).is_none() {
        let output = Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "real_model_cpu_range_matches_full_split_and_measures_warm_latency",
                "--ignored",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("STEMMER_FORCE_CPU", "1")
            .env_remove("STEMMER_EP_FORCE")
            .env_remove("STEMMER_EP_DISABLE")
            .env_remove("STEMMER_EP_CACHE_RESET")
            .env("STEMMER_ORT_INTRA_THREADS", "4")
            .env("STEMMER_ORT_INTER_THREADS", "1")
            .env("STEMMER_ORT_PARALLEL", "0")
            .env("RAYON_NUM_THREADS", "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "range test subprocess failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        eprint!("{}", String::from_utf8_lossy(&output.stderr));
        return;
    }

    let handle = ensure_model("htdemucs_ort_v1", Some(MANIFEST_URL)).unwrap();
    assert!(
        verify_sha256(&handle.local_path, MODEL_SHA256).unwrap(),
        "unexpected baseline artifact: {}",
        handle.local_path.display()
    );
    assert_eq!(handle.manifest.hop, HOP);
    assert_eq!(handle.manifest.sample_rate, SAMPLE_RATE);

    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("range_timing.wav");
    write_audio(input.to_str().unwrap(), &synthetic_input(TIMING_FRAMES)).unwrap();

    let options = |name: &str| SplitOptions {
        output_dir: dir.path().join(name).to_string_lossy().into_owned(),
        model_name: "htdemucs_ort_v1".into(),
        manifest_url_override: Some(MANIFEST_URL.into()),
    };

    // Warm the engine with one inference window before both measurements.
    split_file_range(input.to_str().unwrap(), 0..1, options("warmup")).unwrap();

    let full_start = Instant::now();
    let full = split_file(input.to_str().unwrap(), options("timed-full")).unwrap();
    let full_elapsed = full_start.elapsed();

    let range_start = Instant::now();
    let ranged = split_file_range(
        input.to_str().unwrap(),
        RANGE_START..RANGE_END,
        options("timed-range"),
    )
    .unwrap();
    let range_elapsed = range_start.elapsed();

    let full_pcm = read_result(&full, TIMING_FRAMES);
    let range_frames = (RANGE_END - RANGE_START) as usize;
    let range_pcm = read_result(&ranged, range_frames);
    for (stem, (full_samples, range_samples)) in full_pcm.iter().zip(&range_pcm).enumerate() {
        let start = RANGE_START as usize * 2;
        let end = RANGE_END as usize * 2;
        let expected = &full_samples[start..end];
        if let Some(index) = range_samples.iter().zip(expected).position(|(a, b)| a != b) {
            panic!(
                "{} differs from the full split at output frame {}, channel {}: {} != {}",
                STEMS[stem],
                index / 2,
                index % 2,
                range_samples[index],
                expected[index]
            );
        }
    }

    eprintln!(
        "warm CPU split latency (4 ORT intra-op threads): full 32s = {:.3}s, range 15s = {:.3}s",
        full_elapsed.as_secs_f64(),
        range_elapsed.as_secs_f64()
    );

    // Exercise named, selective exports across an inference seam while the
    // same model session is warm. Compare the short extraction byte-for-byte
    // with the corresponding region of the already-produced full outputs.
    let extract_start = HOP as u64 - 128;
    let extract_end = HOP as u64 + 128;
    let requested = [Stem::Other, Stem::Vocals];
    let exports = extract_file(
        input.to_str().unwrap(),
        Some(extract_start..extract_end),
        &requested,
        options("timed-extract"),
    )
    .unwrap();
    assert_eq!(
        exports.iter().map(|export| export.stem).collect::<Vec<_>>(),
        requested
    );

    let extract_frames = (extract_end - extract_start) as usize;
    let full_start = extract_start as usize * 2;
    let full_end = extract_end as usize * 2;
    for (export, expected_stem) in exports.iter().zip([&full_pcm[3], &full_pcm[0]]) {
        let extracted_pcm = read_stem(Path::new(&export.path), extract_frames);
        assert_eq!(
            extracted_pcm,
            expected_stem[full_start..full_end],
            "{} differs from its corresponding full output",
            export.stem.as_str()
        );
    }

    let mut extracted_names: Vec<_> = std::fs::read_dir(dir.path().join("timed-extract"))
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    extracted_names.sort();
    let mut returned_names: Vec<_> = exports
        .iter()
        .map(|export| Path::new(&export.path).file_name().unwrap().to_owned())
        .collect();
    returned_names.sort();
    assert_eq!(extracted_names, returned_names);
}
