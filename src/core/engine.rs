#![cfg_attr(feature = "engine-mock", allow(dead_code, unused_imports))]

use crate::{
    core::{
        dsp::{
            istft_cac_stereo_sources_add_into, stft_cac_stereo_centered_into, IstftBatchWorkspace,
        },
        ep,
    },
    error::{Result, StemError},
    io::ep_cache,
    model::model_manager::ModelHandle,
    types::ModelManifest,
};

use anyhow::anyhow;
use ndarray::Array3;
use once_cell::sync::OnceCell;
use ort::{
    session::{
        builder::{GraphOptimizationLevel, SessionBuilder},
        Session,
    },
    value::{TensorRef, Value},
};
use std::{num::NonZeroUsize, path::PathBuf, sync::Mutex, time::Instant};

static ENGINE: OnceCell<LoadedEngine<EngineState>> = OnceCell::new();
static AVAILABLE_THREADS: OnceCell<NonZeroUsize> = OnceCell::new();
static ORT_INIT: OnceCell<()> = OnceCell::new();
#[cfg(not(feature = "engine-mock"))]
static PRELOAD_PROBE_INPUT: OnceCell<(Vec<f32>, Vec<f32>)> = OnceCell::new();

pub(crate) const DEMUCS_T: usize = 343_980;
const DEMUCS_F: usize = 2048;
const DEMUCS_FRAMES: usize = 336;
const DEMUCS_NFFT: usize = 4096;
const DEMUCS_HOP: usize = 1024;

#[derive(Clone, PartialEq, Eq)]
struct EngineIdentity {
    model_path: PathBuf,
    manifest: ModelManifest,
    config: EngineConfig,
}

impl EngineIdentity {
    fn from_handle(h: &ModelHandle) -> Result<Self> {
        Ok(Self {
            // CPU fallback must reopen the same path even if the caller changes
            // the working directory after the engine has been initialized.
            model_path: std::path::absolute(&h.local_path)?,
            manifest: h.manifest.clone(),
            config: EngineConfig::from_env()?,
        })
    }
}

#[derive(Clone, PartialEq, Eq)]
struct EngineConfig {
    providers: ep::ProviderOptions,
    available_threads: NonZeroUsize,
    intra_threads: Option<usize>,
    inter_threads: usize,
    parallel_execution: bool,
}

impl EngineConfig {
    fn from_env() -> Result<Self> {
        Ok(Self {
            providers: ep::ProviderOptions::from_env()?,
            // Discover defaults once so callers with different thread affinity
            // still agree on the process's default configuration.
            available_threads: *AVAILABLE_THREADS.get_or_init(|| {
                std::thread::available_parallelism()
                    .unwrap_or_else(|_| NonZeroUsize::new(4).unwrap())
            }),
            intra_threads: parse_env_usize("STEMMER_ORT_INTRA_THREADS"),
            inter_threads: parse_env_usize("STEMMER_ORT_INTER_THREADS").unwrap_or(1),
            parallel_execution: parse_env_bool("STEMMER_ORT_PARALLEL").unwrap_or(false),
        })
    }

    fn xnnpack_threads(&self) -> NonZeroUsize {
        self.intra_threads
            .and_then(NonZeroUsize::new)
            .unwrap_or(self.available_threads)
    }
}

struct LoadedEngine<T> {
    identity: EngineIdentity,
    state: T,
}

fn preload_in<T>(
    slot: &OnceCell<LoadedEngine<T>>,
    requested: EngineIdentity,
    build: impl FnOnce(&EngineIdentity) -> Result<T>,
) -> Result<()> {
    let engine = slot.get_or_try_init::<_, StemError>(|| {
        let state = build(&requested)?;
        Ok(LoadedEngine {
            identity: requested.clone(),
            state,
        })
    })?;

    if requested != engine.identity {
        return Err(anyhow!(
            "Engine already initialized with a different model or execution configuration; start a new process to switch"
        )
        .into());
    }
    Ok(())
}

#[cfg(not(feature = "engine-mock"))]
struct EngineState {
    runtime: Mutex<SessionState>,
    input_scratch: Mutex<InferenceScratch>,
    istft_scratch: Mutex<IstftBatchWorkspace>,
    perf_enabled: bool,
}

#[cfg(feature = "engine-mock")]
type EngineState = ();

#[cfg(not(feature = "engine-mock"))]
struct SessionState {
    session: Session,
    kind: ep::EpKind,
    io_spec: EngineIoSpec,
    fallback_attempted: bool,
}

#[cfg(not(feature = "engine-mock"))]
struct DemucsRawOutput {
    num_sources: usize,
    data_time: Vec<f32>,
    data_freq: Vec<f32>,
    time_max: f32,
    freq_max: f32,
}

#[cfg(not(feature = "engine-mock"))]
#[derive(Clone, Copy)]
struct OrtThreading {
    intra_threads: usize,
    inter_threads: usize,
    parallel_execution: bool,
}

#[cfg(not(feature = "engine-mock"))]
#[derive(Clone, Copy)]
struct EngineIoSpec {
    use_positional_inputs: bool,
}

#[cfg(not(feature = "engine-mock"))]
#[derive(Default)]
struct WindowPerf {
    prep_ns: u128,
    stft_ns: u128,
    lock_wait_ns: u128,
    run_ns: u128,
    extract_ns: u128,
    decode_ns: u128,
    istft_ns: u128,
    mix_ns: u128,
    total_ns: u128,
}

#[cfg(not(feature = "engine-mock"))]
#[derive(Default)]
struct InferenceScratch {
    time_branch: Vec<f32>,
    spec_branch: Vec<f32>,
}

#[cfg(not(feature = "engine-mock"))]
impl InferenceScratch {
    fn with_demucs_capacity() -> Self {
        Self {
            time_branch: Vec::with_capacity(2 * DEMUCS_T),
            spec_branch: Vec::with_capacity(4 * DEMUCS_F * DEMUCS_FRAMES),
        }
    }

    fn fill_time_branch(&mut self, left: &[f32], right: &[f32]) {
        self.time_branch.clear();
        self.time_branch.extend_from_slice(left);
        self.time_branch.extend_from_slice(right);
    }
}

fn parse_env_usize(name: &str) -> Option<usize> {
    let raw = std::env::var(name).ok()?;
    let parsed = raw.parse::<usize>().ok()?;
    if parsed == 0 {
        None
    } else {
        Some(parsed)
    }
}

fn parse_env_bool(name: &str) -> Option<bool> {
    let raw = std::env::var(name).ok()?;
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

#[cfg(not(feature = "engine-mock"))]
fn use_positional_inputs(input_names: &[&str]) -> bool {
    matches!(input_names, ["input", "x"])
}

#[cfg(not(feature = "engine-mock"))]
fn inspect_engine_io(session: &Session) -> Result<EngineIoSpec> {
    let input_names: Vec<&str> = session.inputs().iter().map(|input| input.name()).collect();
    let output_names: Vec<&str> = session
        .outputs()
        .iter()
        .map(|output| output.name())
        .collect();

    if !output_names.contains(&"output") {
        return Err(anyhow!("Model missing output 'output' (freq domain)").into());
    }
    if !output_names.contains(&"add_67") {
        return Err(anyhow!("Model missing output 'add_67' (time domain)").into());
    }

    Ok(EngineIoSpec {
        use_positional_inputs: use_positional_inputs(&input_names),
    })
}

#[cfg(not(feature = "engine-mock"))]
fn format_ms(ns: u128) -> f64 {
    ns as f64 / 1_000_000.0
}

#[cfg(not(feature = "engine-mock"))]
fn log_window_perf(perf: &WindowPerf) {
    eprintln!(
        "⏱️  window total={:.2}ms prep={:.2}ms stft={:.2}ms lock={:.2}ms run={:.2}ms extract={:.2}ms decode={:.2}ms istft={:.2}ms mix={:.2}ms",
        format_ms(perf.total_ns),
        format_ms(perf.prep_ns),
        format_ms(perf.stft_ns),
        format_ms(perf.lock_wait_ns),
        format_ms(perf.run_ns),
        format_ms(perf.extract_ns),
        format_ms(perf.decode_ns),
        format_ms(perf.istft_ns),
        format_ms(perf.mix_ns),
    );
}

#[cfg(not(feature = "engine-mock"))]
fn ep_threading(kind: ep::EpKind, config: &EngineConfig) -> OrtThreading {
    let num_threads = config.available_threads.get();
    let intra_threads = config.intra_threads.unwrap_or(match kind {
        ep::EpKind::Cuda | ep::EpKind::CoreML | ep::EpKind::DirectML => num_threads.min(4),
        ep::EpKind::OneDNN | ep::EpKind::Cpu => num_threads,
        ep::EpKind::Xnnpack => 1,
    });
    OrtThreading {
        intra_threads,
        inter_threads: config.inter_threads,
        parallel_execution: config.parallel_execution,
    }
}

#[cfg(not(feature = "engine-mock"))]
fn commit_cpu_session(model_path: &std::path::Path, config: &EngineConfig) -> Result<Session> {
    let threading = ep_threading(ep::EpKind::Cpu, config);

    if std::env::var("DEBUG_STEMS").is_ok() {
        eprintln!(
            "ℹ️  ORT CPU threading: intra={}, inter={}, parallel={}",
            threading.intra_threads, threading.inter_threads, threading.parallel_execution
        );
    }

    Ok(SessionBuilder::new()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(threading.intra_threads)?
        .with_inter_threads(threading.inter_threads)?
        .with_parallel_execution(threading.parallel_execution)?
        .with_no_environment_execution_providers()?
        .commit_from_file(model_path)?)
}

#[cfg(not(feature = "engine-mock"))]
fn commit_ep_session(
    model_path: &std::path::Path,
    config: &EngineConfig,
    kind: ep::EpKind,
    provider: ort::execution_providers::ExecutionProviderDispatch,
) -> Result<Session> {
    let threading = ep_threading(kind, config);

    if std::env::var("DEBUG_STEMS").is_ok() {
        eprintln!(
            "ℹ️  ORT EP threading: intra={}, inter={}, parallel={}",
            threading.intra_threads, threading.inter_threads, threading.parallel_execution
        );
    }

    let mut builder = SessionBuilder::new()?
        .with_optimization_level(GraphOptimizationLevel::Level3)?
        .with_intra_threads(threading.intra_threads)?
        .with_inter_threads(threading.inter_threads)?
        .with_parallel_execution(threading.parallel_execution)?
        .with_no_environment_execution_providers()?
        // Let our selection logic handle registration errors instead of letting
        // ort silently build a CPU-only session for this candidate.
        .with_execution_providers([provider.error_on_failure()])
        .map_err(|e| anyhow!("{} registration failed: {e}", kind.label()))?;

    if matches!(kind, ep::EpKind::Xnnpack) {
        builder = builder
            .with_intra_op_spinning(false)?
            .with_inter_op_spinning(false)?;
    }

    Ok(builder.commit_from_file(model_path)?)
}

#[cfg(not(feature = "engine-mock"))]
fn run_demucs_raw_from_inputs(
    session: &mut Session,
    io_spec: &EngineIoSpec,
    t: usize,
    f_bins: usize,
    frames: usize,
    time_branch: &[f32],
    spec_branch: &[f32],
    perf_enabled: bool,
    perf: &mut WindowPerf,
) -> Result<(Value, Value)> {
    let time_value = TensorRef::from_array_view(([1usize, 2, t], time_branch))?;
    let spec_value = TensorRef::from_array_view(([1usize, 4, f_bins, frames], spec_branch))?;

    let run_start = perf_enabled.then(Instant::now);
    let mut outputs = if io_spec.use_positional_inputs {
        session.run(ort::inputs![time_value, spec_value])?
    } else {
        session.run(ort::inputs!["input" => time_value, "x" => spec_value])?
    };
    if let Some(start) = run_start {
        perf.run_ns += start.elapsed().as_nanos();
    }

    let extract_start = perf_enabled.then(Instant::now);
    let out_freq = outputs
        .remove("output")
        .ok_or_else(|| anyhow!("Model did not return 'output' (freq domain)"))?;
    let out_time = outputs
        .remove("add_67")
        .ok_or_else(|| anyhow!("Model did not return 'add_67' (time domain)"))?;
    if let Some(start) = extract_start {
        perf.extract_ns += start.elapsed().as_nanos();
    }

    Ok((out_time, out_freq))
}

#[cfg(not(feature = "engine-mock"))]
fn decode_demucs_outputs(
    out_time: Value,
    out_freq: Value,
    t: usize,
    f_bins: usize,
    frames: usize,
    perf_enabled: bool,
    perf: &mut WindowPerf,
) -> Result<DemucsRawOutput> {
    let decode_start = perf_enabled.then(Instant::now);

    let (shape_time, data_time) = out_time.try_extract_tensor::<f32>()?;
    if shape_time.len() != 4
        || shape_time[0] != 1
        || shape_time[2] != 2
        || shape_time[3] != t as i64
    {
        return Err(anyhow!(
            "Unexpected time output shape: {:?}, expected [1, sources, 2, {}]",
            shape_time,
            t
        )
        .into());
    }
    let num_sources = shape_time[1] as usize;

    let (shape_freq, data_freq) = out_freq.try_extract_tensor::<f32>()?;
    if shape_freq.len() != 5
        || shape_freq[0] != 1
        || shape_freq[1] != num_sources as i64
        || shape_freq[2] != 4
        || shape_freq[3] != f_bins as i64
        || shape_freq[4] != frames as i64
    {
        return Err(anyhow!(
            "Unexpected freq output shape: {:?}, expected [1, {}, 4, {}, {}]",
            shape_freq,
            num_sources,
            f_bins,
            frames
        )
        .into());
    }

    let time_max = data_time.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let freq_max = data_freq.iter().map(|x| x.abs()).fold(0.0f32, f32::max);

    let raw = DemucsRawOutput {
        num_sources,
        data_time: data_time.to_vec(),
        data_freq: data_freq.to_vec(),
        time_max,
        freq_max,
    };

    if let Some(start) = decode_start {
        perf.decode_ns += start.elapsed().as_nanos();
    }

    Ok(raw)
}

#[cfg(not(feature = "engine-mock"))]
fn prepare_demucs_inputs(
    left: &[f32],
    right: &[f32],
    scratch: &mut InferenceScratch,
    perf_enabled: bool,
    perf: &mut WindowPerf,
) -> Result<(usize, usize, usize)> {
    if left.len() != right.len() {
        return Err(anyhow!("L/R length mismatch").into());
    }
    let t = left.len();
    if t != DEMUCS_T {
        return Err(anyhow!("Bad window length {} (expected {})", t, DEMUCS_T).into());
    }

    let prep_start = perf_enabled.then(Instant::now);
    scratch.fill_time_branch(left, right);

    let stft_start = perf_enabled.then(Instant::now);
    let (f_bins, frames) = stft_cac_stereo_centered_into(
        left,
        right,
        DEMUCS_NFFT,
        DEMUCS_HOP,
        &mut scratch.spec_branch,
    );
    if let Some(start) = stft_start {
        perf.stft_ns += start.elapsed().as_nanos();
    }
    if f_bins != DEMUCS_F || frames != DEMUCS_FRAMES {
        return Err(anyhow!(
            "Spec dims mismatch: got F={},Frames={}, expected F={},Frames={}",
            f_bins,
            frames,
            DEMUCS_F,
            DEMUCS_FRAMES
        )
        .into());
    }

    if let Some(start) = prep_start {
        perf.prep_ns += start.elapsed().as_nanos();
    }

    Ok((t, f_bins, frames))
}

#[cfg(not(feature = "engine-mock"))]
fn run_demucs_raw_with_session(
    session: &mut Session,
    io_spec: &EngineIoSpec,
    scratch: &mut InferenceScratch,
    left: &[f32],
    right: &[f32],
    perf_enabled: bool,
    perf: &mut WindowPerf,
) -> Result<DemucsRawOutput> {
    let (t, f_bins, frames) = prepare_demucs_inputs(left, right, scratch, perf_enabled, perf)?;
    let (out_time, out_freq) = run_demucs_raw_from_inputs(
        session,
        io_spec,
        t,
        f_bins,
        frames,
        &scratch.time_branch,
        &scratch.spec_branch,
        perf_enabled,
        perf,
    )?;
    decode_demucs_outputs(out_time, out_freq, t, f_bins, frames, perf_enabled, perf)
}

#[cfg(not(feature = "engine-mock"))]
pub fn preload(h: &ModelHandle) -> Result<()> {
    preload_in(&ENGINE, EngineIdentity::from_handle(h)?, build_engine)
}

#[cfg(not(feature = "engine-mock"))]
fn build_engine(identity: &EngineIdentity) -> Result<EngineState> {
    ORT_INIT.get_or_try_init::<_, StemError>(|| {
        let _ = ort::init().commit();
        Ok(())
    })?;

    let config = &identity.config;
    ep_cache::maybe_reset_from_env()?;
    let selected = ep::create_best_session(
        &identity.model_path,
        config.available_threads.get(),
        &config.providers,
        |kind| ep::try_build_execution_provider(kind, &config.providers, config.xnnpack_threads()),
        |path, _| commit_cpu_session(path, config),
        |path, _, kind, provider| commit_ep_session(path, config, kind, provider),
        probe_session_health,
    )?;

    let io_spec = inspect_engine_io(&selected.session)?;

    if std::env::var("DEBUG_STEMS").is_ok() {
        eprintln!(
            "ℹ️  Engine input binding: {}",
            if io_spec.use_positional_inputs {
                "positional"
            } else {
                "named"
            }
        );
    }

    Ok(EngineState {
        runtime: Mutex::new(SessionState {
            session: selected.session,
            kind: selected.kind,
            io_spec,
            fallback_attempted: false,
        }),
        input_scratch: Mutex::new(InferenceScratch::with_demucs_capacity()),
        istft_scratch: Mutex::new(IstftBatchWorkspace::default()),
        perf_enabled: std::env::var("STEMMER_PERF").is_ok(),
    })
}

pub fn manifest() -> &'static ModelManifest {
    &ENGINE
        .get()
        .expect("engine::preload() must be called once before using the engine")
        .identity
        .manifest
}

#[cfg(not(feature = "engine-mock"))]
const NEAR_SILENT_ERROR_PREFIX: &str = "near-silent execution output";

#[cfg(not(feature = "engine-mock"))]
enum RuntimeFallbackDecision {
    RetryOnCpu,
    ForcedProviderError,
    PropagateOriginal,
}

#[cfg(not(feature = "engine-mock"))]
fn output_is_near_silent(time_max: f32, freq_max: f32) -> bool {
    time_max < 1e-6 && freq_max < 1e-3
}

#[cfg(not(feature = "engine-mock"))]
fn input_is_near_silent(left: &[f32], right: &[f32]) -> bool {
    let left_max = left.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let right_max = right.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    left_max.max(right_max) < 1e-4
}

#[cfg(not(feature = "engine-mock"))]
fn build_preload_probe_input() -> (Vec<f32>, Vec<f32>) {
    use std::f32::consts::TAU;

    let sample_rate = 44_100.0f32;
    let mut left = Vec::with_capacity(DEMUCS_T);
    let mut right = Vec::with_capacity(DEMUCS_T);

    for i in 0..DEMUCS_T {
        let t = i as f32 / sample_rate;
        left.push(0.22 * (TAU * 220.0 * t).sin() + 0.11 * (TAU * 660.0 * t).sin());
        right.push(0.20 * (TAU * 330.0 * t).sin() + 0.09 * (TAU * 880.0 * t).cos());
    }

    (left, right)
}

#[cfg(not(feature = "engine-mock"))]
fn preload_probe_input() -> &'static (Vec<f32>, Vec<f32>) {
    PRELOAD_PROBE_INPUT.get_or_init(build_preload_probe_input)
}

#[cfg(not(feature = "engine-mock"))]
fn ensure_output_is_not_near_silent(
    left: &[f32],
    right: &[f32],
    raw: &DemucsRawOutput,
) -> Result<()> {
    if !input_is_near_silent(left, right) && output_is_near_silent(raw.time_max, raw.freq_max) {
        return Err(anyhow!(
            "{} (time_max={:.3e}, freq_max={:.3e})",
            NEAR_SILENT_ERROR_PREFIX,
            raw.time_max,
            raw.freq_max
        )
        .into());
    }

    Ok(())
}

#[cfg(not(feature = "engine-mock"))]
fn probe_session_health(session: &mut Session) -> Result<()> {
    let (left, right) = preload_probe_input();
    let io_spec = inspect_engine_io(session)?;
    let mut scratch = InferenceScratch::with_demucs_capacity();
    let mut perf = WindowPerf::default();
    let raw = run_demucs_raw_with_session(
        session,
        &io_spec,
        &mut scratch,
        left,
        right,
        false,
        &mut perf,
    )?;
    ensure_output_is_not_near_silent(left, right, &raw)
}

#[cfg(not(feature = "engine-mock"))]
fn near_silent_error(message: &str) -> bool {
    message.contains(NEAR_SILENT_ERROR_PREFIX)
}

#[cfg(not(feature = "engine-mock"))]
fn runtime_fallback_decision(
    error_text: &str,
    forced_non_cpu_ep: bool,
    fallback_already_used: bool,
) -> RuntimeFallbackDecision {
    if !near_silent_error(error_text) {
        return RuntimeFallbackDecision::PropagateOriginal;
    }
    if forced_non_cpu_ep {
        return RuntimeFallbackDecision::ForcedProviderError;
    }
    if fallback_already_used {
        return RuntimeFallbackDecision::PropagateOriginal;
    }
    RuntimeFallbackDecision::RetryOnCpu
}

#[cfg(not(feature = "engine-mock"))]
pub fn run_window_demucs(left: &[f32], right: &[f32]) -> Result<Array3<f32>> {
    if left.len() != right.len() {
        return Err(anyhow!("L/R length mismatch").into());
    }
    if left.len() != DEMUCS_T {
        return Err(anyhow!("Bad window length {} (expected {})", left.len(), DEMUCS_T).into());
    }

    let debug_enabled = std::env::var("DEBUG_STEMS").is_ok();
    let engine = ENGINE
        .get()
        .ok_or_else(|| anyhow!("engine::preload() must be called before inference"))?;
    let mut session_provider = ep::EpKind::Cpu;

    match run_window_demucs_once(
        &engine.state,
        left,
        right,
        debug_enabled,
        &mut session_provider,
    ) {
        Ok(out) => Ok(out),
        Err(e) => {
            let error_text = e.to_string();
            let config = &engine.identity.config;
            let mut runtime = engine.state.runtime.lock().expect("session poisoned");
            // If a window from the previous session failed after another caller
            // switched to CPU, retry it on the CPU session that is already active.
            let fallback_already_used = session_provider == ep::EpKind::Cpu
                || (runtime.fallback_attempted && runtime.kind != ep::EpKind::Cpu);

            match runtime_fallback_decision(
                &error_text,
                config.providers.forces_accelerator(),
                fallback_already_used,
            ) {
                RuntimeFallbackDecision::ForcedProviderError => {
                    if debug_enabled {
                        eprintln!(
                            "⚠️  Runtime EP output was near-silent and STEMMER_EP_FORCE is set; refusing CPU fallback"
                        );
                    }
                    return Err(anyhow!(
                        "Forced execution provider produced near-silent runtime output; refusing CPU fallback"
                    )
                    .into());
                }
                RuntimeFallbackDecision::PropagateOriginal => {
                    if near_silent_error(&error_text) && debug_enabled {
                        eprintln!(
                            "⚠️  Runtime EP output remained near-silent after fallback; propagating original error"
                        );
                    }
                    return Err(e);
                }
                RuntimeFallbackDecision::RetryOnCpu => {}
            }

            if runtime.kind != ep::EpKind::Cpu {
                runtime.fallback_attempted = true;
                let failed_provider = runtime.kind;
                if let Err(cache_err) = ep_cache::mark_unhealthy(
                    failed_provider.env_name(),
                    &engine.identity.model_path,
                    &error_text,
                ) {
                    if debug_enabled {
                        eprintln!(
                            "⚠️  Failed to persist unhealthy EP cache entry: {}",
                            cache_err
                        );
                    }
                } else if debug_enabled {
                    eprintln!(
                        "ℹ️  Marked {} as unhealthy for this model (cached for 7 days)",
                        failed_provider.label()
                    );
                }
                if debug_enabled {
                    eprintln!(
                        "⚠️  Runtime EP output was near-silent; switching to CPU and retrying this chunk"
                    );
                }

                let cpu_session = commit_cpu_session(&engine.identity.model_path, config)?;
                runtime.io_spec = inspect_engine_io(&cpu_session)?;
                runtime.session = cpu_session;
                runtime.kind = ep::EpKind::Cpu;
            }
            drop(runtime);

            match run_window_demucs_once(
                &engine.state,
                left,
                right,
                debug_enabled,
                &mut session_provider,
            ) {
                Ok(out) => {
                    if debug_enabled {
                        eprintln!("✅ Runtime fallback succeeded: CPU is now active");
                    }
                    Ok(out)
                }
                Err(retry_error) => {
                    if debug_enabled {
                        eprintln!("❌ Runtime fallback to CPU failed: {}", retry_error);
                    }
                    Err(retry_error)
                }
            }
        }
    }
}

#[cfg(not(feature = "engine-mock"))]
fn run_window_demucs_once(
    engine: &EngineState,
    left: &[f32],
    right: &[f32],
    debug_enabled: bool,
    session_provider: &mut ep::EpKind,
) -> Result<Array3<f32>> {
    let perf_enabled = engine.perf_enabled;
    let total_start = perf_enabled.then(Instant::now);
    let mut perf = WindowPerf::default();

    let raw = {
        let mut scratch = engine.input_scratch.lock().expect("input scratch poisoned");
        let (t, f_bins, frames) =
            prepare_demucs_inputs(left, right, &mut scratch, perf_enabled, &mut perf)?;

        let lock_start = perf_enabled.then(Instant::now);
        let mut runtime = engine.runtime.lock().expect("session poisoned");
        if let Some(start) = lock_start {
            perf.lock_wait_ns += start.elapsed().as_nanos();
        }

        *session_provider = runtime.kind;
        let io_spec = runtime.io_spec;
        let (out_time, out_freq) = run_demucs_raw_from_inputs(
            &mut runtime.session,
            &io_spec,
            t,
            f_bins,
            frames,
            &scratch.time_branch,
            &scratch.spec_branch,
            perf_enabled,
            &mut perf,
        )?;
        drop(runtime);
        drop(scratch);

        decode_demucs_outputs(
            out_time,
            out_freq,
            t,
            f_bins,
            frames,
            perf_enabled,
            &mut perf,
        )?
    };

    let out = postprocess_demucs_output(engine, raw, left, right, debug_enabled, &mut perf)?;

    if let Some(start) = total_start {
        perf.total_ns = start.elapsed().as_nanos();
        log_window_perf(&perf);
    }

    Ok(out)
}

#[cfg(not(feature = "engine-mock"))]
fn postprocess_demucs_output(
    engine: &EngineState,
    mut raw: DemucsRawOutput,
    left: &[f32],
    right: &[f32],
    debug_enabled: bool,
    perf: &mut WindowPerf,
) -> Result<Array3<f32>> {
    let perf_enabled = engine.perf_enabled;
    let t = left.len();
    let num_sources = raw.num_sources;

    if debug_enabled {
        eprintln!(
            "Model output stats: time_max={:.6}, freq_max={:.6}",
            raw.time_max, raw.freq_max
        );
    }

    ensure_output_is_not_near_silent(left, right, &raw)?;

    let source_specs: Vec<&[f32]> = (0..num_sources)
        .map(|src| {
            let src_freq_offset = src * 4 * DEMUCS_F * DEMUCS_FRAMES;
            &raw.data_freq[src_freq_offset..src_freq_offset + 4 * DEMUCS_F * DEMUCS_FRAMES]
        })
        .collect();

    let istft_start = perf_enabled.then(Instant::now);
    {
        let mut istft_ws = engine.istft_scratch.lock().expect("iSTFT scratch poisoned");
        istft_cac_stereo_sources_add_into(
            &source_specs,
            DEMUCS_F,
            DEMUCS_FRAMES,
            DEMUCS_NFFT,
            DEMUCS_HOP,
            t,
            &mut istft_ws,
            &mut raw.data_time,
        );
    }
    if let Some(start) = istft_start {
        perf.istft_ns += start.elapsed().as_nanos();
    }

    if debug_enabled {
        for src_idx in 0..num_sources {
            let src_time_offset = src_idx * 2 * t;
            let left_mix = &raw.data_time[src_time_offset..src_time_offset + t];
            let right_mix = &raw.data_time[src_time_offset + t..src_time_offset + 2 * t];
            let left_max = left_mix.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let right_max = right_mix.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            eprintln!(
                "Combined output [source {}]: left_max={:.6}, right_max={:.6}",
                src_idx, left_max, right_max
            );
        }
    }

    let mix_start = perf_enabled.then(Instant::now);

    if let Some(start) = mix_start {
        perf.mix_ns += start.elapsed().as_nanos();
    }

    Ok(ndarray::Array3::from_shape_vec(
        (num_sources, 2, t),
        raw.data_time,
    )?)
}

#[cfg(test)]
mod preload_tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        Barrier,
    };

    fn identity() -> EngineIdentity {
        EngineIdentity::from_handle(&ModelHandle {
            local_path: PathBuf::from("test-model.onnx"),
            manifest: serde_json::from_str(
                r#"{"name":"test","sample_rate":44100,"window":343980,"hop":171990}"#,
            )
            .unwrap(),
        })
        .unwrap()
    }

    #[test]
    fn matching_concurrent_preloads_build_only_once() {
        let slot = OnceCell::new();
        let start = Barrier::new(4);
        let builds = AtomicUsize::new(0);
        let requested = identity();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    start.wait();
                    preload_in(&slot, requested.clone(), |_| {
                        builds.fetch_add(1, Ordering::Relaxed);
                        Ok(())
                    })
                    .unwrap();
                });
            }
        });
        assert_eq!(builds.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn failed_preload_can_retry_and_warm_preload_preserves_active_state() {
        let slot = OnceCell::new();
        let requested = identity();
        assert!(preload_in(&slot, requested.clone(), |_| Err(anyhow!("failed").into())).is_err());
        assert!(slot.get().is_none());

        preload_in(&slot, requested.clone(), |_| Ok(Mutex::new("accelerator"))).unwrap();
        *slot.get().unwrap().state.lock().unwrap() = "cpu fallback";
        preload_in(&slot, requested.clone(), |_| panic!("must not rebuild")).unwrap();
        assert_eq!(*slot.get().unwrap().state.lock().unwrap(), "cpu fallback");

        let mut changed = requested;
        changed.config.parallel_execution = !changed.config.parallel_execution;
        assert!(preload_in(&slot, changed, |_| panic!("must not rebuild")).is_err());
        assert_eq!(*slot.get().unwrap().state.lock().unwrap(), "cpu fallback");
    }
}

#[cfg(not(feature = "engine-mock"))]
#[cfg(test)]
mod runtime_policy_tests {
    use super::*;

    // These tests bypass the engine's serialized preload and create short-lived
    // ORT environments. Keep setup and teardown from racing each other.
    static REGISTRATION_TEST_LOCK: Mutex<()> = Mutex::new(());

    fn select_with_registration_failures(
        forced: Option<&str>,
        attempts: &mut Vec<ep::EpKind>,
    ) -> Result<ep::EpKind> {
        let _guard = REGISTRATION_TEST_LOCK.lock().unwrap();
        let attempts = std::cell::RefCell::new(attempts);
        // ONNX IR 8 / opset 13: one float[1] Identity from x to y. A valid CPU
        // model is essential: swallowing the EP error used to load it successfully.
        let model = b"\x08\x08:>\x0a\x10\x0a\x01x\x12\x01y\x22\x08Identity\
            \x12\x08identityZ\x0f\x0a\x01x\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01\
            b\x0f\x0a\x01y\x12\x0a\x0a\x08\x08\x01\x12\x04\x0a\x02\x08\x01B\x02\x10\x0d";
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("identity.onnx");
        std::fs::write(&path, model).unwrap();
        let config = EngineConfig {
            providers: ep::ProviderOptions::for_registration_test(forced),
            available_threads: NonZeroUsize::MIN,
            intra_threads: None,
            inter_threads: 1,
            parallel_execution: false,
        };
        ep::create_best_session(
            &path,
            1,
            &config.providers,
            |_| {
                // This crate does not enable ort's TensorRT feature. Its dispatch
                // returns a registration error without needing accelerator hardware.
                Ok(ort::execution_providers::TensorRT::default().build())
            },
            |path, _| {
                assert!(forced.is_none(), "forced failure must not try CPU");
                attempts.borrow_mut().push(ep::EpKind::Cpu);
                commit_cpu_session(path, &config)
            },
            |path, _, kind, provider| {
                attempts.borrow_mut().push(kind);
                commit_ep_session(path, &config, kind, provider)
            },
            |_| panic!("failed registrations must not reach the probe"),
        )
        // Drop the selected session before releasing the test lock.
        .map(|selected| selected.kind)
    }

    #[test]
    fn forced_provider_registration_failure_is_returned() {
        let mut attempts = Vec::new();
        let Err(err) = select_with_registration_failures(Some("cuda"), &mut attempts) else {
            panic!("forced registration failure was accepted");
        };
        let message = err.to_string();
        assert!(message.contains("forced execution provider 'cuda'"));
        assert!(message.contains("registration failed"), "{message}");
        assert_eq!(attempts, [ep::EpKind::Cuda]);
    }

    #[test]
    fn auto_registration_failures_try_remaining_candidates_and_then_cpu() {
        let mut attempts = Vec::new();
        let kind = select_with_registration_failures(None, &mut attempts).unwrap();
        assert_eq!(kind, ep::EpKind::Cpu);
        assert_eq!(
            attempts,
            [
                ep::EpKind::Cuda,
                ep::EpKind::OneDNN,
                ep::EpKind::Xnnpack,
                ep::EpKind::Cpu
            ]
        );
    }

    #[test]
    fn fallback_retries_on_cpu_when_near_silent_and_not_forced() {
        let decision = runtime_fallback_decision(
            "near-silent execution output (time_max=0, freq_max=0)",
            false,
            false,
        );
        assert!(matches!(decision, RuntimeFallbackDecision::RetryOnCpu));
    }

    #[test]
    fn fallback_refuses_when_forced_provider() {
        let decision = runtime_fallback_decision(
            "near-silent execution output (time_max=0, freq_max=0)",
            true,
            false,
        );
        assert!(matches!(
            decision,
            RuntimeFallbackDecision::ForcedProviderError
        ));
    }

    #[test]
    fn fallback_does_not_retry_twice() {
        let decision = runtime_fallback_decision(
            "near-silent execution output (time_max=0, freq_max=0)",
            false,
            true,
        );
        assert!(matches!(
            decision,
            RuntimeFallbackDecision::PropagateOriginal
        ));
    }

    #[test]
    fn fallback_ignores_non_silent_errors() {
        let decision = runtime_fallback_decision("Model missing input 'x'", false, false);
        assert!(matches!(
            decision,
            RuntimeFallbackDecision::PropagateOriginal
        ));
    }

    #[test]
    fn near_silent_threshold_checks() {
        assert!(output_is_near_silent(1e-7, 1e-4));
        assert!(!output_is_near_silent(1e-4, 1e-4));
        assert!(!output_is_near_silent(1e-7, 1e-2));
    }

    #[test]
    fn input_silence_threshold_checks() {
        let quiet = vec![0.0f32; 16];
        let loud = vec![5e-4f32; 16];
        assert!(input_is_near_silent(&quiet, &quiet));
        assert!(!input_is_near_silent(&loud, &quiet));
    }

    #[test]
    fn preload_probe_input_is_loud_enough_for_health_checks() {
        let (left, right) = build_preload_probe_input();
        assert_eq!(left.len(), DEMUCS_T);
        assert_eq!(right.len(), DEMUCS_T);
        assert!(!input_is_near_silent(&left, &right));
    }

    #[test]
    fn positional_binding_detection_requires_expected_input_order() {
        assert!(use_positional_inputs(&["input", "x"]));
        assert!(!use_positional_inputs(&["x", "input"]));
        assert!(!use_positional_inputs(&["input"]));
    }
}

#[cfg(feature = "engine-mock")]
mod _engine_mock {
    use super::*;

    pub fn preload(h: &ModelHandle) -> Result<()> {
        preload_in(&ENGINE, EngineIdentity::from_handle(h)?, |_| Ok(()))
    }

    pub fn run_window_demucs(left: &[f32], right: &[f32]) -> Result<Array3<f32>> {
        let t = left.len().min(right.len());
        let sources = 4usize;
        let mut out = vec![0.0f32; sources * 2 * t];
        for s in 0..sources {
            for i in 0..t {
                // “identity” stems: copy input
                out[s * 2 * t + i] = left[i]; // L
                out[s * 2 * t + t + i] = right[i]; // R
            }
        }
        Ok(ndarray::Array3::from_shape_vec((sources, 2, t), out)?)
    }
}

#[cfg(feature = "engine-mock")]
pub use _engine_mock::{preload, run_window_demucs};
