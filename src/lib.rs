mod error;
mod types;

pub mod core {
    pub mod audio;
    pub mod dsp;
    pub mod engine;
    pub(crate) mod ep;
    pub mod splitter;
}

pub mod model {
    pub mod model_manager;
    pub mod registry;
}

pub mod io {
    pub mod crypto;
    pub(crate) mod ep_cache;
    pub mod net;
    pub mod paths;
    pub mod progress;
}

// Public API
pub use crate::core::splitter::{extract_file, split_file, split_file_range};
pub use crate::io::progress::{
    set_download_progress_callback, set_split_progress_callback, SplitProgress,
};
pub use crate::model::model_manager::{ensure_model, refresh_model, ModelHandle};
pub use crate::types::{AudioData, ModelManifest, SplitOptions, SplitResult, Stem, StemExport};

pub fn prepare_model(model_name: &str, manifest_url_override: Option<&str>) -> error::Result<()> {
    let handle = ensure_model(model_name, manifest_url_override)?;
    crate::core::engine::preload(&handle)?;
    Ok(())
}

/// Refresh and preload a model in a fresh process, saving the new manifest
/// only if preload succeeds. This does not switch an already-loaded engine.
pub fn refresh_and_prepare_model(
    model_name: &str,
    manifest_url_override: Option<&str>,
) -> error::Result<()> {
    model::model_manager::refresh_model_with(
        model_name,
        manifest_url_override,
        core::engine::preload,
    )?;
    Ok(())
}
