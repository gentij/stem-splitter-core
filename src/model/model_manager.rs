use crate::{
    error::{Result, StemError},
    io::{
        crypto::verify_sha256,
        net::{download_to_writer, http_client},
        paths::models_cache_dir,
    },
    model::registry::resolve_manifest_url,
    types::{ModelManifest, ResolvedArtifact},
};

use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

pub struct ModelHandle {
    pub manifest: ModelManifest,
    pub local_path: PathBuf,
}

/// Use a verified local model if available, downloading it on a cache miss.
pub fn ensure_model(model_name: &str, manifest_url_override: Option<&str>) -> Result<ModelHandle> {
    resolve_model(model_name, manifest_url_override, false, |_| Ok(()))
}

/// Fetch the latest manifest and cache its verified model. A failed refresh leaves
/// any previously cached model available. This does not switch an engine already
/// loaded in the current process.
pub fn refresh_model(model_name: &str, manifest_url_override: Option<&str>) -> Result<ModelHandle> {
    refresh_model_with(model_name, manifest_url_override, |_| Ok(()))
}

pub(crate) fn refresh_model_with(
    model_name: &str,
    manifest_url_override: Option<&str>,
    validate: impl FnOnce(&ModelHandle) -> Result<()>,
) -> Result<ModelHandle> {
    resolve_model(model_name, manifest_url_override, true, |handle| {
        crate::core::splitter::validate_manifest(&handle.manifest)?;
        validate(handle)
    })
}

fn resolve_model(
    model_name: &str,
    manifest_url_override: Option<&str>,
    refresh: bool,
    validate: impl FnOnce(&ModelHandle) -> Result<()>,
) -> Result<ModelHandle> {
    let manifest_url = match manifest_url_override {
        Some(url) => url.to_owned(),
        None => resolve_manifest_url(model_name)?,
    };
    let cache_dir = models_cache_dir()?;
    let source_key = hex::encode(Sha256::digest(manifest_url.as_bytes()));
    let manifest_path = cache_dir.join(format!("manifest-{source_key}.json"));

    if !refresh {
        if let Some(handle) = read_cached_model(&cache_dir, &manifest_path) {
            return Ok(handle);
        }
    }

    fs::create_dir_all(&cache_dir)?;
    // Keep this file in place: all writers must lock the same file, even after a
    // process exits. Cache hits do not need the lock or write access.
    let lock = fs::OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(false)
        .open(cache_dir.join(format!("manifest-{source_key}.lock")))?;
    lock.lock()?;
    if !refresh {
        if let Some(handle) = read_cached_model(&cache_dir, &manifest_path) {
            return Ok(handle);
        }
    }

    let client = http_client();
    let manifest: ModelManifest = client
        .get(&manifest_url)
        .send()?
        .error_for_status()?
        .json()?;

    let artifact = validated_artifact(&manifest)?;
    let local_path = if let Some(path) = find_verified_artifact(&cache_dir, &manifest, &artifact) {
        path
    } else {
        let local_path = artifact_path(&cache_dir, &artifact);
        let mut tmp = NamedTempFile::new_in(&cache_dir)?;
        download_to_writer(&client, &artifact.url, tmp.as_file_mut())?;
        if !verify_sha256(tmp.path(), &artifact.sha256)? {
            return Err(StemError::Checksum {
                path: local_path.display().to_string(),
            });
        }
        let size = tmp.as_file().metadata()?.len();
        if artifact.size_bytes > 0 && size != artifact.size_bytes {
            eprintln!(
                "⚠️  Warning: size mismatch for {}, expected {} bytes, got {} bytes",
                local_path.display(),
                artifact.size_bytes,
                size
            );
        }
        tmp.as_file().sync_all()?;
        tmp.persist(&local_path).map_err(|err| err.error)?;
        local_path
    };

    let handle = ModelHandle {
        manifest,
        local_path,
    };
    validate(&handle)?;

    // Commit the manifest last so it never points at an unverified download.
    let mut tmp = NamedTempFile::new_in(&cache_dir)?;
    serde_json::to_writer(tmp.as_file_mut(), &handle.manifest)?;
    tmp.as_file().sync_all()?;
    tmp.persist(&manifest_path).map_err(|err| err.error)?;

    Ok(handle)
}

fn read_cached_model(cache_dir: &Path, manifest_path: &Path) -> Option<ModelHandle> {
    let manifest = serde_json::from_slice(&fs::read(manifest_path).ok()?).ok()?;
    let artifact = validated_artifact(&manifest).ok()?;
    let local_path = find_verified_artifact(cache_dir, &manifest, &artifact)?;
    Some(ModelHandle {
        manifest,
        local_path,
    })
}

fn validated_artifact(manifest: &ModelManifest) -> Result<ResolvedArtifact> {
    let artifact = manifest
        .resolve_primary_artifact()
        .map_err(StemError::Manifest)?;
    if artifact.sha256.len() != 64 || !artifact.sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(StemError::Manifest("Invalid artifact SHA-256".into()));
    }
    Ok(artifact)
}

fn artifact_path(cache_dir: &Path, artifact: &ResolvedArtifact) -> PathBuf {
    let digest = artifact.sha256.to_ascii_lowercase();
    let extension = safe_extension(&artifact.file).unwrap_or("onnx");
    cache_dir.join(format!("artifact-{digest}.{extension}"))
}

fn safe_extension(file: &str) -> Option<&str> {
    let extension = file.rsplit('.').next()?;
    (!extension.is_empty()
        && extension.len() <= 16
        && extension.bytes().all(|b| b.is_ascii_alphanumeric()))
    .then_some(extension)
}

fn find_verified_artifact(
    cache_dir: &Path,
    manifest: &ModelManifest,
    artifact: &ResolvedArtifact,
) -> Option<PathBuf> {
    let path = artifact_path(cache_dir, artifact);
    if matches!(verify_sha256(&path, &artifact.sha256), Ok(true)) {
        return Some(path);
    }

    // Older versions cached only the artifact. Reuse it after fetching its manifest once.
    if !manifest
        .name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    {
        return None;
    }
    let extension = safe_extension(&artifact.file)?;
    let legacy = cache_dir.join(format!(
        "{}-{}.{extension}",
        manifest.name,
        &artifact.sha256[..8]
    ));
    matches!(verify_sha256(&legacy, &artifact.sha256), Ok(true)).then_some(legacy)
}
