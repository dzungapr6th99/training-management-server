//! Files of installed VLA bundles: `{root}/{id}/{version}/manifest.json` plus the
//! files listed in the manifest. Uploads are written to `{root}/.upload-*` first and
//! moved into place with one rename after validation, so a half-written bundle is
//! never visible to the runtime.
use crate::model_manifest::{file_name, name};
use anyhow::{Context, Result, ensure};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

const STAGING_PREFIX: &str = ".upload-";
static STAGING_COUNTER: AtomicU64 = AtomicU64::new(0);

pub struct ModelStorage(pub PathBuf);

impl ModelStorage {
    pub fn root(&self) -> &Path {
        &self.0
    }

    pub fn bundle_dir(&self, id: &str, version: &str) -> Result<PathBuf> {
        ensure!(name(id) && name(version), "Invalid model id or version");
        Ok(self.0.join(id).join(version))
    }

    /// Creates an empty private directory for one upload.
    pub fn create_staging(&self) -> Result<PathBuf> {
        fs::create_dir_all(&self.0)
            .with_context(|| format!("Cannot create models directory {}", self.0.display()))?;
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|elapsed| elapsed.as_nanos())
            .unwrap_or_default();
        let count = STAGING_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = self.0.join(format!(
            "{STAGING_PREFIX}{}-{nanos:x}-{count}",
            std::process::id()
        ));
        fs::create_dir(&path)?;
        Ok(path)
    }

    /// Path for an uploaded file inside a staging directory created by this storage.
    pub fn staged_file(&self, staging: &Path, file: &str) -> Result<PathBuf> {
        ensure!(file_name(file), "Invalid bundle file name {file:?}");
        ensure!(self.is_staging(staging), "Not an upload directory");
        Ok(staging.join(file))
    }

    /// Moves a validated staging directory to `{id}/{version}`. Fails if it exists.
    pub fn install(&self, staging: &Path, id: &str, version: &str) -> Result<PathBuf> {
        ensure!(self.is_staging(staging), "Not an upload directory");
        let dest = self.bundle_dir(id, version)?;
        ensure!(
            fs::symlink_metadata(&dest).is_err(),
            "Version {id}/{version} already exists on disk"
        );
        fs::create_dir_all(dest.parent().context("Missing model directory")?)?;
        fs::rename(staging, &dest)?;
        Ok(dest)
    }

    /// Deletes `{id}/{version}` and the id directory when it becomes empty.
    pub fn remove(&self, id: &str, version: &str) -> Result<bool> {
        let dir = self.bundle_dir(id, version)?;
        let existed = match fs::symlink_metadata(&dir) {
            Ok(meta) if meta.is_dir() => {
                fs::remove_dir_all(&dir)?;
                true
            }
            Ok(_) => {
                fs::remove_file(&dir)?;
                true
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(error.into()),
        };
        if let Some(parent) = dir.parent() {
            // Only succeeds when no other version is left.
            let _ = fs::remove_dir(parent);
        }
        Ok(existed)
    }

    pub fn discard(&self, staging: &Path) -> bool {
        self.is_staging(staging) && fs::remove_dir_all(staging).is_ok()
    }

    /// Removes uploads left behind by a crash or a dropped connection.
    pub fn clean_staging(&self) -> usize {
        let Ok(entries) = fs::read_dir(&self.0) else {
            return 0;
        };
        entries
            .filter_map(Result::ok)
            .filter(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with(STAGING_PREFIX)
            })
            .filter(|entry| fs::remove_dir_all(entry.path()).is_ok())
            .count()
    }

    /// Lists `(id, version, dir)` for every directory that holds a manifest.
    pub fn scan(&self) -> Vec<(String, String, PathBuf)> {
        let mut found = Vec::new();
        let Ok(ids) = fs::read_dir(&self.0) else {
            return found;
        };
        for id in ids.filter_map(Result::ok) {
            let id_name = id.file_name().to_string_lossy().into_owned();
            if !name(&id_name) || !id.file_type().is_ok_and(|kind| kind.is_dir()) {
                continue;
            }
            let Ok(versions) = fs::read_dir(id.path()) else {
                continue;
            };
            for version in versions.filter_map(Result::ok) {
                let version_name = version.file_name().to_string_lossy().into_owned();
                if name(&version_name)
                    && version.file_type().is_ok_and(|kind| kind.is_dir())
                    && version.path().join("manifest.json").is_file()
                {
                    found.push((id_name.clone(), version_name, version.path()));
                }
            }
        }
        found.sort();
        found
    }

    /// Total size of the regular files directly inside `dir`.
    pub fn size(dir: &Path) -> u64 {
        fs::read_dir(dir)
            .map(|entries| {
                entries
                    .filter_map(Result::ok)
                    .filter_map(|entry| entry.metadata().ok())
                    .filter(|meta| meta.is_file())
                    .map(|meta| meta.len())
                    .sum()
            })
            .unwrap_or_default()
    }

    fn is_staging(&self, path: &Path) -> bool {
        path.parent() == Some(self.0.as_path())
            && path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().starts_with(STAGING_PREFIX))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(label: &str) -> PathBuf {
        let root = std::env::temp_dir().join(format!(
            "model-storage-{label}-{}-{}",
            std::process::id(),
            STAGING_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&root);
        root
    }

    #[test]
    fn stages_installs_scans_and_removes() {
        let storage = ModelStorage(temp_root("lifecycle"));
        let staging = storage.create_staging().unwrap();
        let manifest = storage.staged_file(&staging, "manifest.json").unwrap();
        fs::write(manifest, "{}").unwrap();
        assert!(storage.staged_file(&staging, "../escape").is_err());
        assert!(storage.staged_file(&staging, ".hidden").is_err());
        assert!(storage.staged_file(&storage.0, "manifest.json").is_err());

        let dir = storage.install(&staging, "arm", "v1").unwrap();
        assert!(dir.join("manifest.json").is_file());
        assert_eq!(storage.scan().len(), 1);
        assert_eq!(ModelStorage::size(&dir), 2);

        let again = storage.create_staging().unwrap();
        assert!(storage.install(&again, "arm", "v1").is_err());
        assert!(storage.bundle_dir("arm", "../v1").is_err());
        assert_eq!(storage.clean_staging(), 1);

        assert!(storage.remove("arm", "v1").unwrap());
        assert!(!storage.remove("arm", "v1").unwrap());
        assert!(storage.scan().is_empty());
        assert!(!storage.0.join("arm").exists());
        let _ = fs::remove_dir_all(&storage.0);
    }
}
