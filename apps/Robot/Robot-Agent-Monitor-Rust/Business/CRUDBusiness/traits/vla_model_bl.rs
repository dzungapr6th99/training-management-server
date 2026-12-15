use anyhow::Result;
use robot_db_objects::vla_model::{VlaModel, VlaModelPatch};
use std::path::{Path, PathBuf};

/// Installed VLA bundles: files on disk, rows in `vla_models`, sessions in the engine.
/// Methods may hash or move large files; call them from a blocking thread.
pub trait VlaModelBLTrait: Send + Sync {
    /// Reconciles the database with the models directory and loads enabled bundles.
    /// Returns the number of bundles that started loading.
    fn sync(&self) -> Result<usize>;
    fn list(&self) -> Result<Vec<VlaModel>>;
    fn get(&self, id: i64) -> Result<VlaModel>;
    /// Creates a private directory for the files of one upload.
    fn begin_upload(&self) -> Result<PathBuf>;
    /// Validated destination of one uploaded file inside `staging`.
    fn upload_path(&self, staging: &Path, file: &str) -> Result<PathBuf>;
    /// Validates the uploaded bundle, moves it into place and records it.
    fn install(&self, staging: &Path, patch: VlaModelPatch) -> Result<VlaModel>;
    fn discard(&self, staging: &Path) -> bool;
    fn update(&self, id: i64, patch: VlaModelPatch) -> Result<VlaModel>;
    fn delete(&self, id: i64) -> Result<bool>;
}
