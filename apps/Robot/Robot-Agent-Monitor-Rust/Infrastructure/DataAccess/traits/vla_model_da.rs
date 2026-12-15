use anyhow::Result;
use robot_db_objects::vla_model::VlaModel;

pub trait VlaModelDATrait: Send + Sync {
    /// Creates the `vla_models` table when the database predates it.
    fn ensure_schema(&self) -> Result<bool>;
    fn list(&self) -> Result<Vec<VlaModel>>;
    fn get(&self, id: i64) -> Result<Option<VlaModel>>;
    fn find(&self, profile_id: &str, version: &str) -> Result<Option<VlaModel>>;
    fn insert(&self, model: &VlaModel) -> Result<i64>;
    /// Writes display name, notes and enabled flag. Returns the number of rows changed.
    fn update(&self, model: &VlaModel) -> Result<usize>;
    fn delete(&self, id: i64) -> Result<usize>;
}
