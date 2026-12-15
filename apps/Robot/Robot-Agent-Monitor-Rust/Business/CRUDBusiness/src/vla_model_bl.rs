use crate::traits::{VlaBLTrait, VlaModelBLTrait};
use anyhow::Result;
use robot_common_lib::{
    model_manifest::read_manifest,
    model_storage::ModelStorage,
    operation_log,
    vla::{VlaModelError, VlaModelState, profile_key},
};
use robot_data_access::traits::VlaModelDATrait;
use robot_db_objects::vla_model::{VlaModel, VlaModelPatch};
use robot_inference::traits::PolicyEngineTrait;
use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

const MAX_NAME_CHARS: usize = 128;
const MAX_NOTES_CHARS: usize = 2000;

pub struct VlaModelBL<D, C, V> {
    data_access: Arc<D>,
    engine: Arc<C>,
    vla: Arc<V>,
    storage: ModelStorage,
    robot_id: String,
    /// Serializes install, update, delete and sync.
    lock: Mutex<()>,
    /// Bundles that could not be registered with the engine, by profile key.
    load_errors: Mutex<HashMap<String, String>>,
}

impl<D: VlaModelDATrait, C: PolicyEngineTrait, V: VlaBLTrait> VlaModelBL<D, C, V> {
    pub fn new(
        data_access: Arc<D>,
        engine: Arc<C>,
        vla: Arc<V>,
        storage: ModelStorage,
        robot_id: String,
    ) -> Self {
        Self {
            data_access,
            engine,
            vla,
            storage,
            robot_id,
            lock: Mutex::new(()),
            load_errors: Mutex::default(),
        }
    }

    fn errors(&self) -> std::sync::MutexGuard<'_, HashMap<String, String>> {
        self.load_errors.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn dir(&self, model: &VlaModel) -> Option<PathBuf> {
        self.storage
            .bundle_dir(&model.profile_id, &model.version)
            .ok()
            .filter(|dir| dir.join("manifest.json").is_file())
    }

    fn view(&self, mut model: VlaModel) -> VlaModel {
        model.key = profile_key(&model.profile_id, &model.version);
        let dir = self.dir(&model);
        model.training_steps = dir
            .as_ref()
            .and_then(|dir| read_manifest(&dir.join("manifest.json")).ok())
            .and_then(|manifest| manifest.training_steps);
        let state = if dir.is_none() {
            VlaModelState::Missing
        } else if let Some(message) = self.errors().get(&model.key) {
            VlaModelState::Failed(message.clone())
        } else if !model.is_enabled {
            VlaModelState::Disabled
        } else {
            self.engine
                .state(&model.key)
                .unwrap_or(VlaModelState::Disabled)
        };
        model.status = state.status().into();
        model.error = state.error();
        model
    }

    /// Registers the bundle with the engine; a failure is kept for `view`.
    fn load(&self, model: &VlaModel) -> Result<bool, String> {
        let key = profile_key(&model.profile_id, &model.version);
        let result = match self.dir(model) {
            None => Err("Bundle files are missing on disk".to_owned()),
            Some(dir) => self
                .engine
                .load(&dir)
                .map(|_| true)
                .map_err(|error| format!("{error:#}")),
        };
        match &result {
            Ok(_) => self.errors().remove(&key),
            Err(message) => self.errors().insert(key, message.clone()),
        };
        result
    }

    fn unload(&self, model: &VlaModel) -> Result<bool> {
        let key = profile_key(&model.profile_id, &model.version);
        anyhow::ensure!(
            self.vla.running_profile().as_deref() != Some(key.as_str()),
            VlaModelError::InUse
        );
        self.errors().remove(&key);
        Ok(self.engine.unload(&key))
    }

    fn found(&self, id: i64) -> Result<VlaModel> {
        Ok(self.data_access.get(id)?.ok_or(VlaModelError::NotFound)?)
    }
}

/// `None` keeps the value, an empty string clears it.
fn text(
    value: Option<String>,
    current: Option<String>,
    max: usize,
    field: &str,
) -> Result<Option<String>> {
    match value.map(|value| value.trim().to_owned()) {
        None => Ok(current),
        Some(value) if value.is_empty() => Ok(None),
        Some(value) if value.chars().count() > max => {
            Err(VlaModelError::Invalid(format!("{field} is longer than {max} characters")).into())
        }
        Some(value) => Ok(Some(value)),
    }
}

impl<D: VlaModelDATrait, C: PolicyEngineTrait, V: VlaBLTrait> VlaModelBLTrait
    for VlaModelBL<D, C, V>
{
    fn sync(&self) -> Result<usize> {
        robot_common_lib::logged_result!("sync_vla_models", {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.data_access.ensure_schema()?;
            let cleaned = self.storage.clean_staging();
            if cleaned > 0 {
                operation_log::info(
                    module_path!(),
                    format_args!("Removed {cleaned} unfinished model uploads"),
                );
            }
            let rows = self.data_access.list()?;
            // New bundles found on disk, newest version per id first enabled, matching
            // the behaviour before the database existed.
            let mut found: BTreeMap<String, Vec<(String, PathBuf)>> = BTreeMap::new();
            for (id, version, dir) in self.storage.scan() {
                if !rows
                    .iter()
                    .any(|row| row.profile_id == id && row.version == version)
                {
                    found.entry(id).or_default().push((version, dir));
                }
            }
            for (id, mut versions) in found {
                versions.sort();
                let id_enabled = rows
                    .iter()
                    .any(|row| row.profile_id == id && row.is_enabled);
                let newest = versions.last().map(|(version, _)| version.clone());
                for (version, dir) in versions {
                    let inspected = self.engine.inspect(&dir);
                    let mut model = VlaModel {
                        profile_id: id.clone(),
                        version: version.clone(),
                        family: "unknown".into(),
                        robot_id: "unknown".into(),
                        size_bytes: i64::try_from(ModelStorage::size(&dir)).unwrap_or(i64::MAX),
                        source: "disk".into(),
                        ..Default::default()
                    };
                    match &inspected {
                        Ok((profile, _)) => {
                            model.family = profile.model.clone();
                            model.robot_id = self.robot_id.clone();
                            model.is_enabled = !id_enabled && newest.as_ref() == Some(&version);
                        }
                        Err(error) => {
                            operation_log::error(
                                module_path!(),
                                format_args!("Bundle {id}/{version} is not usable: {error:#}"),
                            );
                        }
                    }
                    self.data_access.insert(&model)?;
                    if let Err(error) = inspected {
                        self.errors()
                            .insert(profile_key(&id, &version), format!("{error:#}"));
                    }
                }
            }
            let mut loading = 0;
            for model in self.data_access.list()? {
                if model.is_enabled && self.load(&model).is_ok() {
                    loading += 1;
                }
            }
            Ok(loading)
        })
    }

    fn list(&self) -> Result<Vec<VlaModel>> {
        Ok(self
            .data_access
            .list()?
            .into_iter()
            .map(|model| self.view(model))
            .collect())
    }

    fn get(&self, id: i64) -> Result<VlaModel> {
        self.found(id).map(|model| self.view(model))
    }

    fn begin_upload(&self) -> Result<PathBuf> {
        robot_common_lib::logged_result!("begin_vla_model_upload", {
            self.storage.create_staging()
        })
    }

    fn upload_path(&self, staging: &Path, file: &str) -> Result<PathBuf> {
        self.storage
            .staged_file(staging, file)
            .map_err(|error| VlaModelError::Invalid(error.to_string()).into())
    }

    fn install(&self, staging: &Path, patch: VlaModelPatch) -> Result<VlaModel> {
        robot_common_lib::logged_result!("install_vla_model", {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let display_name = text(patch.display_name, None, MAX_NAME_CHARS, "Display name")?;
            let notes = text(patch.notes, None, MAX_NOTES_CHARS, "Notes")?;
            let (profile, _) = self
                .engine
                .inspect(staging)
                .map_err(|error| VlaModelError::Invalid(format!("{error:#}")))?;
            anyhow::ensure!(
                self.data_access
                    .find(&profile.id, &profile.version)?
                    .is_none(),
                VlaModelError::Conflict(format!(
                    "Version {}/{} is already installed",
                    profile.id, profile.version
                ))
            );
            let dir = self
                .storage
                .install(staging, &profile.id, &profile.version)
                .map_err(|error| VlaModelError::Conflict(error.to_string()))?;
            let mut model = VlaModel {
                profile_id: profile.id.clone(),
                version: profile.version.clone(),
                family: profile.model.clone(),
                robot_id: self.robot_id.clone(),
                display_name,
                notes,
                is_enabled: patch.is_enabled.unwrap_or(true),
                size_bytes: i64::try_from(ModelStorage::size(&dir)).unwrap_or(i64::MAX),
                source: "upload".into(),
                ..Default::default()
            };
            model.id = match self.data_access.insert(&model) {
                Ok(id) => id,
                Err(error) => {
                    let _ = self.storage.remove(&profile.id, &profile.version);
                    return Err(error);
                }
            };
            operation_log::info(
                module_path!(),
                format_args!("Installed VLA model {}", profile.key),
            );
            if model.is_enabled {
                // A load failure is reported through the model's status.
                let _ = self.load(&model);
            }
            self.get(model.id)
        })
    }

    fn discard(&self, staging: &Path) -> bool {
        self.storage.discard(staging)
    }

    fn update(&self, id: i64, patch: VlaModelPatch) -> Result<VlaModel> {
        robot_common_lib::logged_result!("update_vla_model", {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let mut model = self.found(id)?;
            model.display_name = text(
                patch.display_name,
                model.display_name,
                MAX_NAME_CHARS,
                "Display name",
            )?;
            model.notes = text(patch.notes, model.notes, MAX_NOTES_CHARS, "Notes")?;
            match patch.is_enabled {
                Some(false) => {
                    self.unload(&model)?;
                    model.is_enabled = false;
                }
                Some(true) => {
                    self.load(&model).map_err(VlaModelError::Invalid)?;
                    model.is_enabled = true;
                }
                None => {}
            }
            self.data_access.update(&model)?;
            self.get(id)
        })
    }

    fn delete(&self, id: i64) -> Result<bool> {
        robot_common_lib::logged_result!("delete_vla_model", {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            let model = self.found(id)?;
            self.unload(&model)?;
            self.storage.remove(&model.profile_id, &model.version)?;
            let deleted = self.data_access.delete(id)? > 0;
            operation_log::info(
                module_path!(),
                format_args!("Deleted VLA model {}/{}", model.profile_id, model.version),
            );
            Ok(deleted)
        })
    }
}
