use crate::traits::{ModelEntryTrait, PolicyEngineTrait};
use anyhow::{Context, Result, ensure};
use robot_common_lib::{
    model_manifest::{ModelManifest, parse_manifest},
    operation_log,
    vla::{BundleTarget, VlaError, VlaInference, VlaJoints, VlaModelState, VlaProfile},
};
use robot_ros_bridge::traits::FrameStoreTrait;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, RwLock},
    time::Duration,
};

mod motion;
pub use motion::PolicyRun;
#[path = "../traits/mod.rs"]
pub mod traits;

#[cfg(feature = "onnx")]
mod runtime;
#[cfg(feature = "onnx")]
use traits::InferenceRuntimeTrait;

/// Validates a bundle directory for this robot: manifest schema and digests, robot
/// identity, configured camera topics inside the simulation namespace, control period,
/// and no files besides the manifest and the files it hashes.
pub fn check_bundle(
    dir: &Path,
    target: &BundleTarget,
    topics: &[String],
) -> Result<(ModelManifest, Duration)> {
    let manifest = parse_manifest(&dir.join("manifest.json"))
        .map_err(|error| anyhow::anyhow!("Invalid bundle: {error:#}"))?;
    // the primary robot or one of VLA_EXTRA_ROBOTS, each with its cameras in its own namespace
    let namespace = target.namespace_of(&manifest.robot_id).with_context(|| {
        format!(
            "Bundle targets robot {} but this robot is {}",
            manifest.robot_id, target.robot_id
        )
    })?;
    let prefix = format!("{namespace}/");
    for camera in &manifest.cameras {
        ensure!(
            topics.contains(&camera.topic) && camera.topic.starts_with(&prefix),
            "Camera topic {} is not configured on this robot",
            camera.topic
        );
    }
    let period = manifest
        .step_period(target.step_override_ms)
        .context("Invalid control period")?;
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        ensure!(
            name == "manifest.json" || manifest.sha256.contains_key(&name),
            "Bundle file {name} is not listed in the manifest"
        );
    }
    Ok((manifest, period))
}

pub(crate) struct ModelEntry {
    pub(crate) dir: PathBuf,
    pub(crate) manifest: ModelManifest,
    pub(crate) period: Duration,
    state: Mutex<VlaModelState>,
    #[cfg(feature = "onnx")]
    pub(crate) session: Mutex<Option<Arc<Mutex<runtime::Loaded>>>>,
}

impl ModelEntryTrait for ModelEntry {
    fn state(&self) -> VlaModelState {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn set_state(&self, state: VlaModelState) -> bool {
        *self.state.lock().unwrap_or_else(|e| e.into_inner()) = state;
        true
    }

    fn profile(&self) -> VlaProfile {
        self.manifest.profile()
    }
}

/// Loads and runs ONNX bundles in process. Bundles are registered and removed at
/// runtime; each one warms up in the background, one at a time.
pub struct OnnxPolicy {
    target: BundleTarget,
    frames: Arc<dyn FrameStoreTrait>,
    entries: RwLock<BTreeMap<String, Arc<ModelEntry>>>,
    #[cfg(feature = "onnx")]
    runtime: std::sync::OnceLock<std::result::Result<Arc<runtime::Runtime>, String>>,
}

impl OnnxPolicy {
    pub fn new(frames: Arc<dyn FrameStoreTrait>, target: BundleTarget) -> Self {
        Self {
            target,
            frames,
            entries: RwLock::default(),
            #[cfg(feature = "onnx")]
            runtime: std::sync::OnceLock::new(),
        }
    }

    fn entry(&self, key: &str) -> Option<Arc<ModelEntry>> {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(key)
            .cloned()
    }

    fn start_loading(&self, entry: Arc<ModelEntry>) {
        #[cfg(feature = "onnx")]
        {
            let runtime = self.runtime.get_or_init(|| {
                runtime::Runtime::init(Arc::clone(&self.frames))
                    .map_err(|error| format!("ONNX Runtime is unavailable: {error:#}"))
            });
            let runtime = match runtime {
                Ok(runtime) => Arc::clone(runtime),
                Err(message) => {
                    entry.set_state(VlaModelState::Failed(message.clone()));
                    return;
                }
            };
            match tokio::runtime::Handle::try_current() {
                Ok(handle) => {
                    handle.spawn_blocking(move || runtime::warmup(&runtime, &entry));
                }
                Err(_) => {
                    entry.set_state(VlaModelState::Failed(
                        "No async runtime to load the model".into(),
                    ));
                }
            }
        }
        #[cfg(not(feature = "onnx"))]
        entry.set_state(VlaModelState::Failed(
            "This build has no ONNX support (build with --features onnx)".into(),
        ));
    }
}

impl PolicyEngineTrait for OnnxPolicy {
    fn profile_robot(&self, profile_id: &str) -> Option<String> {
        self.entry(profile_id)
            .map(|entry| entry.manifest.robot_id.clone())
    }

    fn profile_ready(&self, profile_id: &str) -> bool {
        self.entry(profile_id)
            .is_some_and(|entry| entry.state() == VlaModelState::Ready)
    }

    fn ready_profiles(&self) -> Vec<(VlaProfile, Duration)> {
        self.entries
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .filter(|entry| entry.state() == VlaModelState::Ready)
            .map(|entry| (entry.profile(), entry.period))
            .collect()
    }

    fn inspect(&self, dir: &Path) -> Result<(VlaProfile, Duration)> {
        check_bundle(dir, &self.target, &self.frames.topics())
            .map(|(manifest, period)| (manifest.profile(), period))
    }

    fn load(&self, dir: &Path) -> Result<VlaProfile> {
        robot_common_lib::logged_result!("load_vla_bundle", {
            let (manifest, period) = check_bundle(dir, &self.target, &self.frames.topics())?;
            let profile = manifest.profile();
            let entry = {
                let mut entries = self.entries.write().unwrap_or_else(|e| e.into_inner());
                if let Some(current) = entries.get(&profile.key)
                    && current.dir == dir
                    && !matches!(current.state(), VlaModelState::Failed(_))
                {
                    return Ok(profile);
                }
                let entry = Arc::new(ModelEntry {
                    dir: dir.to_path_buf(),
                    manifest,
                    period,
                    state: Mutex::new(VlaModelState::Loading),
                    #[cfg(feature = "onnx")]
                    session: Mutex::new(None),
                });
                entries.insert(profile.key.clone(), Arc::clone(&entry));
                entry
            };
            operation_log::info(
                module_path!(),
                format_args!("Starting VLA bundle load profile={}", profile.key),
            );
            self.start_loading(entry);
            Ok(profile)
        })
    }

    fn unload(&self, key: &str) -> bool {
        let removed = self
            .entries
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .remove(key)
            .is_some();
        if removed {
            operation_log::info(
                module_path!(),
                format_args!("Unloaded VLA bundle profile={key}"),
            );
        }
        removed
    }

    fn state(&self, key: &str) -> Option<VlaModelState> {
        self.entry(key).map(|entry| entry.state())
    }

    async fn infer(
        &self,
        profile_id: &str,
        task: &str,
        observation: &VlaJoints,
        run: &mut PolicyRun,
    ) -> Result<VlaInference> {
        let entry = self
            .entry(profile_id)
            .filter(|entry| entry.state() == VlaModelState::Ready)
            .ok_or(VlaError::Unavailable)?;
        #[cfg(feature = "onnx")]
        if let Some(Ok(runtime)) = self.runtime.get() {
            return robot_common_lib::logged_result!(async "infer_onnx", {
                runtime.infer(entry, task, observation, run).await
            })
            .map_err(|error| {
                if error.downcast_ref::<VlaError>() == Some(&VlaError::Busy) {
                    error
                } else {
                    VlaError::Unavailable.into()
                }
            });
        }
        let _ = (entry, task, observation, run);
        Err(VlaError::Unavailable.into())
    }
}
