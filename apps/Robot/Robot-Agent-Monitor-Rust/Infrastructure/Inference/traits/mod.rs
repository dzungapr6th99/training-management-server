use crate::PolicyRun;
use anyhow::Result;
use robot_common_lib::vla::{VlaInference, VlaJoints, VlaModelState, VlaProfile};
use std::{
    path::Path,
    sync::{Arc, atomic::AtomicUsize},
    time::Duration,
};

pub trait PolicyEngineTrait: Send + Sync {
    fn profile_ready(&self, _profile_id: &str) -> bool {
        true
    }

    /// `robot_id` of the bundle behind a profile; `None` means the primary robot.
    fn profile_robot(&self, _profile_id: &str) -> Option<String> {
        None
    }

    /// Ready profiles with their control period.
    fn ready_profiles(&self) -> Vec<(VlaProfile, Duration)> {
        Vec::new()
    }

    /// Validates a bundle directory against this robot without loading it.
    fn inspect(&self, _dir: &Path) -> Result<(VlaProfile, Duration)> {
        anyhow::bail!("This policy engine does not load bundles")
    }

    /// Registers a bundle and starts loading it in the background. Loading the same
    /// directory again is a no-op unless the previous attempt failed.
    fn load(&self, dir: &Path) -> Result<VlaProfile> {
        self.inspect(dir).map(|(profile, _)| profile)
    }

    /// Drops a bundle's sessions. Returns false when it was not loaded.
    fn unload(&self, _key: &str) -> bool {
        false
    }

    /// State of a registered bundle, or None when it is not loaded.
    fn state(&self, _key: &str) -> Option<VlaModelState> {
        None
    }

    fn infer(
        &self,
        profile_id: &str,
        task: &str,
        observation: &VlaJoints,
        run: &mut PolicyRun,
    ) -> impl Future<Output = Result<VlaInference>> + Send;
}

pub trait PolicyRunTrait {
    /// Number of actions already published; the caller advances it, also while `infer` runs.
    fn cursor(&self) -> Arc<AtomicUsize>;

    /// `applied`: published actions the robot had executed when the observation was taken.
    /// `stamp`: oldest acceptable camera stamp (sec, nanosec), when the cameras share the state's clock.
    fn observed(&mut self, applied: usize, stamp: Option<(i32, u32)>) -> bool;

    /// Actions of the last batch to execute before a newer batch should take over.
    fn replan_steps(&self) -> usize;

    /// The rest of the predicted chunk, starting at the next action to publish.
    fn actions(
        &mut self,
        manifest: &robot_common_lib::model_manifest::ModelManifest,
        observation: &VlaJoints,
        predicted: &[f32],
    ) -> Result<VlaInference>;
}

pub(crate) trait ModelEntryTrait {
    fn state(&self) -> VlaModelState;
    fn set_state(&self, state: VlaModelState) -> bool;
    fn profile(&self) -> VlaProfile;
}

#[cfg(feature = "onnx")]
pub(crate) trait InferenceRuntimeTrait {
    fn infer(
        self: &std::sync::Arc<Self>,
        entry: std::sync::Arc<crate::ModelEntry>,
        task: &str,
        observation: &VlaJoints,
        run: &mut PolicyRun,
    ) -> impl Future<Output = Result<VlaInference>> + Send;
}
