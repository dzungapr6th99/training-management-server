use crate::vla::VlaProfile;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io,
    path::Path,
    str::FromStr,
};

/// ONNX Runtime execution provider a bundle runs on. `auto`: TensorRT, falling back to CUDA then CPU without error;
/// `tensorrt` / `cuda`: that provider or the load fails (then CPU for the operators it does not take).
#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum OrtProvider {
    Auto,
    Tensorrt,
    Cuda,
    Cpu,
}

impl OrtProvider {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Tensorrt => "tensorrt",
            Self::Cuda => "cuda",
            Self::Cpu => "cpu",
        }
    }
}

impl FromStr for OrtProvider {
    type Err = anyhow::Error;
    fn from_str(value: &str) -> Result<Self> {
        Ok(match value.trim() {
            "auto" => Self::Auto,
            "tensorrt" => Self::Tensorrt,
            "cuda" => Self::Cuda,
            "cpu" => Self::Cpu,
            _ => anyhow::bail!("ONNX provider must be auto, tensorrt, cuda or cpu"),
        })
    }
}

/// `profile_id=provider[,profile_id=provider...]` (`VLA_PROVIDER_OVERRIDES`): the operator's choice, ahead of the
/// bundle's `provider`; an empty value overrides nothing.
pub fn parse_provider_overrides(spec: &str) -> Result<HashMap<String, OrtProvider>> {
    let mut overrides = HashMap::new();
    for item in spec
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
    {
        let (id, provider) = item
            .split_once('=')
            .context("Expected profile_id=provider in VLA_PROVIDER_OVERRIDES")?;
        let id = id.trim();
        ensure!(!id.is_empty(), "Empty profile id in VLA_PROVIDER_OVERRIDES");
        ensure!(
            overrides.insert(id.to_owned(), provider.parse()?).is_none(),
            "Duplicate profile id in VLA_PROVIDER_OVERRIDES"
        );
    }
    Ok(overrides)
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelManifest {
    pub schema: u32,
    pub control_hz: f64,
    pub id: String,
    pub version: String,
    pub family: String,
    pub robot_id: String,
    pub uses_task: bool,
    pub state_dim: usize,
    pub action_dim: usize,
    pub chunk_size: usize,
    pub training_steps: Option<u64>,
    pub exec_steps: usize,
    pub eval_tag: Option<String>,
    pub eval_exec_steps: Option<usize>,
    pub denoise_steps: usize,
    pub cameras: Vec<CameraInput>,
    pub joint_map: JointMap,
    pub normalization: Normalization,
    #[serde(default)]
    pub synergies: BTreeMap<String, GraspSynergy>,
    pub joint_limits: BTreeMap<String, [f64; 2]>,
    pub joint_velocity_limits: BTreeMap<String, f64>,
    pub graphs: BTreeMap<String, Graph>,
    pub sha256: BTreeMap<String, String>,
    /// PyTorch/ONNX comparison written by the exporter (read-only record; bundles exported before it have none).
    #[serde(default)]
    pub parity: Option<Parity>,
    /// Execution provider this bundle should run on; None: the process default (`ORT_PROVIDER`).
    #[serde(default)]
    pub provider: Option<OrtProvider>,
    /// Where each input of the training data came from (sensors, encodings such as the depth grey scale), copied by
    /// the exporter from the training job (read-only record; tells which sensors the robot must provide).
    #[serde(default)]
    pub sources: Option<serde_json::Value>,
    /// Extra state vectors the policy was trained with (sim-only perception columns). The runtime has no source for
    /// them, so a bundle that declares any is refused at load.
    #[serde(default)]
    pub vector_inputs: Option<Vec<serde_json::Value>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Parity {
    pub rtol: f64,
    pub atol: f64,
    pub runtime: String,
    pub samples: Vec<ParitySample>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ParitySample {
    pub seed: u64,
    pub max_abs_error: f64,
    pub within_tolerance: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CameraInput {
    pub key: String,
    pub topic: String,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointMap {
    pub state: Vec<String>,
    pub action: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraspSynergy {
    pub thumb: (String, [f64; 2]),
    pub fingers: BTreeMap<String, [f64; 2]>,
    pub poses: BTreeMap<String, [f64; 3]>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Normalization {
    pub state: Statistics,
    pub action: Statistics,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Statistics {
    pub mean: Vec<f64>,
    pub std: Vec<f64>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    pub file: String,
    pub inputs: BTreeMap<String, String>,
    pub outputs: BTreeMap<String, String>,
}

impl ModelManifest {
    pub fn step_period(&self, override_ms: Option<u64>) -> Result<std::time::Duration> {
        ensure!(
            self.control_hz.is_finite() && self.control_hz > 0.0,
            "control_hz must be finite and positive"
        );
        let period = std::time::Duration::try_from_secs_f64(1.0 / self.control_hz)?;
        ensure!(!period.is_zero(), "control_hz yields a zero step period");
        if let Some(ms) = override_ms {
            ensure!(
                std::time::Duration::from_millis(ms) == period,
                "VLA_STEP_PERIOD_MS={ms} ms differs from bundle period {:.9} ms ({} Hz)",
                period.as_secs_f64() * 1000.0,
                self.control_hz
            );
        }
        Ok(period)
    }

    pub fn profile(&self) -> VlaProfile {
        VlaProfile {
            key: crate::vla::profile_key(&self.id, &self.version),
            id: self.id.clone(),
            model: self.family.clone(),
            version: self.version.clone(),
        }
    }

    fn validate(&self) -> Result<()> {
        ensure!(
            self.schema == 3,
            "Unsupported model manifest schema; export a schema 3 bundle"
        );
        self.step_period(None)?;
        ensure!(
            self.vector_inputs.as_ref().is_none_or(Vec::is_empty),
            "Bundle needs extra vector inputs the robot cannot provide; export it without them"
        );
        ensure!(
            [&self.id, &self.version, &self.robot_id]
                .into_iter()
                .all(|id| name(id)),
            "Invalid model identity"
        );
        ensure!(
            matches!(
                self.family.as_str(),
                "act" | "smolvla" | "groot" | "turbovla"
            ),
            "Unsupported model family"
        );
        // TurboVLA: one graph `main` like ACT, plus the instruction's BERT tokens (export_turbovla_bundle.py)
        ensure!(
            self.family != "turbovla" || self.uses_task,
            "TurboVLA requires task tokens"
        );
        ensure!(
            self.family != "act" || !self.uses_task,
            "ACT cannot use task tokens"
        );
        ensure!(
            self.family != "smolvla" || self.uses_task,
            "SmolVLA requires task tokens"
        );
        ensure!(
            self.family != "groot" || self.uses_task,
            "GR00T requires task tokens"
        );
        ensure!(
            (1..=1024).contains(&self.state_dim)
                && (1..=1024).contains(&self.action_dim)
                && (1..=1024).contains(&self.chunk_size)
                && (1..=self.chunk_size).contains(&self.exec_steps)
                && self.denoise_steps <= 100,
            "Invalid policy dimensions or step counts"
        );
        for (joints, dim, stats) in [
            (
                &self.joint_map.state,
                self.state_dim,
                &self.normalization.state,
            ),
            (
                &self.joint_map.action,
                self.action_dim,
                &self.normalization.action,
            ),
        ] {
            ensure!(joints.len() == dim && unique(joints), "Invalid joint map");
            ensure!(
                stats.mean.len() == dim
                    && stats.std.len() == dim
                    && stats.mean.iter().all(|value| value.is_finite())
                    && stats
                        .std
                        .iter()
                        .all(|value| value.is_finite() && *value >= 0.0),
                "Invalid normalization statistics"
            );
        }
        ensure!(
            self.normalization
                .state
                .std
                .iter()
                .all(|scale| *scale > 0.0),
            "State normalization requires positive denominators"
        );
        for (channel, grasp) in &self.synergies {
            ensure!(
                self.joint_map.state.contains(channel) && self.joint_map.action.contains(channel),
                "Unused grasp synergy"
            );
            ensure!(
                !grasp.fingers.is_empty() && !grasp.poses.is_empty(),
                "Empty grasp synergy"
            );
            for (joint, &[lo, hi]) in grasp
                .fingers
                .iter()
                .chain(std::iter::once((&grasp.thumb.0, &grasp.thumb.1)))
            {
                ensure!(
                    grasp.poses.contains_key(joint) && lo.is_finite() && hi.is_finite() && lo != hi,
                    "Invalid grasp closure calibration"
                );
            }
            ensure!(
                grasp.poses.values().flatten().all(|v| v.is_finite()),
                "Invalid grasp pose"
            );
        }
        let joints: Vec<_> = self
            .joint_map
            .action
            .iter()
            .flat_map(|channel| {
                self.synergies.get(channel).map_or_else(
                    || vec![channel.clone()],
                    |grasp| grasp.poses.keys().cloned().collect(),
                )
            })
            .collect();
        ensure!(
            unique(&joints)
                && self.joint_limits.len() == joints.len()
                && self.joint_velocity_limits.len() == joints.len(),
            "Invalid joint limits"
        );
        for joint in &joints {
            let [lo, hi] = *self
                .joint_limits
                .get(joint)
                .context("Missing position limit")?;
            let speed = *self
                .joint_velocity_limits
                .get(joint)
                .context("Missing velocity limit")?;
            ensure!(
                lo.is_finite() && hi.is_finite() && lo < hi && speed.is_finite() && speed > 0.0,
                "Invalid limits for {joint}"
            );
        }
        let mut keys = HashSet::new();
        let mut topics = HashSet::new();
        ensure!(self.cameras.len() <= 8, "Too many camera inputs");
        for camera in &self.cameras {
            ensure!(
                name(&camera.key)
                    && keys.insert(&camera.key)
                    && camera.topic.starts_with('/')
                    && !camera.topic.chars().any(char::is_whitespace)
                    && topics.insert(&camera.topic)
                    && (1..=2048).contains(&camera.width)
                    && (1..=2048).contains(&camera.height),
                "Invalid or duplicate camera input"
            );
        }
        let mut inputs = vec!["state".to_owned()];
        inputs.extend(
            self.cameras
                .iter()
                .map(|camera| format!("image_{}", camera.key)),
        );
        if self.family == "groot" {
            // Task text tokens (without special tokens); the graph adds the chat prompt around them.
            inputs.push("task_ids".into());
        } else if self.uses_task {
            inputs.extend(["input_ids".into(), "attention_mask".into()]);
        }
        if self.graphs.len() == 1
            && self.family != "groot"
            && let Some(main) = self.graphs.get("main")
        {
            if self.family == "smolvla" {
                inputs.push("noise".into());
                ensure!(self.denoise_steps > 0, "SmolVLA requires denoise steps");
            }
            validate_graph(main, &inputs, &["actions"])?;
        } else if self.family == "smolvla"
            && self.graphs.len() == 2
            && let (Some(encoder), Some(denoise)) =
                (self.graphs.get("encoder"), self.graphs.get("denoise"))
        {
            ensure!(self.denoise_steps > 0, "SmolVLA requires denoise steps");
            let cache: Vec<_> = encoder.outputs.keys().map(String::as_str).collect();
            ensure!(
                cache.contains(&"prefix_padding")
                    && cache.len() > 1
                    && cache.len() <= 257
                    && cache
                        .iter()
                        .all(|key| *key == "prefix_padding" || key.starts_with("prefix_kv_")),
                "Invalid encoder cache outputs"
            );
            validate_graph(encoder, &inputs, &cache)?;
            let mut denoise_inputs = vec!["sample".into(), "timestep".into()];
            denoise_inputs.extend(cache.into_iter().map(str::to_owned));
            validate_graph(denoise, &denoise_inputs, &["next_sample"])?;
        } else if self.family == "groot"
            && self.graphs.len() == 3
            && let (Some(encoder), Some(denoise), Some(decode)) = (
                self.graphs.get("encoder"),
                self.graphs.get("denoise"),
                self.graphs.get("decode"),
            )
        {
            ensure!(self.denoise_steps > 0, "GR00T requires denoise steps");
            let features = ["vl_embeds", "state_features", "image_mask", "attn_mask"];
            validate_graph(encoder, &inputs, &features)?;
            let mut denoise_inputs = vec!["sample".to_owned(), "timestep".to_owned()];
            denoise_inputs.extend(features.iter().map(|name| (*name).to_owned()));
            validate_graph(denoise, &denoise_inputs, &["next_sample"])?;
            validate_graph(decode, &["sample".to_owned()], &["actions"])?;
        } else {
            anyhow::bail!("Unsupported ONNX graph layout");
        }
        Ok(())
    }
}

fn validate_graph(graph: &Graph, inputs: &[String], outputs: &[&str]) -> Result<()> {
    ensure!(
        graph.file.ends_with(".onnx") && file_name(&graph.file),
        "Invalid graph file name"
    );
    ensure!(
        graph.inputs.len() == inputs.len()
            && inputs.iter().all(|key| graph.inputs.contains_key(key))
            && graph.outputs.len() == outputs.len()
            && outputs.iter().all(|key| graph.outputs.contains_key(*key)),
        "Invalid graph tensor semantics"
    );
    ensure!(
        unique(&graph.inputs.values().cloned().collect::<Vec<_>>())
            && unique(&graph.outputs.values().cloned().collect::<Vec<_>>()),
        "Invalid or duplicate graph tensor names"
    );
    Ok(())
}

fn unique(values: &[String]) -> bool {
    let mut seen = HashSet::new();
    values
        .iter()
        .all(|value| !value.trim().is_empty() && seen.insert(value))
}

/// Model id, version and robot id: ASCII letters, digits, `-` and `_`.
pub fn name(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value.as_bytes()[0].is_ascii_alphanumeric()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
}

/// Bundle file names are flat: no directories, no leading dot.
pub fn file_name(value: &str) -> bool {
    !value.is_empty()
        && value.as_bytes()[0].is_ascii_alphanumeric()
        && value
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
}

pub fn read_manifest(path: &Path) -> Result<ModelManifest> {
    let file = File::open(path)?;
    ensure!(
        file.metadata()?.len() <= 1024 * 1024,
        "Manifest exceeds size limit"
    );
    let manifest: ModelManifest = serde_json::from_reader(io::BufReader::new(file))?;
    manifest.validate()?;
    Ok(manifest)
}

pub fn parse_manifest(path: &Path) -> Result<ModelManifest> {
    let manifest = read_manifest(path)?;
    for file in manifest
        .graphs
        .values()
        .map(|graph| graph.file.as_str())
        .chain(manifest.uses_task.then_some("tokenizer.json"))
        .chain((manifest.family == "groot").then_some("groot.json"))
    {
        ensure!(
            manifest.sha256.contains_key(file),
            "Missing digest for {file}"
        );
    }
    let dir = path.parent().context("Missing bundle directory")?;
    for (name, expected) in &manifest.sha256 {
        ensure!(
            file_name(name) && name != "manifest.json",
            "Invalid bundle file name"
        );
        let path = dir.join(name);
        ensure!(
            fs::symlink_metadata(&path)?.is_file(),
            "Expected regular bundle file {name}"
        );
        let mut hash = Sha256::new();
        io::copy(&mut File::open(path)?, &mut hash)?;
        ensure!(
            format!("{:x}", hash.finalize()) == *expected,
            "SHA-256 mismatch for {name}"
        );
    }
    Ok(manifest)
}

/// What a runtime needs around the three GR00T graphs; written next to them as `groot.json`.
/// Extra keys (prompt token ids, camera grid, ...) describe what is baked into the graphs and are ignored here.
#[derive(Debug, Deserialize)]
pub struct GrootRuntime {
    /// Lower-case the task and drop everything but letters, digits, spaces and `_` (the LeRobot processor does this).
    pub formalize_language: bool,
    pub max_task_tokens: usize,
    pub noise_shape: [usize; 3],
    pub denoise_steps: usize,
    /// Discretised flow-matching time of each denoise step.
    pub timesteps: Vec<i64>,
    pub camera_order: Vec<String>,
}

impl GrootRuntime {
    /// Reads and checks `groot.json` against the manifest it belongs to.
    pub fn parse(path: &Path, manifest: &ModelManifest) -> Result<Self> {
        let file = File::open(path).context("Missing groot.json")?;
        ensure!(
            file.metadata()?.len() <= 1024 * 1024,
            "groot.json exceeds size limit"
        );
        let runtime: Self = serde_json::from_reader(io::BufReader::new(file))?;
        ensure!(
            (1..=1024).contains(&runtime.max_task_tokens),
            "Invalid max_task_tokens"
        );
        ensure!(
            runtime.noise_shape[0] == 1
                && runtime.noise_shape[1] == manifest.chunk_size
                && (manifest.action_dim..=1024).contains(&runtime.noise_shape[2]),
            "groot.json noise_shape does not match the manifest"
        );
        ensure!(
            runtime.denoise_steps == manifest.denoise_steps
                && runtime.timesteps.len() == runtime.denoise_steps
                && runtime.timesteps.iter().all(|t| (0..=10_000).contains(t)),
            "groot.json denoise steps do not match the manifest"
        );
        ensure!(
            runtime
                .camera_order
                .iter()
                .eq(manifest.cameras.iter().map(|camera| &camera.key)),
            "groot.json camera order does not match the manifest"
        );
        Ok(runtime)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    fn graph(file: &str, inputs: &[&str], outputs: &[&str]) -> Value {
        let map = |names: &[&str]| -> Value {
            names.iter().map(|n| ((*n).to_owned(), json!(n))).collect()
        };
        json!({"file": file, "inputs": map(inputs), "outputs": map(outputs)})
    }

    fn groot() -> Value {
        let features = ["vl_embeds", "state_features", "image_mask", "attn_mask"];
        let mut denoise = vec!["sample", "timestep"];
        denoise.extend(features);
        json!({
            "schema": 3, "control_hz": 25, "id": "arm", "version": "v1", "family": "groot",
            "robot_id": "robot", "uses_task": true, "state_dim": 1, "action_dim": 1,
            "chunk_size": 2, "exec_steps": 2, "denoise_steps": 4,
            "cameras": [{"key": "camera1", "topic": "/robot_sim/camera1/image_raw", "width": 8, "height": 8}],
            "joint_map": {"state": ["a"], "action": ["a"]},
            "normalization": {"state": {"mean": [0.0], "std": [1.0]}, "action": {"mean": [0.0], "std": [1.0]}},
            "joint_limits": {"a": [-1.0, 1.0]}, "joint_velocity_limits": {"a": 1.0},
            "graphs": {
                "encoder": graph("encoder.onnx", &["state", "image_camera1", "task_ids"], &features),
                "denoise": graph("denoise.onnx", &denoise, &["next_sample"]),
                "decode": graph("decode.onnx", &["sample"], &["actions"]),
            },
            "sha256": {}
        })
    }

    fn check(value: Value) -> Result<()> {
        serde_json::from_value::<ModelManifest>(value)?.validate()
    }

    #[test]
    fn depth_camera_with_sources_loads_and_vector_inputs_are_refused() {
        let mut value = groot();
        value["cameras"] = json!([
            {"key": "camera1", "topic": "/robot_sim/camera1/image_raw", "width": 8, "height": 8},
            {"key": "camera1_depth", "topic": "/robot_sim/camera1_depth/image_raw", "width": 8, "height": 8}
        ]);
        value["graphs"]["encoder"]["inputs"]["image_camera1_depth"] = json!("image_camera1_depth");
        value["sources"] = json!({"schema": "feature-sources/1", "features": {
            "observation.images.camera1_depth": {"encoding": {"type": "grey_video", "range_m": [0.2, 2.0]}}}});
        check(value.clone()).unwrap();
        value["vector_inputs"] = json!([]);
        check(value.clone()).unwrap();
        value["vector_inputs"] = json!([{"key": "observation.objects", "offset": 0, "shape": [384]}]);
        assert!(check(value).is_err());
    }

    #[test]
    fn provider_is_optional_and_checked() {
        let mut value = groot();
        assert!(
            serde_json::from_value::<ModelManifest>(value.clone())
                .unwrap()
                .provider
                .is_none()
        );
        value["provider"] = json!("cuda");
        let manifest = serde_json::from_value::<ModelManifest>(value.clone()).unwrap();
        assert_eq!(manifest.provider, Some(OrtProvider::Cuda));
        value["provider"] = json!("directml");
        assert!(serde_json::from_value::<ModelManifest>(value).is_err());
    }

    #[test]
    fn provider_overrides_parse() {
        let overrides =
            parse_provider_overrides(" franka_turbovla_std=cuda , franka_act=tensorrt ").unwrap();
        assert_eq!(overrides["franka_turbovla_std"], OrtProvider::Cuda);
        assert_eq!(overrides["franka_act"], OrtProvider::Tensorrt);
        assert!(parse_provider_overrides("").unwrap().is_empty());
        assert!(parse_provider_overrides("a").is_err());
        assert!(parse_provider_overrides("a=gpu").is_err());
        assert!(parse_provider_overrides("a=cuda,a=cpu").is_err());
    }

    #[test]
    fn accepts_the_three_graph_groot_layout() {
        check(groot()).unwrap();
    }

    #[test]
    fn rejects_malformed_groot_manifests() {
        let mut no_task = groot();
        no_task["uses_task"] = json!(false);
        assert!(check(no_task).is_err());
        let mut no_steps = groot();
        no_steps["denoise_steps"] = json!(0);
        assert!(check(no_steps).is_err());
        let mut missing_decode = groot();
        missing_decode["graphs"]
            .as_object_mut()
            .unwrap()
            .remove("decode");
        assert!(check(missing_decode).is_err());
        let mut smolvla_inputs = groot();
        smolvla_inputs["graphs"]["encoder"]["inputs"] = graph(
            "encoder.onnx",
            &["state", "image_camera1", "input_ids", "attention_mask"],
            &[],
        )["inputs"]
            .clone();
        assert!(check(smolvla_inputs).is_err());
        let mut main_only = groot();
        main_only["graphs"] =
            json!({"main": graph("p.onnx", &["state", "image_camera1", "task_ids"], &["actions"])});
        assert!(check(main_only).is_err());
    }

    #[test]
    fn groot_runtime_is_checked_against_the_manifest() {
        let manifest: ModelManifest = serde_json::from_value(groot()).unwrap();
        let dir = std::env::temp_dir().join(format!("groot-runtime-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("groot.json");
        let write = |value: Value| std::fs::write(&path, value.to_string()).unwrap();
        let valid = json!({
            "formalize_language": true, "max_task_tokens": 256, "noise_shape": [1, 2, 132],
            "denoise_steps": 4, "timesteps": [0, 250, 500, 750], "camera_order": ["camera1"],
            "prefix_ids": [1, 2], "image_token_id": 7
        });
        write(valid.clone());
        let parsed = GrootRuntime::parse(&path, &manifest).unwrap();
        assert_eq!(parsed.timesteps, [0, 250, 500, 750]);
        for (key, bad) in [
            ("noise_shape", json!([1, 3, 132])),
            ("timesteps", json!([0, 250])),
            ("camera_order", json!(["camera2"])),
            ("max_task_tokens", json!(0)),
        ] {
            let mut broken = valid.clone();
            broken[key] = bad;
            write(broken);
            assert!(GrootRuntime::parse(&path, &manifest).is_err(), "{key}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
