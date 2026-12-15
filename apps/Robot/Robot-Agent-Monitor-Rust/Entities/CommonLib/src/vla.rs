use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

pub struct VlaOptions {
    /// Total command deadline, including observations, inference and publishing.
    pub timeout_ms: u64,
    /// The primary robot: its id, simulation namespace and JointState topics.
    pub robot_id: String,
    pub sim_namespace: String,
    pub command_topic: String,
    pub state_topic: String,
    pub max_steps: u32,
    /// More robots served by the same process (`VLA_EXTRA_ROBOTS`), each in its own simulation namespace.
    pub extra_robots: Vec<VlaRobot>,
    /// Width (Gaussian sigma, in control steps) of the smoothing of GR00T arm commands; 0 turns it off.
    pub smooth_steps: f64,
    /// Action channels containing this text are smoothed. Fingers must keep their exact timing.
    pub smooth_joints: String,
}

impl Default for VlaOptions {
    fn default() -> Self {
        Self {
            timeout_ms: 600_000,
            robot_id: "yellowarm_orca_dual".into(),
            sim_namespace: "/yellowarm_sim".into(),
            command_topic: "/yellowarm_sim/joint_command".into(),
            state_topic: "/yellowarm_sim/joint_states".into(),
            max_steps: 1000,
            extra_robots: Vec::new(),
            smooth_steps: 1.5,
            smooth_joints: "yellowarm_joint".into(),
        }
    }
}

/// One robot a bundle may target: `robot_id` of its manifest, the namespace its camera topics live in and the
/// JointState topics a command reads and writes.
#[derive(Clone, Debug, PartialEq)]
pub struct VlaRobot {
    pub robot_id: String,
    pub sim_namespace: String,
    pub command_topic: String,
    pub state_topic: String,
}

impl VlaRobot {
    /// `<namespace>/joint_command` and `<namespace>/joint_states`, as for the primary robot.
    pub fn in_namespace(robot_id: &str, namespace: &str) -> Self {
        Self {
            robot_id: robot_id.into(),
            sim_namespace: namespace.into(),
            command_topic: format!("{namespace}/joint_command"),
            state_topic: format!("{namespace}/joint_states"),
        }
    }
}

impl VlaOptions {
    /// The primary robot followed by `extra_robots`.
    pub fn robots(&self) -> Vec<VlaRobot> {
        let primary = VlaRobot {
            robot_id: self.robot_id.clone(),
            sim_namespace: self.sim_namespace.clone(),
            command_topic: self.command_topic.clone(),
            state_topic: self.state_topic.clone(),
        };
        std::iter::once(primary)
            .chain(self.extra_robots.iter().cloned())
            .collect()
    }

    /// The robot a profile drives: `None` (an engine that does not say) is the primary robot.
    pub fn robot(&self, robot_id: Option<&str>) -> Option<VlaRobot> {
        let robots = self.robots();
        match robot_id {
            None => robots.into_iter().next(),
            Some(id) => robots.into_iter().find(|robot| robot.robot_id == id),
        }
    }
}

/// `id=/namespace[,id=/namespace...]` (`VLA_EXTRA_ROBOTS`); an empty value is no extra robot.
pub fn parse_robots(spec: &str) -> Result<Vec<VlaRobot>> {
    let mut ids = HashSet::new();
    spec.split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| {
            let (id, namespace) = item
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("Expected robot_id=/namespace"))?;
            let (id, namespace) = (id.trim(), namespace.trim());
            ensure!(
                !id.is_empty()
                    && id
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'),
                "Invalid VLA robot id"
            );
            ensure!(
                namespace.starts_with('/'),
                "VLA namespace must start with /"
            );
            ensure!(ids.insert(id.to_owned()), "Duplicate VLA robot id");
            Ok(VlaRobot::in_namespace(id, namespace))
        })
        .collect()
}

/// What an installed bundle must match on this robot.
#[derive(Clone, Debug)]
pub struct BundleTarget {
    pub robot_id: String,
    /// ROS namespace of the simulation, e.g. `/yellowarm_sim`.
    pub namespace: String,
    pub step_override_ms: Option<u64>,
    /// More robots served by the same process (`VLA_EXTRA_ROBOTS`): a bundle may target any of them, with its cameras
    /// inside that robot's namespace.
    pub extra_robots: Vec<VlaRobot>,
}

impl BundleTarget {
    /// Simulation namespace of `robot_id` on this process, or None when it serves no such robot.
    pub fn namespace_of(&self, robot_id: &str) -> Option<&str> {
        if robot_id == self.robot_id {
            return Some(&self.namespace);
        }
        self.extra_robots
            .iter()
            .find(|robot| robot.robot_id == robot_id)
            .map(|robot| robot.sim_namespace.as_str())
    }
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VlaProfile {
    /// Unique per installed bundle: `{id}@{version}`. Commands accept it or a bare `id`.
    #[serde(default)]
    pub key: String,
    pub id: String,
    pub model: String,
    pub version: String,
}

pub fn profile_key(id: &str, version: &str) -> String {
    format!("{id}@{version}")
}

/// Runtime state of one installed bundle.
#[derive(Clone, Debug, PartialEq)]
pub enum VlaModelState {
    Disabled,
    Loading,
    Ready,
    Failed(String),
    Missing,
}

impl VlaModelState {
    pub fn status(&self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Failed(_) => "failed",
            Self::Missing => "missing",
        }
    }

    pub fn error(&self) -> Option<String> {
        match self {
            Self::Failed(message) => Some(message.clone()),
            Self::Missing => Some("Bundle files are missing on disk".into()),
            _ => None,
        }
    }
}

/// Errors of model management. `Invalid` carries a message safe to show to the user.
#[derive(Debug, Clone, PartialEq)]
pub enum VlaModelError {
    NotFound,
    Conflict(String),
    InUse,
    Invalid(String),
}
impl std::fmt::Display for VlaModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotFound => f.write_str("VLA model not found"),
            Self::Conflict(message) | Self::Invalid(message) => f.write_str(message),
            Self::InUse => f.write_str("The VLA model is running a command; stop it first"),
        }
    }
}
impl std::error::Error for VlaModelError {}

pub fn parse_profiles(json: &str) -> Result<Vec<VlaProfile>> {
    let profiles: Vec<VlaProfile> = serde_json::from_str(json)?;
    let mut ids = HashSet::new();
    for profile in &profiles {
        ensure!(
            !profile.id.trim().is_empty() && !profile.version.trim().is_empty(),
            "Empty VLA profile id or version"
        );
        ensure!(
            matches!(
                profile.model.as_str(),
                "act" | "smolvla" | "groot" | "turbovla"
            ),
            "Unsupported VLA model"
        );
        ensure!(ids.insert(&profile.id), "Duplicate VLA profile id");
    }
    Ok(profiles)
}

/// Named joint positions in ROS units.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VlaJoints {
    pub name: Vec<String>,
    pub position: Vec<f64>,
}

impl VlaJoints {
    pub fn validate(&self) -> Result<bool> {
        ensure!(
            !self.name.is_empty() && self.name.len() == self.position.len(),
            "Invalid VLA joint array lengths"
        );
        let mut names = HashSet::new();
        ensure!(
            self.name
                .iter()
                .all(|name| !name.trim().is_empty() && names.insert(name)),
            "Invalid VLA joint names"
        );
        ensure!(
            self.position.iter().all(|value| value.is_finite()),
            "Invalid VLA joint positions"
        );
        Ok(true)
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VlaInference {
    pub actions: Vec<VlaJoints>,
    pub done: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VlaError {
    InvalidRequest,
    ProfileNotFound,
    Busy,
    Unavailable,
    Timeout,
}
impl std::fmt::Display for VlaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::InvalidRequest => "Invalid VLA request",
            Self::ProfileNotFound => "VLA profile not found",
            Self::Busy => "A VLA command is already running",
            Self::Unavailable => "ROS or VLA is unavailable",
            Self::Timeout => "VLA command timed out",
        })
    }
}
impl std::error::Error for VlaError {}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn profiles_validate_at_configuration_boundary() {
        let valid = r#"[{"id":"arm","model":"smolvla","version":"v1"}]"#;
        assert_eq!(profile_key("arm", "v1"), "arm@v1");
        assert_eq!(parse_profiles(valid).unwrap().len(), 1);
        assert!(parse_profiles(&valid.replace("smolvla", "unknown")).is_err());
        assert!(parse_profiles(&valid.replace("smolvla", "turbovla")).is_ok());
        assert!(
            parse_profiles(&format!(
                "[{},{}]",
                &valid[1..valid.len() - 1],
                &valid[1..valid.len() - 1]
            ))
            .is_err()
        );
        assert!(parse_profiles(&valid.replace("\"version\"", "\"extra\"")).is_err());
        assert!(parse_profiles("[]").unwrap().is_empty());
    }
    #[test]
    fn extra_robots_parse_and_resolve() {
        let extra = parse_robots(" franka_fr3=/franka_sim ").unwrap();
        assert_eq!(extra[0].command_topic, "/franka_sim/joint_command");
        assert_eq!(extra[0].state_topic, "/franka_sim/joint_states");
        assert!(parse_robots("").unwrap().is_empty());
        assert!(parse_robots("franka_fr3").is_err());
        assert!(parse_robots("franka_fr3=franka_sim").is_err());
        assert!(parse_robots("a=/a_sim,a=/b_sim").is_err());
        let options = VlaOptions {
            extra_robots: extra,
            ..Default::default()
        };
        assert_eq!(options.robot(None).unwrap().robot_id, "yellowarm_orca_dual");
        assert_eq!(
            options.robot(Some("franka_fr3")).unwrap().sim_namespace,
            "/franka_sim"
        );
        assert!(options.robot(Some("other")).is_none());
    }
    #[test]
    fn rejects_invalid_joint_actions() {
        let mut joints = VlaJoints {
            name: vec!["joint".into()],
            position: vec![0.0],
        };
        assert!(joints.validate().is_ok());
        joints.position[0] = f64::NAN;
        assert!(joints.validate().is_err());
        joints.position.clear();
        assert!(joints.validate().is_err());
    }
}
