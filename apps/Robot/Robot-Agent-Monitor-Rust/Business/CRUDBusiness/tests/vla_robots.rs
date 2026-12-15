//! One process, several robots (`VLA_EXTRA_ROBOTS`): a command reads the state topic and writes the command topic of
//! the robot its profile's bundle targets, never another robot's.
use anyhow::Result;
use robot_common_lib::{
    ros::{Direction, Topic},
    vla::*,
};
use robot_crud_business::{
    robot_ros_bl::RosStatus,
    traits::{RobotRosBLTrait, VlaBLTrait},
    vla_bl::VlaBL,
};
use robot_inference::{PolicyRun, traits::PolicyEngineTrait};
use robot_ros_bridge::{RosMessageEvent, RosMessageType};
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::broadcast;

/// Profile `franka` is a Franka bundle, `arm` says nothing (the primary robot), `ghost` targets an unconfigured robot.
struct Engine;
impl PolicyEngineTrait for Engine {
    fn ready_profiles(&self) -> Vec<(VlaProfile, Duration)> {
        ["arm", "franka", "ghost"]
            .into_iter()
            .map(profile)
            .collect()
    }

    fn profile_robot(&self, profile_key: &str) -> Option<String> {
        match profile_key.split('@').next() {
            Some("franka") => Some("franka_fr3".into()),
            Some("ghost") => Some("other_robot".into()),
            _ => None,
        }
    }

    async fn infer(
        &self,
        _: &str,
        _: &str,
        observation: &VlaJoints,
        _: &mut PolicyRun,
    ) -> Result<VlaInference> {
        Ok(VlaInference {
            actions: vec![VlaJoints {
                name: observation.name.clone(),
                position: vec![0.5],
            }],
            done: true,
        })
    }
}

struct Ros {
    events: broadcast::Sender<RosMessageEvent>,
    published: Mutex<Vec<String>>,
    franka_topics: bool,
}
impl RobotRosBLTrait for Ros {
    async fn register<T: RosMessageType>(&mut self) -> Result<()> {
        Ok(())
    }
    fn validate_monitor_topics(&self) -> Result<()> {
        Ok(())
    }
    fn status(&self) -> RosStatus {
        let topic = |name: &str, direction| Topic {
            name: name.into(),
            message_type: "sensor_msgs/msg/JointState".into(),
            direction,
            best_effort: false,
            transient_local: false,
        };
        let mut subscriptions = vec![topic("/yellowarm_sim/joint_states", Direction::Subscribe)];
        let mut publishers = vec![topic("/yellowarm_sim/joint_command", Direction::Publish)];
        if self.franka_topics {
            subscriptions.push(topic("/franka_sim/joint_states", Direction::Subscribe));
            publishers.push(topic("/franka_sim/joint_command", Direction::Publish));
        }
        RosStatus {
            running: true,
            subscriptions,
            publishers,
            traffic: vec![],
        }
    }
    fn subscribe_messages(&self) -> broadcast::Receiver<RosMessageEvent> {
        self.events.subscribe()
    }
    async fn publish(&self, topic: &str, _: &str, _: serde_json::Value) -> Result<()> {
        self.published.lock().unwrap().push(topic.into());
        Ok(())
    }
}

fn profile(id: &str) -> (VlaProfile, Duration) {
    (
        VlaProfile {
            key: profile_key(id, "v1"),
            id: id.into(),
            model: "act".into(),
            version: "v1".into(),
        },
        Duration::from_millis(1),
    )
}

fn options() -> VlaOptions {
    VlaOptions {
        extra_robots: parse_robots("franka_fr3=/franka_sim").unwrap(),
        ..Default::default()
    }
}

fn ros(franka_topics: bool) -> Arc<Ros> {
    Arc::new(Ros {
        events: broadcast::channel(16).0,
        published: Mutex::default(),
        franka_topics,
    })
}

/// Sends both robots' states, so a command that listened to the wrong one would still move.
fn pump(ros: &Arc<Ros>) -> tokio::task::JoinHandle<()> {
    let sender = ros.events.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(2)).await;
            for (topic, joint) in [
                ("/yellowarm_sim/joint_states", "yellowarm_joint1"),
                ("/franka_sim/joint_states", "fr3_joint1"),
            ] {
                let _ = sender.send(RosMessageEvent {
                    topic: topic.into(),
                    message_type: "sensor_msgs/msg/JointState".into(),
                    data: serde_json::json!({"name": [joint], "position": [0.0]}),
                });
            }
        }
    })
}

#[tokio::test]
async fn each_profile_drives_its_own_robot_topics() {
    let ros = ros(true);
    let bl = VlaBL::new(Arc::new(Engine), ros.clone(), options()).unwrap();
    let pump = pump(&ros);
    assert_eq!(bl.run("franka", "pick the box").await.unwrap(), 1);
    assert_eq!(bl.run("arm", "pick the box").await.unwrap(), 1);
    assert_eq!(
        bl.run("ghost", "pick the box")
            .await
            .unwrap_err()
            .downcast_ref(),
        Some(&VlaError::Unavailable)
    );
    pump.abort();
    assert_eq!(
        *ros.published.lock().unwrap(),
        ["/franka_sim/joint_command", "/yellowarm_sim/joint_command"]
    );
}

#[tokio::test]
async fn an_extra_robot_without_configured_topics_disables_commands() {
    // the robot-agent still starts (models can be managed), but no command runs until the topics are configured
    let bl = VlaBL::new(Arc::new(Engine), ros(false), options()).unwrap();
    assert_eq!(
        bl.run("arm", "pick the box")
            .await
            .unwrap_err()
            .downcast_ref(),
        Some(&VlaError::Unavailable)
    );
}
