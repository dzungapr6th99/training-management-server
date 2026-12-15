//! Pipelined inference: the next action chunk is predicted while the robot executes the current one.
use anyhow::Result;
use robot_common_lib::{
    model_manifest::ModelManifest,
    ros::{Direction, Topic},
    vla::*,
};
use robot_crud_business::{
    robot_ros_bl::RosStatus,
    traits::{RobotRosBLTrait, VlaBLTrait},
    vla_bl::VlaBL,
};
use robot_inference::{
    PolicyRun,
    traits::{PolicyEngineTrait, PolicyRunTrait},
};
use robot_ros_bridge::{RosMessageEvent, RosMessageType};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::{sync::broadcast, time::Instant};

const PERIOD: Duration = Duration::from_millis(40);
const THINK: Duration = Duration::from_millis(600);
const SPEED: f64 = 0.002; // rad per step
const EXEC_STEPS: usize = 16;

/// Moves at a constant speed from the joint position it observes, with jitter (in steps).
struct Ramp(ModelManifest, f64);
impl PolicyEngineTrait for Ramp {
    fn ready_profiles(&self) -> Vec<(VlaProfile, Duration)> {
        vec![(
            VlaProfile {
                key: profile_key("arm", "v1"),
                id: "arm".into(),
                model: "groot".into(),
                version: "v1".into(),
            },
            PERIOD,
        )]
    }
    async fn infer(
        &self,
        _: &str,
        _: &str,
        observation: &VlaJoints,
        run: &mut PolicyRun,
    ) -> Result<VlaInference> {
        tokio::time::sleep(THINK).await;
        let chunk: Vec<f32> = (1..=self.0.chunk_size)
            .map(|step| {
                let jitter = if step % 2 == 0 { self.1 } else { -self.1 };
                (observation.position[0] + SPEED * (step as f64 + jitter)) as f32
            })
            .collect();
        run.actions(&self.0, observation, &chunk)
    }
}

#[derive(Default)]
struct Log {
    pending: VecDeque<(String, f64)>,
    backlog: usize,
    sent: Vec<(Instant, f64)>,
}
struct Ros {
    events: broadcast::Sender<RosMessageEvent>,
    log: Arc<Mutex<Log>>,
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
        RosStatus {
            running: true,
            subscriptions: vec![topic("/arm_sim/state", Direction::Subscribe)],
            publishers: vec![topic("/arm_sim/command", Direction::Publish)],
            traffic: vec![],
        }
    }
    fn subscribe_messages(&self) -> broadcast::Receiver<RosMessageEvent> {
        self.events.subscribe()
    }
    async fn publish(&self, _: &str, _: &str, data: serde_json::Value) -> Result<()> {
        let command: robot_ros_bridge::messages::JointState = serde_json::from_value(data)?;
        let mut log = self.log.lock().unwrap();
        log.pending
            .push_back((command.header.frame_id, command.position[0]));
        log.backlog = log.backlog.max(log.pending.len());
        log.sent.push((Instant::now(), command.position[0]));
        Ok(())
    }
}

struct Outcome {
    /// Longest pause between two commands, after the first chunk.
    pause: Duration,
    /// Largest difference from the ideal constant-speed motion, in steps.
    error: f64,
    backlog: usize,
    /// Largest velocity change between two commands, as a share of the commanded speed.
    jolt: f64,
}

/// `robot` is the time the robot needs for one command; it publishes cameras every `cameras` states.
async fn drive(robot: Duration, echo: bool, cameras: usize, steps: u32) -> Outcome {
    // The default `smooth_joints` does not match this name.
    drive_joint("joint", 0.0, robot, echo, cameras, steps).await
}

async fn drive_joint(
    joint: &'static str,
    jitter: f64,
    robot: Duration,
    echo: bool,
    cameras: usize,
    steps: u32,
) -> Outcome {
    let manifest: ModelManifest = serde_json::from_value(serde_json::json!({
        "schema": 3, "control_hz": 25, "id": "arm", "version": "v1", "family": "groot",
        "robot_id": "arm", "uses_task": true, "state_dim": 1, "action_dim": 1, "chunk_size": 40,
        "exec_steps": EXEC_STEPS, "denoise_steps": 4, "cameras": [],
        "joint_map": {"state": [joint], "action": [joint]},
        "joint_limits": {joint: [-10, 10]}, "joint_velocity_limits": {joint: 2},
        "normalization": {"state": {"mean": [0], "std": [1]}, "action": {"mean": [0], "std": [1]}},
        "graphs": {}, "sha256": {}
    }))
    .unwrap();
    let log = Arc::new(Mutex::new(Log::default()));
    let ros = Arc::new(Ros {
        events: broadcast::channel(64).0,
        log: log.clone(),
    });
    let sender = ros.events.clone();
    let world = log.clone();
    let body = tokio::spawn(async move {
        let (mut position, mut executed, mut tick) = (0.0, String::new(), 0_usize);
        loop {
            let command = world.lock().unwrap().pending.pop_front();
            if let Some((frame_id, target)) = command {
                (executed, position) = (frame_id, target);
            }
            let settled = world.lock().unwrap().pending.is_empty();
            let frame_id = match (echo && !executed.is_empty(), tick.is_multiple_of(cameras)) {
                (true, true) => format!("{executed}:cam"),
                (true, false) => executed.clone(),
                _ => String::new(),
            };
            if echo || settled {
                let _ = sender.send(RosMessageEvent {
                    topic: "/arm_sim/state".into(),
                    message_type: "sensor_msgs/msg/JointState".into(),
                    data: serde_json::json!({"header": {"frame_id": frame_id},
                        "name": [joint], "position": [position]}),
                });
            }
            tick += 1;
            tokio::time::sleep(robot).await;
        }
    });
    let bl = VlaBL::new(
        Arc::new(Ramp(manifest, jitter)),
        ros,
        VlaOptions {
            sim_namespace: "/arm_sim".into(),
            command_topic: "/arm_sim/command".into(),
            state_topic: "/arm_sim/state".into(),
            max_steps: steps,
            timeout_ms: 600_000,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(bl.run("arm", "move").await.unwrap(), steps);
    body.abort();
    let log = log.lock().unwrap();
    assert_eq!(log.sent.len(), steps as usize);
    let gaps = log.sent.windows(2).map(|w| w[1].0 - w[0].0);
    let late = &log.sent[EXEC_STEPS..];
    Outcome {
        pause: gaps.max().unwrap(),
        error: log
            .sent
            .iter()
            .enumerate()
            .map(|(i, (_, position))| (position / SPEED - (i + 1) as f64).abs())
            .fold(0.0, f64::max),
        backlog: log.backlog,
        jolt: late
            .windows(3)
            .map(|w| (w[2].1 - 2.0 * w[1].1 + w[0].1).abs() / SPEED)
            .fold(0.0, f64::max),
    }
}

#[tokio::test(start_paused = true)]
async fn robot_keeps_moving_while_the_policy_thinks() {
    let run = drive(PERIOD, true, 3, 200).await;
    assert!(run.pause <= 2 * PERIOD, "paused {:?}", run.pause);
    // Rows that passed during inference are dropped: the motion neither jumps back nor ahead.
    assert!(run.error < 0.01, "off by {} steps", run.error);
    assert!(run.jolt < 0.01, "jolt {}", run.jolt);
}

#[tokio::test(start_paused = true)]
async fn a_slow_robot_sets_the_pace_without_backlog_or_pause() {
    let robot = Duration::from_millis(150);
    let run = drive(robot, true, 3, 200).await;
    assert!(run.pause <= 2 * robot, "paused {:?}", run.pause);
    assert!(run.backlog <= 6, "backlog {}", run.backlog);
    assert!(run.error < 0.01, "off by {} steps", run.error);
    assert!(run.jolt < 0.01, "jolt {}", run.jolt);
}

#[tokio::test(start_paused = true)]
async fn without_echo_the_robot_still_waits_for_every_chunk() {
    let run = drive(PERIOD, false, 1, 64).await;
    assert!(run.pause >= THINK, "paused {:?}", run.pause);
    assert!(run.error < 0.01, "off by {} steps", run.error);
}

#[tokio::test(start_paused = true)]
async fn inference_longer_than_the_chunk_pauses_but_stays_aligned() {
    // Cameras every 60 states: the observation wait exhausts the 40-step chunk.
    let run = drive(PERIOD, true, 60, 200).await;
    assert!(run.pause > THINK, "paused {:?}", run.pause);
    assert!(run.error < 0.01, "off by {} steps", run.error);
}

#[tokio::test(start_paused = true)]
async fn smoothing_keeps_a_constant_velocity_exact() {
    let run = drive_joint("arm_yellowarm_joint1", 0.0, PERIOD, true, 3, 200).await;
    assert!(run.error < 0.01, "off by {} steps", run.error);
    assert!(run.jolt < 0.01, "jolt {}", run.jolt);
}

#[tokio::test(start_paused = true)]
async fn smoothing_removes_jitter_from_arm_joints_only() {
    let finger = drive_joint("index_mcp", 0.5, PERIOD, true, 3, 200).await;
    let arm = drive_joint("arm_yellowarm_joint1", 0.5, PERIOD, true, 3, 200).await;
    println!("jolt finger {} arm {}", finger.jolt, arm.jolt);
    assert!(finger.jolt > 1.0, "jolt {}", finger.jolt);
    assert!(
        arm.jolt < 0.25 * finger.jolt,
        "jolt {} of {}",
        arm.jolt,
        finger.jolt
    );
}
