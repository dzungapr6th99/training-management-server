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
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering},
    },
    time::Duration,
};
use tokio::sync::{Notify, broadcast};

/// Serves one ready profile, `arm@v1`, and delegates inference.
struct Ready<E>(E, Duration);
impl<E: PolicyEngineTrait> PolicyEngineTrait for Ready<E> {
    fn ready_profiles(&self) -> Vec<(VlaProfile, Duration)> {
        vec![(
            VlaProfile {
                key: profile_key("arm", "v1"),
                id: "arm".into(),
                model: "smolvla".into(),
                version: "v1".into(),
            },
            self.1,
        )]
    }
    async fn infer(
        &self,
        profile: &str,
        task: &str,
        observation: &VlaJoints,
        run: &mut PolicyRun,
    ) -> Result<VlaInference> {
        assert_eq!(profile, "arm@v1");
        self.0.infer(profile, task, observation, run).await
    }
}

struct Client {
    pending: bool,
    invalid: bool,
    entered: Arc<Notify>,
}
impl PolicyEngineTrait for Client {
    async fn infer(
        &self,
        _: &str,
        _: &str,
        observation: &VlaJoints,
        _: &mut PolicyRun,
    ) -> Result<VlaInference> {
        self.entered.notify_one();
        if self.pending {
            return std::future::pending().await;
        }
        Ok(VlaInference {
            actions: (0..4)
                .map(|_| VlaJoints {
                    name: if self.invalid {
                        vec!["wrong_joint".into()]
                    } else {
                        observation.name.clone()
                    },
                    position: vec![0.25],
                })
                .collect(),
            done: true,
        })
    }
}
struct Ros {
    events: broadcast::Sender<RosMessageEvent>,
    count: AtomicU32,
    moved: Notify,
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
            subscriptions: vec![topic("/yellowarm_sim/state", Direction::Subscribe)],
            publishers: vec![topic("/yellowarm_sim/command", Direction::Publish)],
            traffic: vec![],
        }
    }
    fn subscribe_messages(&self) -> broadcast::Receiver<RosMessageEvent> {
        self.events.subscribe()
    }
    async fn publish(&self, topic: &str, kind: &str, data: serde_json::Value) -> Result<()> {
        assert_eq!(topic, "/yellowarm_sim/command");
        assert_eq!(kind, "sensor_msgs/msg/JointState");
        assert!(data.get("header").is_some());
        let command: robot_ros_bridge::messages::JointState = serde_json::from_value(data)?;
        assert_eq!(command.name, ["joint"]);
        assert_eq!(command.position, [0.25]);
        assert!(command.velocity.is_empty());
        assert!(command.effort.is_empty());
        self.count.fetch_add(1, Ordering::SeqCst);
        self.moved.notify_one();
        Ok(())
    }
}
type Fixture = (
    Arc<VlaBL<Ready<Client>, Ros>>,
    Arc<Ros>,
    Arc<Notify>,
    tokio::task::JoinHandle<()>,
);

fn fixture(pending: bool, invalid: bool, max_steps: u32, timeout_ms: u64) -> Fixture {
    let ros = Arc::new(Ros {
        events: broadcast::channel(16).0,
        count: AtomicU32::new(0),
        moved: Notify::new(),
    });
    let entered = Arc::new(Notify::new());
    let bl = Arc::new(
        VlaBL::new(
            Arc::new(Ready(
                Client {
                    pending,
                    invalid,
                    entered: entered.clone(),
                },
                Duration::from_millis(20),
            )),
            ros.clone(),
            VlaOptions {
                command_topic: "/yellowarm_sim/command".into(),
                state_topic: "/yellowarm_sim/state".into(),
                max_steps,
                timeout_ms,

                ..Default::default()
            },
        )
        .unwrap(),
    );
    let sender = ros.events.clone();
    let pump = tokio::spawn(async move {
        loop {
            tokio::time::sleep(Duration::from_millis(2)).await;
            let _ = sender.send(RosMessageEvent {
                topic: "/yellowarm_sim/state".into(),
                message_type: "sensor_msgs/msg/JointState".into(),
                data: serde_json::json!({"name":["joint"],"position":[0.0]}),
            });
        }
    });
    (bl, ros, entered, pump)
}

#[tokio::test]
async fn invalid_requests_and_unknown_profiles_do_not_move() {
    let (bl, ros, _, pump) = fixture(false, false, 10, 1000);
    assert_eq!(
        bl.run("missing", "move").await.unwrap_err().downcast_ref(),
        Some(&VlaError::ProfileNotFound)
    );
    for task in [" ".to_owned(), "x".repeat(2049)] {
        assert_eq!(
            bl.run("arm", &task).await.unwrap_err().downcast_ref(),
            Some(&VlaError::InvalidRequest)
        );
    }
    assert_eq!(ros.count.load(Ordering::SeqCst), 0);
    assert!(!bl.stop());
    pump.abort();
}
#[tokio::test]
async fn selects_profiles_by_key_and_reports_the_running_one() {
    let (bl, ros, entered, pump) = fixture(true, false, 10, 1000);
    assert_eq!(bl.models()[0].key, "arm@v1");
    assert_eq!(
        bl.run("arm@v2", "move").await.unwrap_err().downcast_ref(),
        Some(&VlaError::ProfileNotFound)
    );
    assert_eq!(bl.running_profile(), None);
    let worker = bl.clone();
    let run = tokio::spawn(async move { worker.run("arm@v1", "move").await });
    entered.notified().await;
    assert_eq!(bl.running_profile().as_deref(), Some("arm@v1"));
    assert!(bl.stop());
    assert_eq!(run.await.unwrap().unwrap(), 0);
    assert_eq!(bl.running_profile(), None);
    assert_eq!(ros.count.load(Ordering::SeqCst), 0);
    pump.abort();
}

#[tokio::test]
async fn misconfigured_topics_refuse_commands_without_failing_startup() {
    let (_, ros, _, pump) = fixture(false, false, 10, 1000);
    let bl = VlaBL::new(
        Arc::new(Ready(FinalActionClient, Duration::from_millis(1))),
        ros.clone(),
        VlaOptions {
            command_topic: "/yellowarm_sim/not_configured".into(),
            state_topic: "/yellowarm_sim/state".into(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        bl.run("arm", "move").await.unwrap_err().downcast_ref(),
        Some(&VlaError::Unavailable)
    );
    assert_eq!(ros.count.load(Ordering::SeqCst), 0);
    pump.abort();
}

#[tokio::test]
async fn done_returns_actual_published_steps() {
    let (bl, ros, _, pump) = fixture(false, false, 10, 1000);
    assert_eq!(bl.run("arm", "move").await.unwrap(), 4);
    assert_eq!(ros.count.load(Ordering::SeqCst), 4);
    assert!(!bl.stop());
    pump.abort();
}

struct FinalActionClient;
impl PolicyEngineTrait for FinalActionClient {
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
                position: vec![0.25],
            }],
            done: true,
        })
    }
}

#[tokio::test]
async fn final_action_returns_success_without_waiting_past_deadline() {
    let (_, ros, _, pump) = fixture(false, false, 10, 1000);
    let bl = VlaBL::new(
        Arc::new(Ready(FinalActionClient, Duration::from_millis(1000))),
        ros.clone(),
        VlaOptions {
            command_topic: "/yellowarm_sim/command".into(),
            state_topic: "/yellowarm_sim/state".into(),
            max_steps: 10,
            timeout_ms: 500,

            ..Default::default()
        },
    )
    .unwrap();
    let result = bl.run("arm", "move").await;
    pump.abort();
    assert_eq!(ros.count.load(Ordering::SeqCst), 1);
    assert_eq!(result.unwrap(), 1);
    assert!(!bl.stop());
}
#[tokio::test]
async fn caps_publishing_at_max_steps() {
    let (bl, ros, _, pump) = fixture(false, false, 2, 1000);
    assert_eq!(bl.run("arm", "move").await.unwrap(), 2);
    assert_eq!(ros.count.load(Ordering::SeqCst), 2);
    pump.abort();
}

struct RepeatClient(Arc<AtomicU32>);
impl PolicyEngineTrait for RepeatClient {
    async fn infer(
        &self,
        _: &str,
        _: &str,
        observation: &VlaJoints,
        _: &mut PolicyRun,
    ) -> Result<VlaInference> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(VlaInference {
            actions: vec![VlaJoints {
                name: observation.name.clone(),
                position: vec![0.25],
            }],
            done: false,
        })
    }
}

#[tokio::test]
async fn unfinished_inference_batches_repeat_until_total_step_limit() {
    let (_, ros, _, pump) = fixture(false, false, 10, 1000);
    let calls = Arc::new(AtomicU32::new(0));
    let bl = VlaBL::new(
        Arc::new(Ready(RepeatClient(calls.clone()), Duration::from_millis(1))),
        ros.clone(),
        VlaOptions {
            command_topic: "/yellowarm_sim/command".into(),
            state_topic: "/yellowarm_sim/state".into(),
            max_steps: 3,
            timeout_ms: 1000,

            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(bl.run("arm", "move").await.unwrap(), 3);
    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(ros.count.load(Ordering::SeqCst), 3);
    assert!(!bl.stop());
    pump.abort();
}
#[tokio::test]
async fn busy_and_stop_cancel_pending_inference() {
    let (bl, ros, entered, pump) = fixture(true, false, 10, 1000);
    let worker = bl.clone();
    let run = tokio::spawn(async move { worker.run("arm", "move").await });
    entered.notified().await;
    assert_eq!(
        bl.run("arm", "move again")
            .await
            .unwrap_err()
            .downcast_ref(),
        Some(&VlaError::Busy)
    );
    assert!(bl.stop());
    assert_eq!(
        tokio::time::timeout(Duration::from_millis(100), run)
            .await
            .unwrap()
            .unwrap()
            .unwrap(),
        0
    );
    assert_eq!(ros.count.load(Ordering::SeqCst), 0);
    assert!(!bl.stop());
    pump.abort();
}
#[tokio::test]
async fn stop_prevents_further_steps_and_releases_run() {
    let (bl, ros, _, pump) = fixture(false, false, 10, 1000);
    let worker = bl.clone();
    let run = tokio::spawn(async move { worker.run("arm", "move").await });
    ros.moved.notified().await;
    assert!(bl.stop());
    assert_eq!(run.await.unwrap().unwrap(), 1);
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(ros.count.load(Ordering::SeqCst), 1);
    assert_eq!(bl.run("arm", "again").await.unwrap(), 4);
    pump.abort();
}
#[tokio::test]
async fn rejects_unknown_action_joint_before_publishing() {
    let (bl, ros, _, pump) = fixture(false, true, 10, 1000);
    assert_eq!(
        bl.run("arm", "move").await.unwrap_err().downcast_ref(),
        Some(&VlaError::Unavailable)
    );
    assert_eq!(ros.count.load(Ordering::SeqCst), 0);
    pump.abort();
}
#[tokio::test]
async fn deadline_and_dropped_request_release_exclusivity() {
    let (bl, _, entered, pump) = fixture(true, false, 10, 50);
    assert_eq!(
        bl.run("arm", "move").await.unwrap_err().downcast_ref(),
        Some(&VlaError::Timeout)
    );
    assert!(!bl.stop());
    entered.notified().await; // Consume the first run's inference notification.
    let worker = bl.clone();
    let run = tokio::spawn(async move { worker.run("arm", "move").await });
    entered.notified().await;
    run.abort();
    let _ = run.await;
    assert!(!bl.stop());
    pump.abort();
}
