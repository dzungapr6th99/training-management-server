use crate::traits::{RobotRosBLTrait, VlaBLTrait, VlaRunGuardTrait};
use anyhow::{Result, ensure};
use robot_common_lib::vla::{VlaError, VlaJoints, VlaOptions, VlaProfile, VlaRobot};
use robot_inference::{
    PolicyRun,
    traits::{PolicyEngineTrait, PolicyRunTrait},
};
use robot_ros_bridge::{RosMessageEvent, messages::JointState};
use std::{
    collections::VecDeque,
    sync::{Arc, Mutex, atomic::Ordering},
    time::Duration,
};
use tokio::{
    sync::{broadcast, watch},
    time::Instant,
};

const JOINT_STATE: &str = "sensor_msgs/msg/JointState";
/// Commands sent ahead of the last one the robot reported as executed: bridges the network round trip.
const MAX_AHEAD: usize = 2;

/// A joint state, the actions executed before it and its stamp (sec, nanosec).
type Observation = (VlaJoints, Option<usize>, Option<(i32, u32)>);

/// Commands carry `{run}:{count}` in `header.frame_id`. A robot that supports pipelined inference
/// copies the frame id of the last command it executed into its joint states and appends `:cam`
/// to the states it publishes together with camera frames of the same stamp.
/// Returns the executed count and whether camera frames belong to the state.
fn echo(state: &serde_json::Value, run_id: &str) -> Option<(usize, bool)> {
    let frame_id = state.pointer("/header/frame_id")?.as_str()?;
    let rest = frame_id.strip_prefix(run_id)?.strip_prefix(':')?;
    let (count, camera) = match rest.strip_suffix(":cam") {
        Some(count) => (count, true),
        None => (rest, false),
    };
    Some((count.parse().ok()?, camera))
}

/// Profile key of the running command and the sender that cancels it.
type ActiveRun = Arc<Mutex<Option<(String, watch::Sender<bool>)>>>;

pub struct VlaBL<C, R> {
    engine: Arc<C>,
    ros: Arc<R>,
    options: VlaOptions,
    /// Set when the configured topics cannot carry VLA commands; runs are refused.
    configuration_error: Option<String>,
    active: ActiveRun,
}

// Releases exclusivity even if the HTTP request future is dropped.
struct VlaRunGuard(ActiveRun);
impl VlaRunGuardTrait for VlaRunGuard {
    fn finish(&mut self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
            .is_some()
    }
}
impl Drop for VlaRunGuard {
    fn drop(&mut self) {
        self.finish();
    }
}

impl<C: PolicyEngineTrait, R: RobotRosBLTrait> VlaBL<C, R> {
    pub fn new(engine: Arc<C>, ros: Arc<R>, options: VlaOptions) -> Result<Self> {
        robot_common_lib::logged_result!("new_vla_business", {
            ensure!(
                options.timeout_ms > 0
                    && options.timeout_ms < 750_000
                    && options.max_steps > 0
                    && (0.0..=4.0).contains(&options.smooth_steps),
                "Invalid VLA limits"
            );
            let configuration_error = Self::check_topics(&ros, &options)
                .err()
                .map(|error| format!("{error:#}"));
            if let Some(message) = &configuration_error {
                robot_common_lib::operation_log::error(
                    module_path!(),
                    format_args!("VLA commands are disabled: {message}"),
                );
            }
            Ok(Self {
                engine,
                ros,
                options,
                configuration_error,
                active: Arc::default(),
            })
        })
    }

    /// Every configured robot (the primary one and `VLA_EXTRA_ROBOTS`) must have its JointState topics.
    fn check_topics(ros: &R, options: &VlaOptions) -> Result<bool> {
        let status = ros.status();
        for robot in options.robots() {
            let namespace = robot.sim_namespace.strip_prefix('/').unwrap_or_default();
            let prefix = format!("{}/", robot.sim_namespace);
            ensure!(
                namespace.ends_with("_sim")
                    && namespace
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
                    && robot.command_topic.starts_with(&prefix)
                    && robot.state_topic.starts_with(&prefix),
                "VLA topics must be inside the configured simulation namespace"
            );
            ensure!(
                status
                    .publishers
                    .iter()
                    .any(|topic| topic.name == robot.command_topic
                        && topic.message_type == JOINT_STATE),
                "VLA command topic must be a configured JointState publisher"
            );
            ensure!(
                status
                    .subscriptions
                    .iter()
                    .any(|topic| topic.name == robot.state_topic
                        && topic.message_type == JOINT_STATE),
                "VLA state topic must be a configured JointState subscription"
            );
        }
        Ok(true)
    }

    /// Resolves a profile key, or a bare id to its newest ready version.
    fn resolve(&self, profile_id: &str) -> Option<(VlaProfile, Duration)> {
        let ready = self.engine.ready_profiles();
        ready
            .iter()
            .find(|(profile, _)| profile.key == profile_id)
            .or_else(|| {
                ready
                    .iter()
                    .filter(|(profile, _)| profile.id == profile_id)
                    .max_by(|a, b| a.0.version.cmp(&b.0.version))
            })
            .cloned()
    }

    /// Publishes actions at the control rate. When the robot echoes the commands it executed (see
    /// `echo`), the next chunk is inferred while the current one is still being executed, so the
    /// arm does not stop to think. Without echoes every chunk is followed by a blocking inference.
    async fn execute(
        &self,
        robot: &VlaRobot,
        profile_id: &str,
        task: &str,
        period: Duration,
        published: &mut u32,
    ) -> Result<u32> {
        let max_steps = self.options.max_steps;
        let mut run = PolicyRun::new(max_steps, period)
            .smoothed(self.options.smooth_steps, &self.options.smooth_joints);
        let cursor = run.cursor();
        let run_id = format!(
            "vla{:x}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_nanos()
        );
        // Actions the robot has executed, unknown until it echoes one of this run.
        let mut applied = None;
        let mut feedback = self.ros.subscribe_messages();
        let mut queue = VecDeque::<VlaJoints>::new();
        // Actions to take from the current chunk before a newer one should replace it.
        let mut budget = 0_usize;
        let mut lead = 0_usize;
        let mut done = false;
        let mut next = Instant::now();
        loop {
            // Start the next inference early enough to replace this chunk after `budget` actions.
            while !queue.is_empty() && (done || budget > applied.map_or(0, |_| lead)) {
                self.slot(
                    &robot.state_topic,
                    &run_id,
                    &mut feedback,
                    &mut applied,
                    *published,
                    next,
                )
                .await?;
                next = self
                    .publish(
                        &robot.command_topic,
                        &run_id,
                        &mut queue,
                        published,
                        period,
                        next,
                    )
                    .await?;
                cursor.store(*published as usize, Ordering::SeqCst);
                budget = budget.saturating_sub(1);
                if *published == max_steps || (done && queue.is_empty()) {
                    return Ok(*published);
                }
            }
            if done {
                return Ok(*published);
            }
            // Only an observation that says which action it follows can be used while moving.
            let pipelined = applied.is_some();
            if !pipelined || queue.is_empty() {
                // Keep one period after the last action before observing its result.
                tokio::time::sleep_until(next).await;
            }
            let started = (Instant::now(), *published);
            let work = async {
                // Require a new state for each inference cycle, rather than reusing
                // messages queued while the previous motion batch was executing.
                let mut messages = self.ros.subscribe_messages();
                let expected = pipelined.then_some(run_id.as_str());
                let (observation, executed, stamp) = tokio::time::timeout(
                    Duration::from_secs(5),
                    self.observation(&robot.state_topic, &mut messages, expected),
                )
                .await
                .map_err(|_| VlaError::Timeout)??;
                // Reaction time starts here: waiting for the observation is the robot's (or a lockstep
                // simulation's) pace, not this device's.
                let observed = Instant::now();
                let executed = executed.unwrap_or_else(|| cursor.load(Ordering::SeqCst));
                run.observed(executed, stamp.filter(|_| pipelined));
                let inference = self
                    .engine
                    .infer(profile_id, task, &observation, &mut run)
                    .await?;
                ensure!(
                    inference.done || !inference.actions.is_empty(),
                    VlaError::Unavailable
                );
                // Validate the complete batch before moving the robot.
                for action in &inference.actions {
                    action.validate().map_err(|_| VlaError::Unavailable)?;
                    ensure!(
                        action
                            .name
                            .iter()
                            .all(|name| observation.name.contains(name)),
                        VlaError::Unavailable
                    );
                }
                Ok::<_, anyhow::Error>((inference, run.replan_steps(), observed))
            };
            tokio::pin!(work);
            let mut starved = None;
            let (inference, replan, observed) = loop {
                if pipelined && queue.is_empty() && starved.is_none() {
                    starved = Some(next);
                }
                tokio::select! {
                    biased;
                    result = &mut work => break result?,
                    slot = self.slot(&robot.state_topic, &run_id, &mut feedback, &mut applied, *published, next),
                        if pipelined && !queue.is_empty() =>
                    {
                        slot?;
                        next = self
                            .publish(&robot.command_topic, &run_id, &mut queue, published, period, next)
                            .await?;
                        cursor.store(*published as usize, Ordering::SeqCst);
                        if *published == max_steps {
                            // The engine stays busy until this inference ends: finish it so
                            // that the next command does not fail.
                            let _ = (&mut work).await;
                            return Ok(*published);
                        }
                    }
                }
            };
            let think = started.0.elapsed();
            // Observation received → validated chunk ready to publish: the latency the deployment gate judges.
            let react = observed.elapsed();
            let moved = *published - started.1;
            let stall = if pipelined {
                starved.map_or(Duration::ZERO, |due: Instant| due.elapsed())
            } else {
                think
            };
            robot_common_lib::operation_log::info(
                module_path!(),
                format_args!(
                    "Action chunk profile={profile_id} pipelined={pipelined} think_ms={} react_ms={:.2} moved_steps={moved} stall_ms={}",
                    think.as_millis(),
                    react.as_secs_f64() * 1000.0,
                    stall.as_millis(),
                ),
            );
            lead = if pipelined {
                moved as usize + usize::from(starved.is_some())
            } else {
                (think.as_secs_f64() / period.as_secs_f64()).ceil() as usize
            };
            done = inference.done;
            queue = inference.actions.into();
            budget = replan.min(queue.len());
        }
    }

    /// Waits until the next command is due and, when the robot echoes commands, until it has at most
    /// `MAX_AHEAD` commands left to execute. A robot or simulation slower than `control_hz` then
    /// sets the pace instead of building a backlog.
    async fn slot(
        &self,
        state_topic: &str,
        run_id: &str,
        feedback: &mut broadcast::Receiver<RosMessageEvent>,
        applied: &mut Option<usize>,
        published: u32,
        due: Instant,
    ) -> Result<bool> {
        tokio::time::sleep_until(due).await;
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let event = match feedback.try_recv() {
                Ok(event) => event,
                Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
                Err(broadcast::error::TryRecvError::Closed) => {
                    return Err(VlaError::Unavailable.into());
                }
                Err(broadcast::error::TryRecvError::Empty) => {
                    if applied.is_none_or(|executed| published as usize <= executed + MAX_AHEAD) {
                        return Ok(true);
                    }
                    let received = tokio::time::timeout_at(deadline, feedback.recv())
                        .await
                        .map_err(|_| VlaError::Timeout)?;
                    match received {
                        Ok(event) => event,
                        Err(broadcast::error::RecvError::Lagged(_)) => continue,
                        Err(_) => return Err(VlaError::Unavailable.into()),
                    }
                }
            };
            if event.topic == state_topic
                && event.message_type == JOINT_STATE
                && let Some((executed, _)) = echo(&event.data, run_id)
            {
                *applied = Some(applied.map_or(executed, |last| last.max(executed)));
            }
        }
    }

    /// Publishes the next queued action and returns when the following one is due.
    async fn publish(
        &self,
        command_topic: &str,
        run_id: &str,
        queue: &mut VecDeque<VlaJoints>,
        published: &mut u32,
        period: Duration,
        due: Instant,
    ) -> Result<Instant> {
        let action = queue.pop_front().ok_or(VlaError::Unavailable)?;
        let mut command = JointState {
            name: action.name,
            position: action.position,
            ..Default::default()
        };
        command.header.frame_id = format!("{run_id}:{}", *published + 1);
        self.ros
            .publish(command_topic, JOINT_STATE, serde_json::to_value(command)?)
            .await
            .map_err(|_| VlaError::Unavailable)?;
        *published += 1;
        // Keep the cadence over small timer delays, but never catch up with a burst.
        let now = Instant::now();
        Ok(if now.saturating_duration_since(due) < period / 4 {
            due + period
        } else {
            now + period
        })
    }

    async fn observation(
        &self,
        state_topic: &str,
        messages: &mut broadcast::Receiver<RosMessageEvent>,
        // Only states that echo this run and come with camera frames.
        run_id: Option<&str>,
    ) -> Result<Observation> {
        let usable = |event: &RosMessageEvent| {
            event.topic == state_topic
                && event.message_type == JOINT_STATE
                && run_id.is_none_or(|id| echo(&event.data, id).is_some_and(|(_, camera)| camera))
        };
        loop {
            let mut event = match messages.recv().await {
                Ok(event) => event,
                Err(broadcast::error::RecvError::Lagged(_)) => continue,
                Err(_) => return Err(VlaError::Unavailable.into()),
            };
            if !usable(&event) {
                continue;
            }
            // Bounded draining keeps cancellation/deadline responsive even if
            // the producer continuously fills the broadcast channel.
            for _ in 0..256 {
                let newer = match messages.try_recv() {
                    Ok(newer) => newer,
                    Err(broadcast::error::TryRecvError::Lagged(_)) => continue,
                    Err(_) => break,
                };
                if usable(&newer) {
                    event = newer;
                }
            }
            let state = &event.data;
            let observation: VlaJoints = serde_json::from_value(serde_json::json!({
                "name": state.get("name"), "position": state.get("position")
            }))
            .map_err(|_| VlaError::Unavailable)?;
            observation.validate().map_err(|_| VlaError::Unavailable)?;
            let executed = run_id
                .and_then(|id| echo(state, id))
                .map(|(count, _)| count);
            let part = |name: &str| {
                state
                    .pointer(&format!("/header/stamp/{name}"))
                    .and_then(|value| value.as_i64())
            };
            let stamp = part("sec")
                .zip(part("nanosec"))
                .and_then(|(s, n)| Some((s.try_into().ok()?, n.try_into().ok()?)));
            return Ok((observation, executed, stamp));
        }
    }
}

impl<C: PolicyEngineTrait, R: RobotRosBLTrait> VlaBLTrait for VlaBL<C, R> {
    fn models(&self) -> Vec<VlaProfile> {
        let mut profiles: Vec<_> = self
            .engine
            .ready_profiles()
            .into_iter()
            .map(|(profile, _)| profile)
            .collect();
        profiles.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| b.version.cmp(&a.version)));
        profiles
    }

    fn running_profile(&self) -> Option<String> {
        self.active
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map(|(key, _)| key.clone())
    }

    async fn run(&self, profile_id: &str, task: &str) -> Result<u32> {
        robot_common_lib::logged_result!(async "run_vla", {
            ensure!(!task.trim().is_empty() && task.chars().count() <= 2048, VlaError::InvalidRequest);
            ensure!(self.configuration_error.is_none(), VlaError::Unavailable);
            let (profile, period) = self.resolve(profile_id).ok_or(VlaError::ProfileNotFound)?;
            let key = profile.key;
            // the robot this bundle drives (primary or one of VLA_EXTRA_ROBOTS): its topics carry the command
            let robot = self
                .options
                .robot(self.engine.profile_robot(&key).as_deref())
                .ok_or(VlaError::Unavailable)?;
            let mut cancelled = {
                let mut active = self.active.lock().unwrap_or_else(|e| e.into_inner());
                ensure!(active.is_none(), VlaError::Busy);
                ensure!(self.ros.status().running, VlaError::Unavailable);
                let (sender, receiver) = watch::channel(false);
                *active = Some((key.clone(), sender));
                receiver
            };
            let _guard = VlaRunGuard(Arc::clone(&self.active));
            robot_common_lib::operation_log::info(module_path!(), format_args!("Starting VLA command"));
            let mut published = 0;
            tokio::select! {
                biased;
                _ = cancelled.changed() => Ok(published),
                result = tokio::time::timeout(Duration::from_millis(self.options.timeout_ms),
                    self.execute(&robot, &key, task, period, &mut published)) => result.map_err(|_| VlaError::Timeout)?,
            }
        })
    }

    fn stop(&self) -> bool {
        let active = self.active.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, sender)) = active.as_ref() {
            sender.send_replace(true);
            true
        } else {
            false
        }
    }
}
