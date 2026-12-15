use crate::traits::PolicyRunTrait;
use anyhow::{Context, Result, ensure};
use robot_common_lib::{
    model_manifest::ModelManifest,
    vla::{VlaInference, VlaJoints},
};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};

/// Position, velocity and unlimited target of one commanded joint in the motion limiter.
type Limiter = BTreeMap<String, (f64, f64, Option<f64>)>;

/// Owned by one command. Stop or timeout discards its history.
pub struct PolicyRun {
    #[cfg(feature = "onnx")]
    pub(crate) camera_receivers: Option<Vec<robot_ros_bridge::frame_store::FrameReceiver>>,
    #[cfg(feature = "onnx")]
    pub(crate) stamp: Option<(i32, u32)>,
    max_steps: usize,
    dt: f64,
    cursor: Arc<AtomicUsize>,
    /// Actions executed when the current observation was taken.
    observed: usize,
    replan: usize,
    /// Cursor at which the last batch started, and its rows before crossfade and limits.
    start: usize,
    rows: Vec<Vec<f64>>,
    /// The same rows after the crossfade, and the last of those published before the current batch.
    blended: Vec<Vec<f64>>,
    history: Vec<Vec<f64>>,
    smooth_steps: f64,
    smooth_joints: String,
    /// Limiter state before the last batch, then after each of its actions. A newer batch may replace
    /// the last one before it is used up and continues from the action that was really published.
    states: Vec<Limiter>,
}

impl PolicyRun {
    pub fn new(max_steps: u32, period: std::time::Duration) -> Self {
        Self {
            #[cfg(feature = "onnx")]
            camera_receivers: None,
            #[cfg(feature = "onnx")]
            stamp: None,
            max_steps: max_steps as usize,
            dt: period.as_secs_f64(),
            cursor: Arc::default(),
            observed: 0,
            replan: usize::MAX,
            start: 0,
            rows: Vec::new(),
            blended: Vec::new(),
            history: Vec::new(),
            smooth_steps: 0.0,
            smooth_joints: String::new(),
            states: Vec::new(),
        }
    }

    /// Smooths GR00T action channels whose name contains `joints` over about `steps` control steps.
    pub fn smoothed(mut self, steps: f64, joints: &str) -> Self {
        self.smooth_steps = steps;
        self.smooth_joints = joints.into();
        self
    }
}

/// Gaussian filter of one channel that uses later rows too, so it does not delay the motion. The
/// window is symmetric and shrinks at both ends: a constant velocity passes unchanged.
fn smooth(history: &[Vec<f64>], chunk: &mut [Vec<f64>], channel: usize, sigma: f64) {
    let values: Vec<f64> = history
        .iter()
        .chain(chunk.iter())
        .map(|row| row[channel])
        .collect();
    for (i, row) in chunk.iter_mut().enumerate() {
        let at = history.len() + i;
        let radius = at
            .min(values.len() - 1 - at)
            .min((3.0 * sigma).ceil() as usize);
        let (mut sum, mut total) = (values[at], 1.0);
        for k in 1..=radius {
            let weight = (-0.5 * (k as f64 / sigma).powi(2)).exp();
            sum += weight * (values[at - k] + values[at + k]);
            total += 2.0 * weight;
        }
        row[channel] = sum / total;
    }
}

impl PolicyRunTrait for PolicyRun {
    fn cursor(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.cursor)
    }

    fn observed(&mut self, applied: usize, _stamp: Option<(i32, u32)>) -> bool {
        self.observed = applied;
        #[cfg(feature = "onnx")]
        {
            self.stamp = _stamp;
        }
        true
    }

    fn replan_steps(&self) -> usize {
        self.replan
    }

    fn actions(
        &mut self,
        manifest: &ModelManifest,
        observation: &VlaJoints,
        predicted: &[f32],
    ) -> Result<VlaInference> {
        robot_common_lib::logged_result!("process_action_chunk", {
            ensure!(
                predicted.len() == manifest.chunk_size * manifest.action_dim,
                "Invalid action chunk size"
            );
            let stats = &manifest.normalization.action;
            let mut chunk: Vec<Vec<_>> = predicted
                .chunks_exact(manifest.action_dim)
                .map(|row| {
                    row.iter()
                        .zip(stats.mean.iter().zip(&stats.std))
                        .map(|(&value, (&mean, &std))| f64::from(value) * std + mean)
                        .collect()
                })
                .collect();
            ensure!(
                chunk.iter().flatten().all(|v| v.is_finite()),
                "Nonfinite policy output"
            );

            // Row 0 belongs to the action right after the observation: drop the rows whose time
            // passed while the policy was thinking.
            let now = self.cursor.load(Ordering::SeqCst);
            let stale = now
                .saturating_sub(self.observed)
                .min(manifest.chunk_size - 1);
            chunk.drain(..stale);
            let remaining = self.max_steps.saturating_sub(now);
            chunk.truncate(remaining);
            let consumed = now - self.start;
            let tail = self.rows.get(consumed..).unwrap_or_default();
            let blend = chunk.len().min(tail.len()).min(manifest.exec_steps).min(8);
            let published = consumed.min(self.blended.len());
            self.history.extend(self.blended.drain(..published));
            let keep = (3.0 * self.smooth_steps).ceil() as usize;
            self.history
                .drain(..self.history.len().saturating_sub(keep));
            if self.smooth_steps > 0.0 && manifest.family == "groot" {
                for (channel, name) in manifest.joint_map.action.iter().enumerate() {
                    if name.contains(&self.smooth_joints) {
                        smooth(&self.history, &mut chunk, channel, self.smooth_steps);
                    }
                }
            }
            let rows = chunk.clone();
            for (i, (row, old)) in chunk.iter_mut().zip(tail).take(blend).enumerate() {
                let weight = (i + 1) as f64 / (blend + 1) as f64;
                for (value, old) in row.iter_mut().zip(old) {
                    *value = *value * weight + old * (1.0 - weight);
                }
            }

            let blended = chunk.clone();
            let last = consumed.min(self.states.len().saturating_sub(1));
            let mut limiter = self.states.get(last).cloned().unwrap_or_default();
            if limiter.is_empty() {
                for (name, &value) in observation.name.iter().zip(&observation.position) {
                    if manifest.joint_limits.contains_key(name) {
                        limiter.insert(name.clone(), (value, 0.0, None));
                    }
                }
            }
            ensure!(
                limiter.len() == manifest.joint_limits.len(),
                "Missing commanded joints in observation"
            );
            let mut actions = Vec::with_capacity(chunk.len());
            let mut states = vec![limiter.clone()];
            for row in chunk {
                let mut targets = BTreeMap::new();
                for (channel, value) in manifest.joint_map.action.iter().zip(row) {
                    if let Some(grasp) = manifest.synergies.get(channel) {
                        let g = value.clamp(0.0, 1.0);
                        let a = (g / 0.5).min(1.0);
                        let b = ((g - 0.5) / 0.5).max(0.0);
                        for (joint, &[open, pre, closed]) in &grasp.poses {
                            targets.insert(
                                joint.clone(),
                                open + a * (pre - open) + b * (closed - pre),
                            );
                        }
                    } else {
                        targets.insert(channel.clone(), value);
                    }
                }
                let mut action = VlaJoints {
                    name: Vec::with_capacity(targets.len()),
                    position: Vec::with_capacity(targets.len()),
                };
                for (joint, target) in targets {
                    let [lo, hi] = manifest.joint_limits[&joint];
                    let vmax = manifest.joint_velocity_limits[&joint];
                    let (q, v, previous) = limiter
                        .get_mut(&joint)
                        .context("Missing controlled joint")?;
                    let target = target.clamp(lo, hi);
                    let amax = 6.0 * vmax;
                    let ff = previous
                        .replace(target)
                        .map_or(0.0, |last| (target - last) / self.dt);
                    let error = target - *q;
                    let cap = (2.0 * amax * error.abs()).sqrt();
                    let desired = (ff + (error / self.dt - ff).clamp(-cap, cap)).clamp(-vmax, vmax);
                    let speed = *v + (desired - *v).clamp(-amax * self.dt, amax * self.dt);
                    let lower = lo.max(*q - vmax * self.dt);
                    let upper = hi.min(*q + vmax * self.dt);
                    ensure!(lower <= upper, "Joint {joint} is outside reachable limits");
                    let next = (*q + speed * self.dt).clamp(lower, upper);
                    *v = (next - *q) / self.dt;
                    *q = next;
                    action.name.push(joint);
                    action.position.push(next);
                }
                actions.push(action);
                states.push(limiter.clone());
            }
            self.rows = rows;
            self.blended = blended;
            self.states = states;
            self.start = now;
            self.replan = manifest.exec_steps;
            Ok(VlaInference {
                // The run ends inside this batch, with no newer batch due before that.
                done: actions.len() == remaining && remaining <= manifest.exec_steps,
                actions,
            })
        })
    }
}

#[cfg(feature = "onnx")]
pub(crate) fn state(manifest: &ModelManifest, observation: &VlaJoints) -> Result<Vec<f32>> {
    let observed: BTreeMap<_, _> = observation.name.iter().zip(&observation.position).collect();
    let read = |joint: &String| {
        observed
            .get(joint)
            .copied()
            .copied()
            .with_context(|| format!("Missing observed joint {joint}"))
    };
    let stats = &manifest.normalization.state;
    manifest
        .joint_map
        .state
        .iter()
        .zip(stats.mean.iter().zip(&stats.std))
        .map(|(channel, (&mean, &std))| {
            let value = if let Some(grasp) = manifest.synergies.get(channel) {
                let mut flexion = 0.0;
                for (joint, &[lo, hi]) in &grasp.fingers {
                    flexion += (read(joint)? - lo) / (hi - lo);
                }
                flexion /= grasp.fingers.len() as f64;
                let (joint, [lo, hi]) = &grasp.thumb;
                if flexion > 0.02 {
                    (0.5 + 0.5 * flexion).clamp(0.0, 1.0)
                } else {
                    (0.5 * (read(joint)? - lo) / (hi - lo)).clamp(0.0, 0.5)
                }
            } else {
                read(channel)?
            };
            let normalized = ((value - mean) / std) as f32;
            ensure!(normalized.is_finite(), "Invalid normalized state");
            Ok(normalized)
        })
        .collect()
}
