use crate::{RobotRos, messages::Image, traits::FrameStoreTrait};
use anyhow::{Context, Result};
use robot_common_lib::ros::{Direction, Topic};
#[cfg(feature = "ros2")]
use std::sync::{Mutex, Weak};
use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::watch;

pub type Frame = (Image, Instant);
type FrameSender = watch::Sender<Option<Arc<Frame>>>;
/// The second value keeps the shared DDS subscription alive while this receiver is in use.
pub type FrameReceiver = (watch::Receiver<Option<Arc<Frame>>>, Arc<dyn Send + Sync>);
#[cfg(feature = "ros2")]
type Stream = (FrameSender, crate::Subscription<Image>);
#[cfg(feature = "ros2")]
type Streams = Mutex<BTreeMap<String, Weak<Stream>>>;

pub struct FrameStore {
    frames: BTreeMap<String, FrameSender>,
    #[cfg(feature = "ros2")]
    topics: BTreeMap<String, Topic>,
    #[cfg(feature = "ros2")]
    streams: Streams,
    #[cfg(feature = "ros2")]
    ros: Arc<RobotRos>,
}

impl FrameStore {
    pub const MESSAGE_TYPE: &str = "sensor_msgs/msg/Image";

    pub fn new(ros: Arc<RobotRos>, topics: &[Topic]) -> Result<Self> {
        robot_common_lib::logged_result!("start_frame_store", {
            #[cfg(not(feature = "ros2"))]
            let _ = ros;
            let mut store = Self {
                frames: BTreeMap::new(),
                #[cfg(feature = "ros2")]
                topics: BTreeMap::new(),
                #[cfg(feature = "ros2")]
                streams: Mutex::default(),
                #[cfg(feature = "ros2")]
                ros,
            };
            for topic in topics {
                anyhow::ensure!(
                    topic.message_type == Self::MESSAGE_TYPE
                        && topic.direction == Direction::Subscribe,
                    "Expected an Image subscription"
                );
                let (sender, _) = watch::channel(None);
                #[cfg(feature = "ros2")]
                store.topics.insert(topic.name.clone(), topic.clone());
                store.frames.insert(topic.name.clone(), sender);
            }
            Ok(store)
        })
    }
}

impl FrameStoreTrait for FrameStore {
    fn topics(&self) -> Vec<String> {
        self.frames.keys().cloned().collect()
    }

    fn subscribe(&self, topic: &str) -> Result<FrameReceiver> {
        let configured = self.frames.get(topic).context("Unknown camera topic")?;
        #[cfg(feature = "ros2")]
        {
            use crate::traits::RobotRosTrait;
            if self.ros.running() {
                let mut streams = self
                    .streams
                    .lock()
                    .map_err(|_| anyhow::anyhow!("Camera stream lock poisoned"))?;
                if let Some(stream) = streams.get(topic).and_then(Weak::upgrade) {
                    return Ok((stream.0.subscribe(), stream));
                }
                let options = &self.topics[topic];
                let (sender, receiver) = watch::channel(None);
                let slot = sender.clone();
                let name = topic.to_owned();
                let subscription = self.ros.subscriber::<Image>(
                    topic,
                    RobotRos::qos(options.best_effort, 1, options.transient_local),
                    move |image| {
                        let _ = robot_common_lib::logged_result!("receive_image", {
                            receive(&slot, image).with_context(|| format!("Camera {name}"))
                        });
                    },
                )?;
                let stream = Arc::new((sender, subscription));
                streams.insert(topic.into(), Arc::downgrade(&stream));
                return Ok((receiver, stream));
            }
        }
        Ok((configured.subscribe(), Arc::new(())))
    }

    fn latest(&self, topic: &str, max_age: Duration) -> Option<Arc<Frame>> {
        #[cfg(feature = "ros2")]
        if let Some(stream) = self.streams.lock().ok()?.get(topic).and_then(Weak::upgrade) {
            let frame = stream.0.borrow().clone()?;
            return (frame.1.elapsed() <= max_age).then_some(frame);
        }
        let frame = self.frames.get(topic)?.borrow().clone()?;
        (frame.1.elapsed() <= max_age).then_some(frame)
    }

    fn update(&self, topic: &str, image: Image) -> Result<()> {
        robot_common_lib::logged_result!("update_frame", {
            receive(
                self.frames.get(topic).context("Unknown camera topic")?,
                image,
            )
        })
    }
}

fn receive(slot: &FrameSender, image: Image) -> Result<()> {
    use crate::RosMessageType;
    image.validate().map_err(anyhow::Error::msg)?;
    slot.send_replace(Some(Arc::new((image, Instant::now()))));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn rejects_invalid_images_and_stale_frames() {
        let topic = Topic {
            name: "/camera".into(),
            message_type: FrameStore::MESSAGE_TYPE.into(),
            direction: Direction::Subscribe,
            best_effort: true,
            transient_local: false,
        };
        let store = FrameStore::new(Arc::new(RobotRos::default()), &[topic]).unwrap();
        let image = Image {
            width: 2,
            height: 1,
            encoding: "bgr8".into(),
            step: 8,
            data: vec![0; 8],
            ..Image::default()
        };
        store.update("/camera", image.clone()).unwrap();
        assert!(store.latest("/camera", Duration::from_secs(1)).is_some());
        assert!(store.latest("/camera", Duration::ZERO).is_none());
        assert!(
            store
                .update(
                    "/camera",
                    Image {
                        step: 5,
                        ..image.clone()
                    }
                )
                .is_err()
        );
        assert!(
            store
                .update("/camera", Image { height: 2, ..image })
                .is_err()
        );
    }
}
