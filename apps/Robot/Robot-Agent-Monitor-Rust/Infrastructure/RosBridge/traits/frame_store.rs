use crate::frame_store::{Frame, FrameReceiver};
use crate::messages::Image;
use anyhow::Result;
use std::{sync::Arc, time::Duration};

pub trait FrameStoreTrait: Send + Sync {
    fn topics(&self) -> Vec<String>;
    fn subscribe(&self, topic: &str) -> Result<FrameReceiver>;
    fn update(&self, topic: &str, image: Image) -> Result<()>;
    fn latest(&self, topic: &str, max_age: Duration) -> Option<Arc<Frame>>;
}
