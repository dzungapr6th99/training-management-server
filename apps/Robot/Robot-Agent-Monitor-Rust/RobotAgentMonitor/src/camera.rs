use crate::{HttpServer, http::check_origin};
use anyhow::{Context, Result, ensure};
use axum::{
    Json,
    extract::{Path, State},
    http::{HeaderMap, StatusCode, header},
    response::IntoResponse,
};
use openh264::{
    OpenH264API,
    encoder::{Encoder, EncoderConfig, FrameRate, IntraFramePeriod, Profile},
    formats::{RgbSliceU8, YUVBuffer},
};
use robot_common_lib::operation_log;
use robot_ros_bridge::{
    frame_store::{Frame, FrameReceiver},
    rgb::resize_rgb,
    traits::FrameStoreTrait,
};
use serde::Serialize;
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::{Mutex, Semaphore, watch};
use uuid::Uuid;
use webrtc::{
    api::{
        API, APIBuilder,
        interceptor_registry::register_default_interceptors,
        media_engine::{MIME_TYPE_H264, MediaEngine},
        setting_engine::SettingEngine,
    },
    ice::udp_network::{EphemeralUDP, UDPNetwork},
    interceptor::registry::Registry,
    media::Sample,
    peer_connection::{
        RTCPeerConnection, configuration::RTCConfiguration,
        peer_connection_state::RTCPeerConnectionState,
        sdp::session_description::RTCSessionDescription,
    },
    rtp_transceiver::{
        rtp_codec::{RTCRtpCodecCapability, RTCRtpCodecParameters, RTPCodecType},
        rtp_sender::RTCRtpSender,
    },
    track::track_local::track_local_static_sample::TrackLocalStaticSample,
};

const FRAME_PERIOD: Duration = Duration::from_nanos(1_000_000_000 / 15);
const FRAME_MAX_AGE: Duration = Duration::from_secs(1);
const MAX_VIEWERS: usize = 4;
const WIDTH: u32 = 640;
const HEIGHT: u32 = 480;

pub struct Cameras {
    api: API,
    frames: Arc<dyn FrameStoreTrait>,
    topics: BTreeMap<String, String>,
    slots: Arc<Semaphore>,
    viewers: Mutex<HashMap<Uuid, watch::Sender<bool>>>,
}

#[derive(Serialize)]
pub(crate) struct CameraStatus {
    name: String,
    available: bool,
}

impl Cameras {
    pub fn new(frames: Arc<dyn FrameStoreTrait>, udp_range: &str) -> Result<Self> {
        let (lo, hi) = udp_range
            .split_once('-')
            .context("Expected WEBRTC_UDP_PORT_RANGE=MIN-MAX")?;
        let (lo, hi): (u16, u16) = (lo.parse()?, hi.parse()?);
        ensure!(lo > 0 && hi >= lo, "Invalid WebRTC UDP range");
        let mut settings = SettingEngine::default();
        settings.set_udp_network(UDPNetwork::Ephemeral(EphemeralUDP::new(lo, hi)?));
        settings.set_network_types(vec![webrtc::ice::network_type::NetworkType::Udp4]);
        let mut media = MediaEngine::default();
        media.register_codec(
            RTCRtpCodecParameters {
                capability: video_codec(),
                payload_type: 102,
                ..Default::default()
            },
            RTPCodecType::Video,
        )?;
        let interceptors = register_default_interceptors(Registry::new(), &mut media)?;
        let mut topics = BTreeMap::new();
        for topic in frames.topics() {
            let name = topic
                .strip_suffix("/image_raw")
                .unwrap_or(&topic)
                .rsplit('/')
                .next()
                .filter(|name| !name.is_empty())
                .context("Camera topic must have a name")?
                .to_owned();
            ensure!(
                topics.insert(name, topic).is_none(),
                "Duplicate camera name in ROS configuration"
            );
        }
        Ok(Self {
            api: APIBuilder::new()
                .with_media_engine(media)
                .with_setting_engine(settings)
                .with_interceptor_registry(interceptors)
                .build(),
            frames,
            topics,
            slots: Arc::new(Semaphore::new(MAX_VIEWERS)),
            viewers: Mutex::default(),
        })
    }
    fn reserve(
        &self,
        name: &str,
        sdp: String,
    ) -> Result<
        (
            FrameReceiver,
            RTCSessionDescription,
            tokio::sync::OwnedSemaphorePermit,
        ),
        StatusCode,
    > {
        let topic = self.topics.get(name).ok_or(StatusCode::NOT_FOUND)?;
        let offer = RTCSessionDescription::offer(sdp).map_err(|_| StatusCode::BAD_REQUEST)?;
        let slot = self
            .slots
            .clone()
            .try_acquire_owned()
            .map_err(|_| StatusCode::TOO_MANY_REQUESTS)?;
        let frames = self
            .frames
            .subscribe(topic)
            .map_err(|error| log_failure("subscribe camera", &error))?;
        Ok((frames, offer, slot))
    }
}

fn video_codec() -> RTCRtpCodecCapability {
    RTCRtpCodecCapability {
        mime_type: MIME_TYPE_H264.to_owned(),
        clock_rate: 90_000,
        sdp_fmtp_line: "level-asymmetry-allowed=1;packetization-mode=1;profile-level-id=42e01f"
            .into(),
        ..Default::default()
    }
}

pub(crate) async fn list(State(app): State<Arc<HttpServer>>) -> Json<Vec<CameraStatus>> {
    Json(
        app.cameras
            .topics
            .iter()
            .map(|(name, topic)| CameraStatus {
                name: name.clone(),
                available: app.cameras.frames.latest(topic, FRAME_MAX_AGE).is_some(),
            })
            .collect(),
    )
}

pub(crate) async fn whep(
    State(app): State<Arc<HttpServer>>,
    Path(name): Path<String>,
    headers: HeaderMap,
    sdp: String,
) -> Result<impl IntoResponse, StatusCode> {
    check_origin(&app, &headers)?;
    if headers
        .get(header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split(';').next())
        != Some("application/sdp")
    {
        return Err(StatusCode::UNSUPPORTED_MEDIA_TYPE);
    }
    let cameras = &app.cameras;
    let (frames, offer, slot) = cameras.reserve(&name, sdp)?;
    let peer = cameras
        .api
        .new_peer_connection(RTCConfiguration::default())
        .await
        .map_err(|error| log_failure("create peer", &error))?;
    let track = Arc::new(TrackLocalStaticSample::new(
        video_codec(),
        name,
        "camera".into(),
    ));
    let (states, mut state) = watch::channel(RTCPeerConnectionState::New);
    peer.on_peer_connection_state_change(Box::new(move |status| {
        states.send_replace(status);
        Box::pin(async {})
    }));
    let handshake = tokio::time::timeout(
        Duration::from_secs(5),
        negotiate(&peer, track.clone(), offer),
    )
    .await;
    let (answer, sender) = match handshake {
        Ok(Ok(negotiated)) => negotiated,
        Ok(Err(status)) => {
            close(&peer).await;
            return Err(status);
        }
        Err(_) => {
            close(&peer).await;
            return Err(StatusCode::GATEWAY_TIMEOUT);
        }
    };
    let id = Uuid::new_v4();
    let (stop, mut stopped) = watch::channel(false);
    cameras.viewers.lock().await.insert(id, stop);
    let cameras = Arc::clone(cameras);
    let mut shutdown = app.shutdown.clone();
    tokio::spawn(async move {
        let _slot = slot;
        operation_log::info(
            module_path!(),
            format_args!("Starting WebRTC camera stream"),
        );
        let stream = async {
            let connected = tokio::time::timeout(
                Duration::from_secs(12),
                state.wait_for(|value| {
                    matches!(
                        value,
                        RTCPeerConnectionState::Connected
                            | RTCPeerConnectionState::Failed
                            | RTCPeerConnectionState::Closed
                    )
                }),
            );
            let ready = *connected.await??;
            if ready != RTCPeerConnectionState::Connected {
                return Ok(());
            }
            tokio::select! {
                result = send_frames(frames, track) => result,
                _ = state.wait_for(|status| *status != RTCPeerConnectionState::Connected) => Ok(()),
                _ = async {
                    while sender.read_rtcp().await.is_ok() {}
                } => Ok(()),
            }
        };
        tokio::select! {
            _ = stopped.wait_for(|stop| *stop) => {},
            _ = shutdown.wait_for(|shutdown| *shutdown) => {},
            result = stream => if let Err(error) = result {
                let _ = log_failure("stream camera", &*error);
            },
        }
        close(&peer).await;
        cameras.viewers.lock().await.remove(&id);
    });

    Ok((
        StatusCode::CREATED,
        [
            (header::CONTENT_TYPE, "application/sdp".to_owned()),
            (header::LOCATION, format!("/api/camera/session/{id}")),
        ],
        answer,
    ))
}

async fn negotiate(
    peer: &RTCPeerConnection,
    track: Arc<TrackLocalStaticSample>,
    offer: RTCSessionDescription,
) -> Result<(String, Arc<RTCRtpSender>), StatusCode> {
    // Attach the track first so webrtc-rs matches it to the offer's recvonly
    // transceiver. A track added afterward gets a new, unanswered media section.
    let sender = peer
        .add_track(track)
        .await
        .map_err(|error| log_failure("add track", &error))?;
    peer.set_remote_description(offer)
        .await
        .map_err(|_| StatusCode::BAD_REQUEST)?;
    let mut gathering = peer.gathering_complete_promise().await;
    let answer = peer
        .create_answer(None)
        .await
        .map_err(|error| log_failure("create answer", &error))?;
    peer.set_local_description(answer)
        .await
        .map_err(|error| log_failure("set answer", &error))?;
    gathering.recv().await;
    let answer = peer
        .local_description()
        .await
        .ok_or(StatusCode::BAD_GATEWAY)?;
    Ok((answer.sdp, sender))
}

pub(crate) async fn stop(
    State(app): State<Arc<HttpServer>>,
    Path(id): Path<Uuid>,
    headers: HeaderMap,
) -> Result<StatusCode, StatusCode> {
    check_origin(&app, &headers)?;
    let stop = app
        .cameras
        .viewers
        .lock()
        .await
        .remove(&id)
        .ok_or(StatusCode::NOT_FOUND)?;
    stop.send_replace(true);
    Ok(StatusCode::NO_CONTENT)
}

async fn close(peer: &RTCPeerConnection) {
    if let Err(error) = peer.close().await {
        let _ = log_failure("close peer", &error);
    }
}

fn log_failure(operation: &str, error: &dyn std::fmt::Display) -> StatusCode {
    operation_log::error(module_path!(), format_args!("WebRTC {operation}: {error}"));
    StatusCode::BAD_GATEWAY
}

fn new_encoder() -> Result<Encoder> {
    let config = EncoderConfig::new()
        .max_frame_rate(FrameRate::from_hz(15.0))
        .intra_frame_period(IntraFramePeriod::from_num_frames(15))
        .profile(Profile::Baseline);
    Ok(Encoder::with_api_config(
        OpenH264API::from_source(),
        config,
    )?)
}

fn encode(encoder: &mut Encoder, frame: &Frame) -> Result<Vec<u8>> {
    let rgb = resize_rgb(&frame.0, WIDTH, HEIGHT)?;
    let pixels = RgbSliceU8::new(rgb.as_raw(), (WIDTH as usize, HEIGHT as usize));
    let yuv = YUVBuffer::from_rgb8_source(pixels);
    Ok(encoder.encode(&yuv)?.to_vec())
}

async fn send_frames(
    (mut frames, _subscription): FrameReceiver,
    track: Arc<TrackLocalStaticSample>,
) -> Result<()> {
    frames.mark_changed();
    let mut encoder = new_encoder()?;
    let mut last = Instant::now();
    let mut timer = tokio::time::interval(FRAME_PERIOD);
    timer.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        timer.tick().await;
        if !frames.has_changed()? {
            continue;
        }
        let frame = frames.borrow_and_update().clone();
        let Some(frame) = frame.filter(|frame| frame.1.elapsed() <= FRAME_MAX_AGE) else {
            continue;
        };
        let (returned, data) = tokio::task::spawn_blocking(move || {
            let data = encode(&mut encoder, &frame);
            (encoder, data)
        })
        .await?;
        encoder = returned;
        let data = data?;
        if !data.is_empty() {
            let now = Instant::now();
            track
                .write_sample(&Sample {
                    data: data.into(),
                    duration: now.duration_since(last).max(FRAME_PERIOD),
                    ..Default::default()
                })
                .await?;
            last = now;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_ros_bridge::messages::Image;

    #[test]
    fn reserves_only_known_cameras_with_valid_sdp_and_available_slots() {
        use robot_common_lib::ros::{Direction, Topic};
        use robot_ros_bridge::{RobotRos, frame_store::FrameStore};
        let store = FrameStore::new(
            Arc::new(RobotRos::default()),
            &[Topic {
                name: "/sim/camera1/image_raw".into(),
                message_type: FrameStore::MESSAGE_TYPE.into(),
                direction: Direction::Subscribe,
                best_effort: true,
                transient_local: false,
            }],
        )
        .unwrap();
        let cameras = Cameras::new(Arc::new(store), "50000-50063").unwrap();
        assert!(matches!(
            cameras.reserve("missing", "invalid".into()),
            Err(StatusCode::NOT_FOUND)
        ));
        assert!(matches!(
            cameras.reserve("camera1", "invalid".into()),
            Err(StatusCode::BAD_REQUEST)
        ));
        let offer = "v=0\r\no=- 1 1 IN IP4 127.0.0.1\r\ns=-\r\nt=0 0\r\n";
        let permits = (0..MAX_VIEWERS)
            .map(|_| cameras.reserve("camera1", offer.into()).unwrap().2)
            .collect::<Vec<_>>();
        assert!(matches!(
            cameras.reserve("camera1", offer.into()),
            Err(StatusCode::TOO_MANY_REQUESTS)
        ));
        drop(permits);
        assert!(cameras.reserve("camera1", offer.into()).is_ok());
    }

    #[tokio::test]
    async fn whep_answer_announces_the_camera_track_to_a_recvonly_peer() {
        use robot_ros_bridge::{RobotRos, frame_store::FrameStore};
        use webrtc::rtp_transceiver::{
            RTCRtpTransceiverInit, rtp_transceiver_direction::RTCRtpTransceiverDirection,
        };

        let store = FrameStore::new(Arc::new(RobotRos::default()), &[]).unwrap();
        let cameras = Cameras::new(Arc::new(store), "50000-50063").unwrap();
        let viewer = cameras
            .api
            .new_peer_connection(RTCConfiguration::default())
            .await
            .unwrap();
        viewer
            .add_transceiver_from_kind(
                RTPCodecType::Video,
                Some(RTCRtpTransceiverInit {
                    direction: RTCRtpTransceiverDirection::Recvonly,
                    send_encodings: Vec::new(),
                }),
            )
            .await
            .unwrap();
        let offer = viewer.create_offer(None).await.unwrap();
        let peer = cameras
            .api
            .new_peer_connection(RTCConfiguration::default())
            .await
            .unwrap();
        let track = Arc::new(TrackLocalStaticSample::new(
            video_codec(),
            "camera1".into(),
            "camera".into(),
        ));
        let (answer, _) =
            tokio::time::timeout(Duration::from_secs(5), negotiate(&peer, track, offer))
                .await
                .unwrap()
                .unwrap();
        assert!(answer.contains("a=sendonly"));
        assert!(answer.contains("msid:camera camera1"));
        assert!(answer.contains("a=ssrc:"));
        close(&peer).await;
        close(&viewer).await;
    }

    #[test]
    fn synthetic_rgb_frame_encodes_to_h264() {
        let image = Image {
            width: 2,
            height: 2,
            encoding: "rgb8".into(),
            step: 6,
            data: vec![127; 12],
            ..Default::default()
        };
        let bytes = encode(&mut new_encoder().unwrap(), &(image, Instant::now())).unwrap();
        let mut decoder = openh264::decoder::Decoder::new().unwrap();
        assert!(decoder.decode(&bytes).unwrap().is_some());
    }
}
