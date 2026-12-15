use anyhow::{Context, Result, ensure};
use robot_agent::HttpServer;
use robot_common_lib::urdf_storage::UrdfStorage;
use robot_crud_business::traits::{RobotRosBLTrait, RobotRosConfigurationTrait};
use robot_crud_business::{
    robot_ros_bl::RobotRosBL, robot_ros_configuration::RobotRosConfiguration, *,
};
use robot_data_access::{
    db_management::DbManagement, robot_ros_configuration_da::RobotRosConfigurationDA, *,
};
use robot_ros_bridge::RobotRos;
use std::{env, net::SocketAddr, sync::Arc};
use tokio::sync::watch;

pub struct StartupApp {
    pub address: SocketAddr,
    pub http_server: HttpServer,
    pub shutdown: watch::Sender<bool>,
}

impl StartupApp {
    pub async fn init_services() -> Result<Self> {
        let address: SocketAddr = setting("AGENT_LISTEN", "127.0.0.1:8080").parse()?;
        ensure!(
            address.ip().is_loopback(),
            "Run the agent behind a TLS reverse proxy on loopback"
        );
        let database = setting("ROBOT_AGENT_DATABASE", "data/robot-agent.db");
        let db_management = Arc::new(DbManagement(database.clone().into()));
        let crud = Arc::new(CrudServices {
            robot_profiles: Arc::new(RobotProfileBL::new(Arc::new(RobotProfileDA::new(
                Arc::clone(&db_management),
            )))),
            joint_interfaces: Arc::new(JointInterfaceBL::new(Arc::new(JointInterfaceDA::new(
                Arc::clone(&db_management),
            )))),
            sensors: Arc::new(SensorBL::new(Arc::new(SensorDA::new(Arc::clone(
                &db_management,
            ))))),
            sensor_streams: Arc::new(SensorStreamBL::new(Arc::new(SensorStreamDA::new(
                Arc::clone(&db_management),
            )))),
            joint_groups: Arc::new(JointGroupBL::new(Arc::new(JointGroupDA::new(Arc::clone(
                &db_management,
            ))))),
            joint_group_members: Arc::new(JointGroupMemberBL::new(Arc::new(
                JointGroupMemberDA::new(Arc::clone(&db_management)),
            ))),
            pose_presets: Arc::new(PosePresetBL::new(Arc::new(PosePresetDA::new(Arc::clone(
                &db_management,
            ))))),
            pose_preset_joints: Arc::new(PosePresetJointBL::new(Arc::new(PosePresetJointDA::new(
                Arc::clone(&db_management),
            )))),
            episodes: Arc::new(EpisodeBL::new(Arc::new(EpisodeDA::new(Arc::clone(
                &db_management,
            ))))),
            episode_annotations: Arc::new(EpisodeAnnotationBL::new(Arc::new(
                EpisodeAnnotationDA::new(Arc::clone(&db_management)),
            ))),
            robot_configurations: Arc::new(RobotConfigurationBL {
                data_access: Arc::new(RobotConfigurationDA::new(Arc::clone(&db_management))),
                max_urdf_bytes: setting("URDF_MAX_BYTES", "10485760").parse()?,
                urdf_storage: UrdfStorage(setting("URDF_DATA_ROOT", "data").into()),
            }),
        });
        let repository = RobotRosConfiguration(Arc::new(RobotRosConfigurationDA(Arc::clone(
            &db_management,
        ))));
        let configuration_id = env::var("ROBOT_CONFIGURATION_ID").ok();
        let topics_file = env::var("ROS_TOPICS_FILE").ok();
        let mut topics = match &configuration_id {
            Some(id) => repository.get_topics(id.parse()?)?,
            None if topics_file.is_none() => robot_common_lib::ros::default_topics(),
            None => Vec::new(),
        };
        if let Some(path) = topics_file {
            let contents = std::fs::read_to_string(&path)
                .with_context(|| format!("Cannot read ROS_TOPICS_FILE: {path}"))?;
            let deployment: robot_common_lib::ros::RosTopicConfiguration =
                serde_json::from_str(&contents).context("Invalid ROS topic configuration")?;
            topics.extend(deployment.into_topics()?);
        }
        let (camera_topics, topics): (Vec<_>, Vec<_>) =
            RobotRosConfiguration::merge_topics(topics)?
                .into_iter()
                .partition(|topic| {
                    topic.message_type == robot_ros_bridge::frame_store::FrameStore::MESSAGE_TYPE
                });
        let ros = Arc::new(if setting("ROS_ENABLED", "false").parse::<bool>()? {
            RobotRos::start(
                setting("ROS_DOMAIN_ID", "0").parse()?,
                &setting("ROS_NAMESPACE", "/"),
            )?
        } else {
            RobotRos::default()
        });
        let frames: Arc<dyn robot_ros_bridge::traits::FrameStoreTrait> = Arc::new(
            robot_ros_bridge::frame_store::FrameStore::new(Arc::clone(&ros), &camera_topics)?,
        );
        let mut ros_monitor = RobotRosBL::new(Arc::clone(&ros), topics);
        ros_monitor
            .register::<robot_ros_bridge::messages::DiagnosticArray>()
            .await?;
        ros_monitor
            .register::<robot_ros_bridge::messages::DiagnosticStatus>()
            .await?;
        ros_monitor
            .register::<robot_ros_bridge::messages::JointState>()
            .await?;
        ros_monitor
            .register::<robot_ros_bridge::messages::Odometry>()
            .await?;
        ros_monitor
            .register::<robot_ros_bridge::messages::TFMessage>()
            .await?;
        ros_monitor
            .register::<robot_ros_bridge::messages::Clock>()
            .await?;
        ros_monitor.validate_monitor_topics()?;
        let ros_monitor = Arc::new(ros_monitor);
        let options = robot_common_lib::vla::VlaOptions {
            timeout_ms: setting("VLA_TIMEOUT_MS", "600000").parse()?,
            robot_id: setting("VLA_ROBOT_ID", "yellowarm_orca_dual"),
            sim_namespace: setting("VLA_SIM_NAMESPACE", "/yellowarm_sim"),
            command_topic: setting("VLA_COMMAND_TOPIC", "/yellowarm_sim/joint_command"),
            state_topic: setting("VLA_STATE_TOPIC", "/yellowarm_sim/joint_states"),
            max_steps: setting("VLA_MAX_STEPS", "1000").parse()?,
            smooth_steps: setting("VLA_SMOOTH_STEPS", "1.5").parse()?,
            smooth_joints: setting("VLA_SMOOTH_JOINTS", "yellowarm_joint"),
            // e.g. `franka_fr3=/franka_sim`: more robots in their own namespaces (topics `<ns>/joint_command|states`)
            extra_robots: robot_common_lib::vla::parse_robots(&setting("VLA_EXTRA_ROBOTS", ""))?,
        };
        let vla_robot_ids = options
            .robots()
            .iter()
            .map(|robot| robot.robot_id.clone())
            .collect();
        // the model-management store records the primary robot (extra robots' bundles are listed under it too)
        let primary_robot_id = options.robot_id.clone();
        let engine = Arc::new(robot_inference::OnnxPolicy::new(
            Arc::clone(&frames),
            robot_common_lib::vla::BundleTarget {
                robot_id: options.robot_id.clone(),
                namespace: options.sim_namespace.clone(),
                step_override_ms: env::var("VLA_STEP_PERIOD_MS")
                    .ok()
                    .map(|value| value.parse())
                    .transpose()?,
                extra_robots: options.extra_robots.clone(),
            },
        ));
        let vla = Arc::new(vla_bl::VlaBL::new(
            Arc::clone(&engine),
            Arc::clone(&ros_monitor),
            options,
        )?);
        let vla_models = Arc::new(vla_model_bl::VlaModelBL::new(
            Arc::new(VlaModelDA(Arc::clone(&db_management))),
            engine,
            Arc::clone(&vla),
            robot_common_lib::model_storage::ModelStorage(
                setting("VLA_MODELS_DIR", "models").into(),
            ),
            primary_robot_id,
        ));
        {
            use robot_crud_business::traits::VlaModelBLTrait;
            let models = Arc::clone(&vla_models);
            let loading = tokio::task::spawn_blocking(move || models.sync()).await??;
            eprintln!("VLA models loading at startup: {loading}");
        }
        let max_bundle_bytes: u64 = setting("VLA_BUNDLE_MAX_BYTES", "17179869184").parse()?;
        ensure!(
            max_bundle_bytes > 0,
            "VLA_BUNDLE_MAX_BYTES must be positive"
        );
        for topic in &ros_monitor.status().subscriptions {
            eprintln!(
                "ROS subscribe configured: {} [{}]",
                topic.name, topic.message_type
            );
        }

        let origins = setting("REALTIME_ALLOWED_ORIGINS", "")
            .split(',')
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
            .collect();

        let (shutdown, shutdown_rx) = watch::channel(false);
        let cameras = Arc::new(robot_agent::camera::Cameras::new(
            frames,
            &setting("WEBRTC_UDP_PORT_RANGE", "50000-50063"),
        )?);
        let http_server = HttpServer {
            crud,
            ros: ros_monitor,
            vla,
            vla_models,
            cameras,
            vla_robot_ids,
            max_bundle_bytes,
            origins,
            shutdown: shutdown_rx,
        };
        Ok(Self {
            address,
            http_server,
            shutdown,
        })
    }
}

fn setting(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_owned())
}
