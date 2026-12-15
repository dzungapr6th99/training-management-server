use robot_crud_business::traits::{CrudServicesTrait, RobotRosBLTrait};
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, MatchedPath, Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::Response,
    routing::{get, post},
};
use robot_crud_business::{
    CrudServices,
    robot_ros_bl::{RobotRosBL, RosStatus},
};
use serde::Deserialize;

pub type Vla = robot_crud_business::vla_bl::VlaBL<robot_inference::OnnxPolicy, RobotRosBL>;
pub type VlaModels = robot_crud_business::vla_model_bl::VlaModelBL<
    robot_data_access::VlaModelDA,
    robot_inference::OnnxPolicy,
    Vla,
>;

pub struct HttpServer {
    pub crud: Arc<CrudServices>,
    pub ros: Arc<RobotRosBL>,
    pub vla: Arc<Vla>,
    pub vla_models: Arc<VlaModels>,
    pub cameras: Arc<crate::camera::Cameras>,
    /// Primary robot first, then `VLA_EXTRA_ROBOTS`.
    pub vla_robot_ids: Vec<String>,
    /// Upper bound for the files of one uploaded bundle (`VLA_BUNDLE_MAX_BYTES`).
    pub max_bundle_bytes: u64,
    pub origins: Vec<String>,
    pub shutdown: tokio::sync::watch::Receiver<bool>,
}

impl HttpServer {
    pub fn router(self) -> Router {
        let max = self.crud.max_urdf_bytes().saturating_add(64 * 1024);
        let bundle_limit = usize::try_from(self.max_bundle_bytes)
            .unwrap_or(usize::MAX)
            .saturating_add(1024 * 1024);
        let cors = tower_http::cors::CorsLayer::new()
            .allow_origin(
                self.origins
                    .iter()
                    .filter(|origin| origin.as_str() != "*")
                    .filter_map(|origin| origin.parse().ok())
                    .collect::<Vec<_>>(),
            )
            .allow_credentials(true)
            .expose_headers([axum::http::header::LOCATION])
            .allow_methods([
                axum::http::Method::GET,
                axum::http::Method::POST,
                axum::http::Method::PUT,
                axum::http::Method::DELETE,
            ])
            .allow_headers([
                axum::http::header::AUTHORIZATION,
                axum::http::header::CONTENT_TYPE,
                axum::http::HeaderName::from_static("x-requested-with"),
                axum::http::HeaderName::from_static("userid"),
            ]);
        Router::new()
            .route(
                "/api/v1/{resource}/create",
                post(crate::crud::create).layer(DefaultBodyLimit::max(max)),
            )
            .route(
                "/api/v1/{resource}/update",
                axum::routing::put(crate::crud::update),
            )
            .route(
                "/api/v1/{resource}/delete",
                axum::routing::delete(crate::crud::delete),
            )
            .route("/api/v1/{resource}/query", get(crate::crud::query))
            .route("/api/v1/{resource}/list", get(crate::monitor::list))
            .route("/api/health", get(crate::monitor::health))
            .route(
                "/api/v1/robot-configurations/{id}/manifest",
                get(crate::monitor::manifest),
            )
            .route(
                "/api/v1/robot-configurations/{id}/assets/{*path}",
                get(crate::monitor::asset),
            )
            .route("/api/ros/status", get(ros_status))
            .route("/api/ros/ws", get(crate::ros_socket::upgrade))
            .route("/api/ros/publish", post(ros_publish))
            .route("/api/vla/target", get(vla_target))
            .route("/api/vla/models", get(crate::vla::models))
            .route("/api/vla/commands", post(crate::vla::command))
            .route("/api/vla/stop", post(crate::vla::stop))
            .route(
                "/api/vla/bundles",
                get(crate::vla_models::list)
                    .post(crate::vla_models::create)
                    .layer(DefaultBodyLimit::max(bundle_limit)),
            )
            .route(
                "/api/vla/bundles/{id}",
                get(crate::vla_models::get)
                    .put(crate::vla_models::update)
                    .delete(crate::vla_models::delete),
            )
            .route("/api/camera", get(crate::camera::list))
            .route("/api/camera/{name}/whep", post(crate::camera::whep))
            .route(
                "/api/camera/session/{id}",
                axum::routing::delete(crate::camera::stop),
            )
            .layer(DefaultBodyLimit::max(64 * 1024))
            .layer(cors)
            .layer(middleware::from_fn(log_incoming_request))
            .with_state(Arc::new(self))
    }
}

async fn log_incoming_request(request: Request, next: Next) -> Response {
    let route = request
        .extensions()
        .get::<MatchedPath>()
        .map_or("<unmatched>", MatchedPath::as_str);
    robot_common_lib::operation_log::info(
        module_path!(),
        format_args!("Receiving HTTP {} {route}", request.method()),
    );
    next.run(request).await
}

async fn ros_status(State(app): State<Arc<HttpServer>>) -> Json<RosStatus> {
    Json(app.ros.status())
}

#[derive(Deserialize)]
pub(crate) struct PublishRequest {
    topic: String,
    #[serde(rename = "messageType")]
    message_type: String,
    data: serde_json::Value,
}

async fn ros_publish(
    State(app): State<Arc<HttpServer>>,
    headers: HeaderMap,
    Json(request): Json<PublishRequest>,
) -> Result<StatusCode, StatusCode> {
    check_origin(&app, &headers)?;
    publish(&app, request).await
}

pub(crate) fn check_origin(app: &HttpServer, headers: &HeaderMap) -> Result<(), StatusCode> {
    let mut origins = headers.get_all("origin").iter();
    let Some(origin) = origins.next() else {
        return Ok(());
    };
    if origins.next().is_some() {
        return Err(StatusCode::FORBIDDEN);
    }
    let origin = origin.to_str().map_err(|_| StatusCode::FORBIDDEN)?;
    let same_origin = headers
        .get("host")
        .and_then(|host| host.to_str().ok())
        .is_some_and(|host| origin == format!("https://{host}"));
    if !same_origin && !app.origins.iter().any(|allowed| allowed == origin) {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok(())
}

pub(crate) async fn publish(
    app: &HttpServer,
    request: PublishRequest,
) -> Result<StatusCode, StatusCode> {
    if !app.ros.status().running {
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }
    app.ros
        .publish(&request.topic, &request.message_type, request.data)
        .await
        .map_err(|error| {
            eprintln!("ROS publish failed: {error}");
            StatusCode::BAD_GATEWAY
        })?;
    Ok(StatusCode::NO_CONTENT)
}

async fn vla_target(State(app): State<Arc<HttpServer>>) -> Json<serde_json::Value> {
    // `robotId` stays the primary robot for existing clients; `robotIds` lists every robot this process serves.
    Json(serde_json::json!({
        "robotId": app.vla_robot_ids.first(),
        "robotIds": app.vla_robot_ids,
        "bundleMaxBytes": app.max_bundle_bytes,
    }))
}
