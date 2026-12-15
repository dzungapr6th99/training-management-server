//! `/api/vla/bundles`: install, edit, enable/disable and delete VLA bundles.
//!
//! Upload is `multipart/form-data` with one `files` part per bundle file (the
//! manifest and every file it hashes, flat names) plus optional `displayName`,
//! `notes` and `isEnabled` text parts. A single `archive` part can replace
//! the file parts. Uploads and ZIP extraction stream to disk.
use crate::{HttpServer, http::check_origin};
use axum::{
    Json,
    extract::{Multipart, Path, State, multipart::MultipartError, rejection::JsonRejection},
    http::{HeaderMap, StatusCode},
};
use robot_common_lib::vla::VlaModelError;
use robot_crud_business::traits::VlaModelBLTrait;
use robot_db_objects::vla_model::{VlaModel, VlaModelPatch};
use serde_json::{Value, json};
use std::{
    fs,
    io::{self, Read},
    path::PathBuf,
    sync::Arc,
};
use tokio::io::AsyncWriteExt;

type HttpError = (StatusCode, Json<Value>);
const MAX_FILES: usize = 64;
const MAX_TEXT_BYTES: usize = 8 * 1024;
const STAGED_ARCHIVE: &str = ".bundle.zip";

fn error(status: StatusCode, message: &str) -> HttpError {
    (status, Json(json!({"message": message})))
}

fn too_large() -> HttpError {
    error(
        StatusCode::PAYLOAD_TOO_LARGE,
        "Bundle exceeds VLA_BUNDLE_MAX_BYTES",
    )
}

fn multipart_error(failure: MultipartError) -> HttpError {
    if failure.status() == StatusCode::PAYLOAD_TOO_LARGE {
        return too_large();
    }
    error(
        StatusCode::BAD_REQUEST,
        "Invalid or interrupted multipart upload",
    )
}

fn storage_error() -> HttpError {
    error(StatusCode::INSUFFICIENT_STORAGE, "Cannot write bundle file")
}

fn model_error(failure: anyhow::Error) -> HttpError {
    match failure.downcast_ref::<VlaModelError>() {
        Some(kind @ VlaModelError::NotFound) => error(StatusCode::NOT_FOUND, &kind.to_string()),
        Some(kind @ (VlaModelError::Conflict(_) | VlaModelError::InUse)) => {
            error(StatusCode::CONFLICT, &kind.to_string())
        }
        Some(kind @ VlaModelError::Invalid(_)) => error(StatusCode::BAD_REQUEST, &kind.to_string()),
        None => error(
            StatusCode::INTERNAL_SERVER_ERROR,
            "Cannot manage VLA models; see the agent log",
        ),
    }
}

/// Writes need an allowed Origin (browsers).
fn authorize(app: &HttpServer, headers: &HeaderMap) -> Result<(), HttpError> {
    check_origin(app, headers).map_err(|status| error(status, "Origin is not allowed"))
}

async fn blocking<T: Send + 'static>(
    task: impl FnOnce() -> anyhow::Result<T> + Send + 'static,
) -> Result<T, HttpError> {
    tokio::task::spawn_blocking(task)
        .await
        .map_err(|_| error(StatusCode::INTERNAL_SERVER_ERROR, "Model task failed"))?
        .map_err(model_error)
}

pub(crate) async fn list(
    State(app): State<Arc<HttpServer>>,
) -> Result<Json<Vec<VlaModel>>, HttpError> {
    let models = Arc::clone(&app.vla_models);
    blocking(move || models.list()).await.map(Json)
}

pub(crate) async fn get(
    State(app): State<Arc<HttpServer>>,
    Path(id): Path<i64>,
) -> Result<Json<VlaModel>, HttpError> {
    let models = Arc::clone(&app.vla_models);
    blocking(move || models.get(id)).await.map(Json)
}

pub(crate) async fn create(
    State(app): State<Arc<HttpServer>>,
    headers: HeaderMap,
    mut multipart: Multipart,
) -> Result<(StatusCode, Json<VlaModel>), HttpError> {
    authorize(&app, &headers)?;
    let models = Arc::clone(&app.vla_models);
    let staging = blocking(move || models.begin_upload()).await?;
    let received = receive(&app, &staging, &mut multipart).await;
    let models = Arc::clone(&app.vla_models);
    let result = match received {
        Ok((patch, archive)) => {
            let staged = staging.clone();
            let limit = app.max_bundle_bytes;
            tokio::task::spawn_blocking(move || {
                if archive {
                    extract_archive(&staged, limit)?;
                }
                models.install(&staged, patch).map_err(model_error)
            })
            .await
            .unwrap_or_else(|_| {
                Err(error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "Model task failed",
                ))
            })
        }
        Err(failure) => Err(failure),
    };
    // After a successful install the directory has moved and this is a no-op.
    let models = Arc::clone(&app.vla_models);
    let _ = tokio::task::spawn_blocking(move || models.discard(&staging)).await;
    result.map(|model| (StatusCode::CREATED, Json(model)))
}

async fn receive(
    app: &HttpServer,
    staging: &std::path::Path,
    multipart: &mut Multipart,
) -> Result<(VlaModelPatch, bool), HttpError> {
    let bad = |message: &str| error(StatusCode::BAD_REQUEST, message);
    let mut patch = VlaModelPatch::default();
    let mut files = 0usize;
    let mut archive = false;
    let mut total = 0u64;
    while let Some(mut field) = multipart.next_field().await.map_err(multipart_error)? {
        let name = field.name().unwrap_or_default().to_owned();
        if matches!(name.as_str(), "files" | "archive") {
            let filename = field
                .file_name()
                .ok_or_else(|| bad("Every bundle file needs a file name"))?;
            if archive || (name == "archive" && files != 0) {
                return Err(bad("Upload one ZIP or individual bundle files"));
            }
            let path: PathBuf = if name == "archive" {
                archive = true;
                staging.join(STAGED_ARCHIVE)
            } else {
                files += 1;
                if files > MAX_FILES {
                    return Err(bad("Too many bundle files"));
                }
                app.vla_models
                    .upload_path(staging, filename)
                    .map_err(model_error)?
            };
            let mut file = tokio::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .await
                .map_err(|_| bad("Duplicate or unwritable bundle file name"))?;
            while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
                total += chunk.len() as u64;
                if total > app.max_bundle_bytes {
                    return Err(too_large());
                }
                file.write_all(&chunk).await.map_err(|_| storage_error())?;
            }
            file.sync_all().await.map_err(|_| storage_error())?;
        } else {
            let mut value = Vec::new();
            while let Some(chunk) = field.chunk().await.map_err(multipart_error)? {
                value.extend_from_slice(&chunk);
                if value.len() > MAX_TEXT_BYTES {
                    return Err(bad("Text field is too long"));
                }
            }
            let value = String::from_utf8(value).map_err(|_| bad("Text fields must be UTF-8"))?;
            match name.as_str() {
                "displayName" => patch.display_name = Some(value),
                "notes" => patch.notes = Some(value),
                "isEnabled" => {
                    patch.is_enabled = Some(
                        value
                            .trim()
                            .parse()
                            .map_err(|_| bad("isEnabled must be true or false"))?,
                    )
                }
                _ => return Err(bad("Unknown upload field")),
            }
        }
    }
    if files == 0 && !archive {
        return Err(bad("Upload a ZIP or the individual bundle files"));
    }
    Ok((patch, archive))
}

fn extract_archive(staging: &std::path::Path, limit: u64) -> Result<(), HttpError> {
    let invalid = || error(StatusCode::BAD_REQUEST, "Invalid or unsupported bundle ZIP");
    let path = staging.join(STAGED_ARCHIVE);
    let file = fs::File::open(&path).map_err(|_| storage_error())?;
    let mut zip = zip::ZipArchive::new(io::BufReader::new(file)).map_err(|_| invalid())?;
    if zip.is_empty() || zip.len() > MAX_FILES {
        return Err(error(
            StatusCode::BAD_REQUEST,
            "Invalid number of ZIP entries",
        ));
    }
    let mut remaining = limit;
    let mut buffer = vec![0; 256 * 1024];
    for index in 0..zip.len() {
        let mut entry = zip.by_index(index).map_err(|_| invalid())?;
        let enclosed = entry.enclosed_name().ok_or_else(invalid)?;
        if entry.is_dir() {
            continue;
        }
        let filename = enclosed
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(invalid)?;
        if entry.is_symlink() || !robot_common_lib::model_manifest::file_name(filename) {
            return Err(invalid());
        }
        let expected = entry.size();
        if expected > remaining {
            return Err(too_large());
        }
        let mut output = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(staging.join(filename))
            .map_err(|failure| match failure.kind() {
                io::ErrorKind::AlreadyExists => invalid(),
                _ => storage_error(),
            })?;
        let mut written = 0;
        loop {
            let count = entry.read(&mut buffer).map_err(|_| invalid())?;
            if count == 0 {
                break;
            }
            written += count as u64;
            if written > expected {
                return Err(invalid());
            }
            io::Write::write_all(&mut output, &buffer[..count]).map_err(|_| storage_error())?;
        }
        if written != expected {
            return Err(invalid());
        }
        output.sync_all().map_err(|_| storage_error())?;
        remaining -= written;
    }
    drop(zip);
    fs::remove_file(path).map_err(|_| storage_error())
}

pub(crate) async fn update(
    State(app): State<Arc<HttpServer>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
    body: Result<Json<VlaModelPatch>, JsonRejection>,
) -> Result<Json<VlaModel>, HttpError> {
    authorize(&app, &headers)?;
    let Json(patch) = body.map_err(|_| error(StatusCode::BAD_REQUEST, "Invalid model update"))?;
    let models = Arc::clone(&app.vla_models);
    blocking(move || models.update(id, patch)).await.map(Json)
}

pub(crate) async fn delete(
    State(app): State<Arc<HttpServer>>,
    headers: HeaderMap,
    Path(id): Path<i64>,
) -> Result<Json<Value>, HttpError> {
    authorize(&app, &headers)?;
    let models = Arc::clone(&app.vla_models);
    blocking(move || models.delete(id))
        .await
        .map(|deleted| Json(json!({"deleted": deleted})))
}
