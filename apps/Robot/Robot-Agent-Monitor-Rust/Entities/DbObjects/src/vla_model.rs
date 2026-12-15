use serde::{Deserialize, Serialize};

/// One installed VLA bundle (table `vla_models`). `profile_id` + `version` is unique
/// and names the files under `{VLA_MODELS_DIR}/{profile_id}/{version}`.
/// `key`, `status`, `error` and `training_steps` are filled by the business layer.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default, rename_all = "camelCase")]
pub struct VlaModel {
    pub id: i64,
    pub key: String,
    pub profile_id: String,
    pub version: String,
    pub family: String,
    pub robot_id: String,
    pub display_name: Option<String>,
    pub notes: Option<String>,
    pub is_enabled: bool,
    pub size_bytes: i64,
    pub training_steps: Option<u64>,
    /// `upload` for bundles added through the API, `disk` for bundles found at startup.
    pub source: String,
    pub created_at: String,
    pub updated_at: String,
    pub status: String,
    pub error: Option<String>,
}

/// Editable fields; a missing field keeps its value. An empty string clears a text field.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct VlaModelPatch {
    pub display_name: Option<String>,
    pub notes: Option<String>,
    pub is_enabled: Option<bool>,
}
