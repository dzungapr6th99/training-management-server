use anyhow::{Context, Result};
use robot_common_lib::{
    model_storage::ModelStorage,
    vla::{VlaInference, VlaJoints, VlaModelError, VlaModelState, VlaProfile, profile_key},
};
use robot_crud_business::{
    traits::{VlaBLTrait, VlaModelBLTrait},
    vla_model_bl::VlaModelBL,
};
use robot_data_access::{VlaModelDA, db_management::DbManagement};
use robot_db_objects::vla_model::VlaModelPatch;
use robot_inference::{PolicyRun, traits::PolicyEngineTrait};
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::Duration,
};

/// Reads `{"id","version","family"}` manifests; `"family":"bad"` fails validation.
#[derive(Default)]
struct Engine {
    loaded: Mutex<BTreeMap<String, PathBuf>>,
}
impl PolicyEngineTrait for Engine {
    fn inspect(&self, dir: &Path) -> Result<(VlaProfile, Duration)> {
        let manifest: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.join("manifest.json"))?)?;
        let field = |name: &str| {
            manifest[name]
                .as_str()
                .context("missing")
                .map(str::to_owned)
        };
        let (id, version, model) = (field("id")?, field("version")?, field("family")?);
        anyhow::ensure!(model != "bad", "Unsupported model family");
        Ok((
            VlaProfile {
                key: profile_key(&id, &version),
                id,
                model,
                version,
            },
            Duration::from_millis(40),
        ))
    }
    fn load(&self, dir: &Path) -> Result<VlaProfile> {
        let (profile, _) = self.inspect(dir)?;
        self.loaded
            .lock()
            .unwrap()
            .insert(profile.key.clone(), dir.to_path_buf());
        Ok(profile)
    }
    fn unload(&self, key: &str) -> bool {
        self.loaded.lock().unwrap().remove(key).is_some()
    }
    fn state(&self, key: &str) -> Option<VlaModelState> {
        self.loaded
            .lock()
            .unwrap()
            .contains_key(key)
            .then_some(VlaModelState::Ready)
    }
    async fn infer(
        &self,
        _: &str,
        _: &str,
        _: &VlaJoints,
        _: &mut PolicyRun,
    ) -> Result<VlaInference> {
        unreachable!()
    }
}

#[derive(Default)]
struct Commands(Mutex<Option<String>>);
impl VlaBLTrait for Commands {
    fn models(&self) -> Vec<VlaProfile> {
        Vec::new()
    }
    async fn run(&self, _: &str, _: &str) -> Result<u32> {
        Ok(0)
    }
    fn stop(&self) -> bool {
        false
    }
    fn running_profile(&self) -> Option<String> {
        self.0.lock().unwrap().clone()
    }
}

struct Fixture {
    root: PathBuf,
    engine: Arc<Engine>,
    commands: Arc<Commands>,
    bl: VlaModelBL<VlaModelDA, Engine, Commands>,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn fixture(label: &str) -> Fixture {
    let root = std::env::temp_dir().join(format!("vla-models-{label}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(root.join("models")).unwrap();
    let database = root.join("agent.db");
    fs::File::create(&database).unwrap();
    let engine = Arc::new(Engine::default());
    let commands = Arc::new(Commands::default());
    let bl = VlaModelBL::new(
        Arc::new(VlaModelDA(Arc::new(DbManagement(database)))),
        Arc::clone(&engine),
        Arc::clone(&commands),
        ModelStorage(root.join("models")),
        "arm_robot".into(),
    );
    Fixture {
        root,
        engine,
        commands,
        bl,
    }
}

fn manifest(id: &str, version: &str, family: &str) -> String {
    format!(r#"{{"id":"{id}","version":"{version}","family":"{family}"}}"#)
}

fn upload(f: &Fixture, id: &str, version: &str, family: &str) -> PathBuf {
    let staging = f.bl.begin_upload().unwrap();
    fs::write(
        f.bl.upload_path(&staging, "manifest.json").unwrap(),
        manifest(id, version, family),
    )
    .unwrap();
    staging
}

fn kind(error: anyhow::Error) -> VlaModelError {
    error.downcast_ref::<VlaModelError>().cloned().unwrap()
}

#[test]
fn startup_records_disk_bundles_and_enables_newest_version() {
    let f = fixture("sync");
    for (version, family) in [("v1", "act"), ("v2", "act")] {
        let dir = f.root.join("models/arm").join(version);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("manifest.json"), manifest("arm", version, family)).unwrap();
    }
    let broken = f.root.join("models/old/v1");
    fs::create_dir_all(&broken).unwrap();
    fs::write(broken.join("manifest.json"), manifest("old", "v1", "bad")).unwrap();
    fs::create_dir_all(f.root.join("models/.upload-left-over")).unwrap();

    assert_eq!(f.bl.sync().unwrap(), 1);
    let models = f.bl.list().unwrap();
    let status: Vec<_> = models
        .iter()
        .map(|m| (m.key.as_str(), m.status.as_str(), m.source.as_str()))
        .collect();
    assert_eq!(
        status,
        [
            ("arm@v1", "disabled", "disk"),
            ("arm@v2", "ready", "disk"),
            ("old@v1", "failed", "disk")
        ]
    );
    assert!(models[2].error.as_deref().unwrap().contains("Unsupported"));
    assert!(!f.root.join("models/.upload-left-over").exists());
    // A second start keeps the user's choices instead of re-enabling.
    f.bl.update(
        models[1].id,
        VlaModelPatch {
            is_enabled: Some(false),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(f.bl.sync().unwrap(), 0);
}

#[test]
fn install_edit_toggle_and_delete() {
    let f = fixture("crud");
    f.bl.sync().unwrap();
    let staging = upload(&f, "arm", "v1", "smolvla");
    let model =
        f.bl.install(
            &staging,
            VlaModelPatch {
                display_name: Some(" Pick cube ".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert!(!staging.exists());
    assert_eq!(
        (
            model.key.as_str(),
            model.status.as_str(),
            model.source.as_str()
        ),
        ("arm@v1", "ready", "upload")
    );
    assert_eq!(model.display_name.as_deref(), Some("Pick cube"));
    assert_eq!(model.robot_id, "arm_robot");

    let duplicate = upload(&f, "arm", "v1", "smolvla");
    assert!(matches!(
        kind(
            f.bl.install(&duplicate, VlaModelPatch::default())
                .unwrap_err()
        ),
        VlaModelError::Conflict(_)
    ));
    assert!(f.bl.discard(&duplicate));
    let invalid = upload(&f, "arm", "v2", "bad");
    assert!(matches!(
        kind(
            f.bl.install(&invalid, VlaModelPatch::default())
                .unwrap_err()
        ),
        VlaModelError::Invalid(_)
    ));
    assert!(f.bl.discard(&invalid));
    assert!(matches!(
        kind(
            f.bl.upload_path(&f.bl.begin_upload().unwrap(), "../x")
                .unwrap_err()
        ),
        VlaModelError::Invalid(_)
    ));

    let off =
        f.bl.update(
            model.id,
            VlaModelPatch {
                is_enabled: Some(false),
                notes: Some("old".into()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(
        (off.status.as_str(), off.notes.as_deref()),
        ("disabled", Some("old"))
    );
    assert!(f.engine.state("arm@v1").is_none());
    let on =
        f.bl.update(
            model.id,
            VlaModelPatch {
                is_enabled: Some(true),
                notes: Some(String::new()),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!((on.status.as_str(), on.notes), ("ready", None));

    *f.commands.0.lock().unwrap() = Some("arm@v1".into());
    assert_eq!(
        kind(f.bl.delete(model.id).unwrap_err()),
        VlaModelError::InUse
    );
    assert_eq!(
        kind(
            f.bl.update(
                model.id,
                VlaModelPatch {
                    is_enabled: Some(false),
                    ..Default::default()
                }
            )
            .unwrap_err()
        ),
        VlaModelError::InUse
    );
    *f.commands.0.lock().unwrap() = None;

    assert!(f.bl.delete(model.id).unwrap());
    assert!(f.engine.state("arm@v1").is_none());
    assert!(!f.root.join("models/arm").exists());
    assert_eq!(
        kind(f.bl.get(model.id).unwrap_err()),
        VlaModelError::NotFound
    );
    assert!(f.bl.list().unwrap().is_empty());
}

#[test]
fn missing_files_are_reported_and_cannot_be_enabled() {
    let f = fixture("missing");
    f.bl.sync().unwrap();
    let model =
        f.bl.install(
            &upload(&f, "arm", "v1", "act"),
            VlaModelPatch {
                is_enabled: Some(false),
                ..Default::default()
            },
        )
        .unwrap();
    fs::remove_dir_all(f.root.join("models/arm/v1")).unwrap();
    assert_eq!(f.bl.get(model.id).unwrap().status, "missing");
    assert!(matches!(
        kind(
            f.bl.update(
                model.id,
                VlaModelPatch {
                    is_enabled: Some(true),
                    ..Default::default()
                }
            )
            .unwrap_err()
        ),
        VlaModelError::Invalid(_)
    ));
    assert!(f.bl.delete(model.id).unwrap());
}
