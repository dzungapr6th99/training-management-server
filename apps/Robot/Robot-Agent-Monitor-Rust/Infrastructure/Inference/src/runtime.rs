use crate::{
    ModelEntry, PolicyRun, motion,
    traits::{ModelEntryTrait, PolicyRunTrait},
};
use anyhow::{Context, Result, ensure};
use ort::{
    ep::{self, ExecutionProvider, ExecutionProviderDispatch},
    session::{Session, SessionInputValue},
    value::{DynValue, Tensor, TensorElementType},
};
use rand::{SeedableRng, rngs::SmallRng};
use robot_common_lib::{
    model_manifest::{GrootRuntime, ModelManifest, OrtProvider, parse_provider_overrides},
    operation_log,
    vla::{VlaError, VlaInference, VlaJoints, VlaModelState},
};
use robot_ros_bridge::{frame_store::Frame, rgb::resize_rgb, traits::FrameStoreTrait};
use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;

/// GR00T's `decode` graph and the parameters of `groot.json`.
type Groot = (Session, GrootRuntime);
/// Main (or encoder) session, denoise session, task tokenizer and, for GR00T, its decode graph.
pub(crate) type Loaded = (Session, Option<Session>, Option<Tokenizer>, Option<Groot>);
const FRAME_MAX_AGE: Duration = Duration::from_secs(1);

/// Process-wide ONNX Runtime environment shared by all loaded bundles.
pub(crate) struct Runtime {
    frames: Arc<dyn FrameStoreTrait>,
    worker: Arc<tokio::sync::Semaphore>,
    /// Serializes warmups so two large bundles never initialize at once.
    warmup: Mutex<()>,
    /// `ORT_PROVIDER`: the environment's providers, used by bundles that do not choose their own.
    default_provider: OrtProvider,
    /// `VLA_PROVIDER_OVERRIDES`: provider per profile id, ahead of the bundle's own `provider`.
    provider_overrides: HashMap<String, OrtProvider>,
    #[cfg(feature = "onnx-tensorrt-plugin")]
    trt_plugin_cache: Option<PathBuf>,
}

impl crate::traits::InferenceRuntimeTrait for Runtime {
    async fn infer(
        self: &Arc<Self>,
        entry: Arc<ModelEntry>,
        task: &str,
        observation: &VlaJoints,
        run: &mut PolicyRun,
    ) -> Result<VlaInference> {
        if run.camera_receivers.is_none() {
            run.camera_receivers = Some(
                entry
                    .manifest
                    .cameras
                    .iter()
                    .map(|camera| self.frames.subscribe(&camera.topic))
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        let receivers = run
            .camera_receivers
            .as_mut()
            .context("Missing camera subscriptions")?;
        let stamp = run.stamp;
        let frames = tokio::time::timeout(Duration::from_secs(3), async {
            let mut frames = Vec::with_capacity(receivers.len());
            for (receiver, _) in receivers {
                let frame = receiver
                    .wait_for(|frame| {
                        frame.as_ref().is_some_and(|frame| {
                            let taken = &frame.0.header.stamp;
                            frame.1.elapsed() <= FRAME_MAX_AGE
                                && stamp.is_none_or(|oldest| (taken.sec, taken.nanosec) >= oldest)
                        })
                    })
                    .await?
                    .clone()
                    .context("Camera stream returned no frame")?;
                frames.push(frame);
            }
            ensure!(
                frames
                    .iter()
                    .all(|frame| frame.1.elapsed() <= FRAME_MAX_AGE),
                "Camera frames are out of date"
            );
            Ok::<_, anyhow::Error>(frames)
        })
        .await
        .context("Timed out waiting for camera frames")??;
        let permit = Arc::clone(&self.worker)
            .try_acquire_owned()
            .map_err(|_| VlaError::Busy)?;
        let session = entry
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("ONNX session slot poisoned"))?
            .clone()
            .ok_or(VlaError::Unavailable)?;
        let task = task.to_owned();
        let observed = observation.clone();
        let (model, actions) = tokio::task::spawn_blocking(move || {
            let model = entry;
            let _permit = permit;
            operation_log::info(
                module_path!(),
                format_args!("Starting ONNX inference task for {}", model.manifest.id),
            );
            let manifest = &model.manifest;
            let mut loaded = session
                .lock()
                .map_err(|_| anyhow::anyhow!("ONNX session lock poisoned"))?;
            let (actions, elapsed) = predict(
                &mut loaded,
                manifest,
                &task,
                motion::state(manifest, &observed)?,
                Some(&frames),
            )?;
            operation_log::info(
                module_path!(),
                format_args!(
                    "ONNX inference profile={} infer_ms={:.2}",
                    manifest.id,
                    elapsed.as_secs_f64() * 1000.0
                ),
            );
            Ok::<_, anyhow::Error>((model, actions))
        })
        .await??;
        run.actions(&model.manifest, observation, &actions)
    }
}

impl Runtime {
    pub(crate) fn init(frames: Arc<dyn FrameStoreTrait>) -> Result<Arc<Self>> {
        let path = std::env::var_os("ORT_DYLIB_PATH")
            .context("Set ORT_DYLIB_PATH to the ONNX Runtime library")?;
        let environment = ort::init_from(path)?;
        let mode = std::env::var("ORT_PROVIDER").unwrap_or_else(|_| "auto".into());
        let default_provider: OrtProvider = mode
            .parse()
            .context("ORT_PROVIDER must be auto, tensorrt, cuda or cpu")?;
        let provider_overrides =
            parse_provider_overrides(&std::env::var("VLA_PROVIDER_OVERRIDES").unwrap_or_default())?;
        let plugin = std::env::var_os("ORT_TRT_PLUGIN_PATH").filter(|path| {
            !path.is_empty()
                && matches!(default_provider, OrtProvider::Auto | OrtProvider::Tensorrt)
        });
        #[cfg(not(feature = "onnx-tensorrt-plugin"))]
        ensure!(
            plugin.is_none(),
            "ORT_TRT_PLUGIN_PATH requires the onnx-tensorrt-plugin build feature"
        );
        operation_log::info(
            module_path!(),
            format_args!(
                "ORT_PROVIDER={mode} TensorRT available={} CUDA available={} overrides={:?}",
                ep::TensorRT::default().is_available()?,
                ep::CUDA::default().is_available()?,
                provider_overrides
            ),
        );
        environment
            .with_execution_providers(providers(default_provider, plugin.is_some())?)
            .commit();
        #[cfg(feature = "onnx-tensorrt-plugin")]
        let trt_plugin_cache = if let Some(path) = plugin {
            let environment = ort::environment::Environment::current()?;
            environment
                .register_ep_library("TensorRTPluginExecutionProvider", Path::new(&path))
                .context("Register TensorRT plugin")?;
            ensure!(
                environment
                    .devices()
                    .any(|device| device.ep().ok() == Some("TensorRTPluginExecutionProvider")),
                "TensorRT plugin did not expose a device"
            );
            operation_log::info(
                module_path!(),
                format_args!("Registered TensorRT plugin {}", Path::new(&path).display()),
            );
            Some(trt_cache_dir()?)
        } else {
            None
        };
        Ok(Arc::new(Self {
            frames,
            worker: Arc::new(tokio::sync::Semaphore::new(1)),
            warmup: Mutex::new(()),
            default_provider,
            provider_overrides,
            #[cfg(feature = "onnx-tensorrt-plugin")]
            trt_plugin_cache,
        }))
    }

    /// The provider a bundle runs on and where that choice came from: the operator's override, the bundle's
    /// manifest, or the process default.
    pub(crate) fn provider_for(&self, manifest: &ModelManifest) -> (OrtProvider, &'static str) {
        if let Some(provider) = self.provider_overrides.get(&manifest.id) {
            (*provider, "VLA_PROVIDER_OVERRIDES")
        } else if let Some(provider) = manifest.provider {
            (provider, "bundle")
        } else {
            (self.default_provider, "ORT_PROVIDER")
        }
    }

    /// Whether the TensorRT plugin library (rather than the built-in TensorRT provider) serves TensorRT.
    fn trt_plugin(&self) -> bool {
        #[cfg(feature = "onnx-tensorrt-plugin")]
        return self.trt_plugin_cache.is_some();
        #[cfg(not(feature = "onnx-tensorrt-plugin"))]
        false
    }
}

/// Execution providers of one mode in priority order, CPU last. `tensorrt` and `cuda` fail the session when their
/// provider is unavailable; `auto` falls back. With the TensorRT plugin, TensorRT is attached per session instead.
fn providers(mode: OrtProvider, trt_plugin: bool) -> Result<Vec<ExecutionProviderDispatch>> {
    let mut providers = Vec::new();
    match mode {
        OrtProvider::Auto | OrtProvider::Tensorrt => {
            if !trt_plugin {
                let cache = trt_cache_dir()?;
                let provider = trt_build_options(
                    ep::TensorRT::default()
                        .with_engine_cache(true)
                        .with_engine_cache_path(
                            cache.to_str().context("TensorRT cache path is not UTF-8")?,
                        ),
                )?
                .build();
                providers.push(if mode == OrtProvider::Tensorrt {
                    provider.error_on_failure()
                } else {
                    provider
                });
            }
            providers.push(ep::CUDA::default().build());
        }
        OrtProvider::Cuda => providers.push(ep::CUDA::default().build().error_on_failure()),
        OrtProvider::Cpu => {}
    }
    providers.push(ep::CPU::default().build());
    Ok(providers)
}

/// Loads one bundle's sessions and runs a warmup inference, then marks it ready.
/// Runs on a blocking thread; an entry removed meanwhile is simply dropped.
pub(crate) fn warmup(runtime: &Runtime, entry: &ModelEntry) {
    let _turn = runtime.warmup.lock().unwrap_or_else(|e| e.into_inner());
    let manifest = &entry.manifest;
    let id = &manifest.id;
    let result = robot_common_lib::logged_result!("warmup_onnx_profile", {
        operation_log::info(
            module_path!(),
            format_args!(
                "Starting ONNX warmup profile={id} version={}",
                manifest.version
            ),
        );
        let start = Instant::now();
        let mut loaded = load_session(&entry.dir, manifest, runtime)
            .with_context(|| format!("Load profile {id}"))?;
        let load_ms = start.elapsed().as_secs_f64() * 1000.0;
        let start = Instant::now();
        // Zero is the mean in normalized state coordinates, including grasp channels.
        let (output, _) = predict(
            &mut loaded,
            manifest,
            "Pick up the cube.",
            vec![0.0; manifest.state_dim],
            None,
        )
        .with_context(|| format!("Warm up profile {id}"))?;
        ensure!(
            output.iter().all(|value| value.is_finite()),
            "Nonfinite warmup output for {id}"
        );
        let (provider, source) = runtime.provider_for(manifest);
        operation_log::info(
            module_path!(),
            format_args!(
                "ONNX ready profile={id} version={} provider={} ({source}) load_ms={load_ms:.2} warmup_ms={:.2}",
                manifest.version,
                provider.as_str(),
                start.elapsed().as_secs_f64() * 1000.0
            ),
        );
        Ok::<_, anyhow::Error>(loaded)
    });
    match result {
        Ok(loaded) => {
            *entry.session.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(Arc::new(Mutex::new(loaded)));
            entry.set_state(VlaModelState::Ready);
        }
        Err(error) => {
            entry.set_state(VlaModelState::Failed(format!("{error:#}")));
        }
    }
}

/// Optional TensorRT build settings (unset: TensorRT defaults, as before). For large graphs (SmolVLA's VLM encoder)
/// whose fp32 engine build does not fit the Jetson's memory: `ORT_TRT_FP16=1` (fp16 engine, LayerNorm kept in fp32),
/// `ORT_TRT_WORKSPACE_MB`, `ORT_TRT_OPT_LEVEL` (0-5, lower tries fewer tactics), `ORT_TRT_HEURISTICS=1`.
fn trt_build_options(mut provider: ep::TensorRT) -> Result<ep::TensorRT> {
    let flag = |name: &str| std::env::var(name).is_ok_and(|value| value == "1");
    if flag("ORT_TRT_FP16") {
        provider = provider.with_fp16(true).with_layer_norm_fp32_fallback(true);
    }
    if let Ok(mb) = std::env::var("ORT_TRT_WORKSPACE_MB") {
        let mb: usize = mb
            .parse()
            .context("ORT_TRT_WORKSPACE_MB must be a number of MiB")?;
        provider = provider.with_max_workspace_size(mb << 20);
    }
    if let Ok(level) = std::env::var("ORT_TRT_OPT_LEVEL") {
        let level: u8 = level.parse().context("ORT_TRT_OPT_LEVEL must be 0-5")?;
        ensure!(level <= 5, "ORT_TRT_OPT_LEVEL must be 0-5");
        provider = provider.with_builder_optimization_level(level);
    }
    if flag("ORT_TRT_HEURISTICS") {
        provider = provider.with_build_heuristics(true);
    }
    Ok(provider)
}

fn trt_cache_dir() -> Result<PathBuf> {
    let path = std::env::var_os("ORT_TRT_CACHE_DIR")
        .map(PathBuf::from)
        .or_else(|| std::env::home_dir().map(|home| home.join("robot-agent-monitor/.cache/trt")))
        .context("Set ORT_TRT_CACHE_DIR when the home directory is unavailable")?;
    fs::create_dir_all(&path)
        .with_context(|| format!("Cannot create TensorRT cache {}", path.display()))?;
    Ok(path)
}

fn load_session(dir: &Path, manifest: &ModelManifest, runtime: &Runtime) -> Result<Loaded> {
    let (provider, _) = runtime.provider_for(manifest);
    // The TensorRT plugin is registered only when the process default uses TensorRT.
    let trt_plugin =
        runtime.trt_plugin() && matches!(provider, OrtProvider::Auto | OrtProvider::Tensorrt);
    // This bundle's own providers replace the environment's (which would otherwise be appended after them).
    let own = (provider != runtime.default_provider)
        .then(|| providers(provider, trt_plugin))
        .transpose()?;
    let load = |name: &str| -> Result<Session> {
        let graph = &manifest.graphs[name];
        let mut builder = Session::builder()?;
        if let Some(own) = &own {
            let configure = |error: &dyn std::fmt::Display| {
                anyhow::anyhow!(
                    "Configure {} for {}: {error}",
                    provider.as_str(),
                    manifest.id
                )
            };
            builder = builder
                .with_no_environment_execution_providers()
                .map_err(|error| configure(&error))?
                .with_execution_providers(own)
                .map_err(|error| configure(&error))?;
        }
        #[cfg(feature = "onnx-tensorrt-plugin")]
        if let Some(cache) = runtime.trt_plugin_cache.as_ref().filter(|_| trt_plugin) {
            let environment = ort::environment::Environment::current()?;
            let options = [
                (
                    "TensorRTPluginExecutionProvider.trt_engine_cache_enable".into(),
                    "1".into(),
                ),
                (
                    "TensorRTPluginExecutionProvider.trt_engine_cache_path".into(),
                    cache
                        .to_str()
                        .context("TensorRT cache path is not UTF-8")?
                        .into(),
                ),
            ];
            builder = builder
                .with_devices(
                    environment.devices().filter(|device| {
                        device.ep().ok() == Some("TensorRTPluginExecutionProvider")
                    }),
                    Some(&options),
                )
                .map_err(|error| anyhow::anyhow!("Configure TensorRT plugin device: {error}"))?;
        }
        let session = builder.commit_from_file(dir.join(&graph.file))?;
        ensure!(
            session.inputs().len() == graph.inputs.len()
                && session
                    .inputs()
                    .iter()
                    .all(|tensor| graph.inputs.values().any(|name| name == tensor.name()))
                && session.outputs().len() == graph.outputs.len()
                && session
                    .outputs()
                    .iter()
                    .all(|tensor| graph.outputs.values().any(|name| name == tensor.name())),
            "ONNX graph tensors do not match manifest"
        );
        Ok(session)
    };
    let split = manifest.graphs.contains_key("encoder");
    let session = load(if split { "encoder" } else { "main" })?;
    let denoise = split.then(|| load("denoise")).transpose()?;
    let tokenizer = manifest
        .uses_task
        .then(|| {
            Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|err| anyhow::anyhow!("{err}"))
        })
        .transpose()?;
    let groot = (manifest.family == "groot")
        .then(|| -> Result<Groot> {
            Ok((
                load("decode")?,
                GrootRuntime::parse(&dir.join("groot.json"), manifest)?,
            ))
        })
        .transpose()?;
    Ok((session, denoise, tokenizer, groot))
}

/// Task text as GR00T's graph expects it: formalised like the LeRobot processor, tokenised without special tokens.
fn groot_task_ids(tokenizer: &Tokenizer, groot: &GrootRuntime, task: &str) -> Result<Vec<i64>> {
    const DEFAULT_TASK: &str = "Perform the task.";
    let formal = |text: &str| -> String {
        if groot.formalize_language {
            text.to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric() || c.is_whitespace() || *c == '_')
                .collect()
        } else {
            text.to_owned()
        }
    };
    let mut text = formal(task);
    if text.trim().is_empty() {
        text = formal(DEFAULT_TASK);
    }
    let encoding = tokenizer
        .encode(text, false)
        .map_err(|_| anyhow::anyhow!("Cannot tokenize instruction"))?;
    let ids: Vec<i64> = encoding.get_ids().iter().map(|&id| i64::from(id)).collect();
    ensure!(
        !ids.is_empty() && ids.len() <= groot.max_task_tokens,
        "Instruction is too long for this model"
    );
    Ok(ids)
}

fn predict(
    loaded: &mut Loaded,
    manifest: &ModelManifest,
    task: &str,
    state: Vec<f32>,
    frames: Option<&[Arc<Frame>]>,
) -> Result<(Vec<f32>, Duration)> {
    predict_with_noise(loaded, manifest, task, state, frames, None)
}

/// `noise` replaces the random start of a GR00T flow-matching run; only tests use it, to compare with PyTorch.
fn predict_with_noise(
    loaded: &mut Loaded,
    manifest: &ModelManifest,
    task: &str,
    state: Vec<f32>,
    frames: Option<&[Arc<Frame>]>,
    noise: Option<&[f32]>,
) -> Result<(Vec<f32>, Duration)> {
    let (session, denoise, tokenizer, groot) = loaded;
    let mut elapsed = Duration::ZERO;
    let mut rng = SmallRng::seed_from_u64(if frames.is_none() { 42 } else { rand::random() });
    let graph = &manifest.graphs[if denoise.is_some() { "encoder" } else { "main" }];
    let mut inputs: Vec<(&str, SessionInputValue<'_>)> = Vec::new();
    inputs.push((
        &graph.inputs["state"],
        Tensor::from_array(([1, manifest.state_dim], state))?.into(),
    ));
    for (index, camera) in manifest.cameras.iter().enumerate() {
        let planes = if let Some(frames) = frames {
            let rgb = resize_rgb(&frames[index].0, camera.width, camera.height)?;
            (0..3)
                .flat_map(|channel| {
                    rgb.pixels()
                        .map(move |pixel| f32::from(pixel[channel]) / 255.0)
                })
                .collect()
        } else {
            vec![0.0; (3 * camera.width * camera.height) as usize]
        };
        inputs.push((
            &graph.inputs[&format!("image_{}", camera.key)],
            Tensor::from_array((
                [1, 3, camera.height as usize, camera.width as usize],
                planes,
            ))?
            .into(),
        ));
    }
    if let (Some(tokenizer), Some((_, groot))) = (tokenizer.as_ref(), groot.as_ref()) {
        let ids = groot_task_ids(tokenizer, groot, task)?;
        inputs.push((
            &graph.inputs["task_ids"],
            Tensor::from_array(([1, ids.len()], ids))?.into(),
        ));
    } else if let Some(tokenizer) = tokenizer {
        let input = if manifest.family == "smolvla" && !task.ends_with('\n') {
            format!("{task}\n")
        } else {
            task.to_owned()
        };
        let encoding = tokenizer
            .encode(input, true)
            .map_err(|_| anyhow::anyhow!("Cannot tokenize instruction"))?;
        let shape = [1, encoding.len()];
        let ids = encoding
            .get_ids()
            .iter()
            .map(|&id| i64::from(id))
            .collect::<Vec<_>>();
        inputs.push((
            &graph.inputs["input_ids"],
            Tensor::from_array((shape, ids))?.into(),
        ));
        let mask = &graph.inputs["attention_mask"];
        let dtype = session
            .inputs()
            .iter()
            .find(|slot| slot.name() == mask)
            .and_then(|slot| slot.dtype().tensor_type())
            .context("Missing attention mask input")?;
        let values: SessionInputValue<'_> = if dtype == TensorElementType::Bool {
            Tensor::from_array((
                shape,
                encoding
                    .get_attention_mask()
                    .iter()
                    .map(|&x| x != 0)
                    .collect::<Vec<_>>(),
            ))?
            .into()
        } else {
            Tensor::from_array((
                shape,
                encoding
                    .get_attention_mask()
                    .iter()
                    .map(|&x| i64::from(x))
                    .collect::<Vec<_>>(),
            ))?
            .into()
        };
        inputs.push((mask, values));
    }
    if let (Some(denoise), Some((decode, groot))) = (denoise.as_mut(), groot.as_mut()) {
        let started = Instant::now();
        let features = session.run(inputs)?;
        elapsed += started.elapsed();
        let step = &manifest.graphs["denoise"];
        let mut sample = if let Some(values) = noise {
            let [batch, rows, columns] = groot.noise_shape;
            ensure!(
                values.len() == batch * rows * columns,
                "Invalid noise length"
            );
            Tensor::from_array(([batch, rows, columns], values.to_vec()))?.into_dyn()
        } else {
            gaussian(
                denoise,
                &step.inputs["sample"],
                manifest.chunk_size,
                &mut rng,
            )?
        };
        for &timestep in &groot.timesteps {
            let mut values: Vec<(&str, SessionInputValue<'_>)> = vec![
                (&step.inputs["sample"], (&sample).into()),
                (
                    &step.inputs["timestep"],
                    Tensor::from_array(([1], vec![timestep]))?.into(),
                ),
            ];
            for (key, output) in &graph.outputs {
                values.push((
                    &step.inputs[key],
                    features
                        .get(output)
                        .context("Missing encoder output")?
                        .into(),
                ));
            }
            let started = Instant::now();
            let mut outputs = denoise.run(values)?;
            elapsed += started.elapsed();
            sample = outputs
                .remove(&step.outputs["next_sample"])
                .context("Missing denoised sample")?;
        }
        let step = &manifest.graphs["decode"];
        let started = Instant::now();
        let decode_inputs: Vec<(&str, SessionInputValue<'_>)> =
            vec![(&step.inputs["sample"], (&sample).into())];
        let decoded = decode.run(decode_inputs)?;
        elapsed += started.elapsed();
        let (shape, values) = decoded
            .get(&step.outputs["actions"])
            .context("Missing action tensor")?
            .try_extract_tensor::<f32>()?;
        ensure!(
            **shape == [1, manifest.chunk_size as i64, manifest.action_dim as i64],
            "Invalid action tensor shape"
        );
        return Ok((values.to_vec(), elapsed));
    }
    if let Some(denoise) = denoise {
        let started = Instant::now();
        let cache = session.run(inputs)?;
        elapsed += started.elapsed();
        let step = &manifest.graphs["denoise"];
        let mut sample = gaussian(
            denoise,
            &step.inputs["sample"],
            manifest.chunk_size,
            &mut rng,
        )?;
        for i in 0..manifest.denoise_steps {
            let time = 1.0_f32 - i as f32 / manifest.denoise_steps as f32;
            let mut values: Vec<(&str, SessionInputValue<'_>)> = vec![
                (&step.inputs["sample"], (&sample).into()),
                (
                    &step.inputs["timestep"],
                    Tensor::from_array(([1], vec![time]))?.into(),
                ),
            ];
            for (key, output) in &graph.outputs {
                values.push((
                    &step.inputs[key],
                    cache.get(output).context("Missing encoder cache")?.into(),
                ));
            }
            let started = Instant::now();
            let mut outputs = denoise.run(values)?;
            elapsed += started.elapsed();
            sample = outputs
                .remove(&step.outputs["next_sample"])
                .context("Missing denoised sample")?;
        }
        let (shape, samples) = sample.try_extract_tensor::<f32>()?;
        ensure!(
            shape.len() == 3
                && shape[0] == 1
                && shape[1] == manifest.chunk_size as i64
                && shape[2] >= manifest.action_dim as i64,
            "Invalid denoised sample shape"
        );
        let actions = samples
            .chunks_exact(shape[2] as usize)
            .flat_map(|row| row[..manifest.action_dim].iter().copied())
            .collect();
        return Ok((actions, elapsed));
    }
    if let Some(noise) = graph.inputs.get("noise") {
        inputs.push((
            noise,
            gaussian(session, noise, manifest.chunk_size, &mut rng)?.into(),
        ));
    }
    let started = Instant::now();
    let outputs = session.run(inputs)?;
    elapsed += started.elapsed();
    let (shape, values) = outputs
        .get(&graph.outputs["actions"])
        .context("Missing action tensor")?
        .try_extract_tensor::<f32>()?;
    ensure!(
        **shape == [1, manifest.chunk_size as i64, manifest.action_dim as i64],
        "Invalid action tensor shape"
    );
    Ok((values.to_vec(), elapsed))
}

fn gaussian(
    session: &Session,
    input: &str,
    chunk_size: usize,
    rng: &mut SmallRng,
) -> Result<DynValue> {
    use rand_distr::{Distribution, StandardNormal};
    let shape = session
        .inputs()
        .iter()
        .find(|slot| slot.name() == input)
        .and_then(|slot| slot.dtype().tensor_shape())
        .context("Missing noise input")?;
    ensure!(
        shape.len() == 3
            && shape[0] == 1
            && shape[1] == chunk_size as i64
            && (1..=1024).contains(&shape[2]),
        "Invalid noise tensor shape"
    );
    let samples: Vec<f32> = (0..shape[1] * shape[2])
        .map(|_| StandardNormal.sample(rng))
        .collect();
    Ok(Tensor::from_array(([1, shape[1], shape[2]], samples))?.into_dyn())
}

#[cfg(test)]
mod tests {
    use super::*;
    use robot_common_lib::model_manifest::parse_manifest;
    use robot_ros_bridge::{RobotRos, frame_store::FrameStore, messages::Image};

    /// Raw action of the toy bundle from tests/make_groot_fixture.py for state 0.5, a gray 128 camera and the task
    /// "Pick up the cube.": 2 * 0.25 * (3.75 + 128/255 + 2 + 4e-4 + 0.75) + 1. The noise cancels in the toy denoise graph.
    const GROOT_EXPECTED: f32 = 4.501_18;

    #[test]
    #[ignore = "requires ORT_DYLIB_PATH and a bundle generated by tests/make_groot_fixture.py"]
    fn groot_runs_encoder_denoise_steps_and_decode() {
        let root = PathBuf::from(std::env::var("ORT_TEST_MODELS_DIR").unwrap());
        let dir = root.join("groot_fixture").join("v1");
        let manifest = parse_manifest(&dir.join("manifest.json")).unwrap();
        let frames: Arc<dyn FrameStoreTrait> =
            Arc::new(FrameStore::new(Arc::new(RobotRos::default()), &[]).unwrap());
        let runtime = Runtime::init(frames).unwrap();
        let mut loaded = load_session(&dir, &manifest, &runtime).unwrap();
        let image = Image {
            width: 4,
            height: 4,
            encoding: "rgb8".into(),
            step: 12,
            data: vec![128; 48],
            ..Default::default()
        };
        let frame = Arc::new((image, Instant::now()));
        let (actions, _) = predict(
            &mut loaded,
            &manifest,
            "Pick up the cube.",
            vec![0.5],
            Some(std::slice::from_ref(&frame)),
        )
        .unwrap();
        assert_eq!(actions.len(), manifest.chunk_size * manifest.action_dim);
        for value in &actions {
            assert!((value - GROOT_EXPECTED).abs() < 1e-5, "{value}");
        }
        // Punctuation and case are removed before tokenising, like the LeRobot processor does.
        let (same, _) = predict(
            &mut loaded,
            &manifest,
            "  PICK, up -- the CUBE!! ",
            vec![0.5],
            Some(std::slice::from_ref(&frame)),
        )
        .unwrap();
        assert_eq!(same, actions);
        // An empty instruction falls back to the processor's default task; unknown words are one token each.
        assert!(
            predict(
                &mut loaded,
                &manifest,
                " ",
                vec![0.5],
                Some(std::slice::from_ref(&frame))
            )
            .is_ok()
        );
        let too_long = ["cube"; 9].join(" ");
        assert!(
            predict(
                &mut loaded,
                &manifest,
                &too_long,
                vec![0.5],
                Some(std::slice::from_ref(&frame))
            )
            .unwrap_err()
            .to_string()
            .contains("too long")
        );
    }

    /// Runs a real exported GR00T bundle with the inputs and noise dumped by the exporter's parity script and compares
    /// the raw action chunk with PyTorch: tightly with the model fed the graph's own pixels, loosely (1% of each joint's
    /// range) with the untouched LeRobot pipeline.
    #[test]
    #[ignore = "requires ORT_DYLIB_PATH, GROOT_BUNDLE_DIR and GROOT_PARITY_DIR (see scripts/export_groot.py)"]
    fn groot_real_bundle_matches_the_pytorch_reference() {
        let dir = PathBuf::from(std::env::var("GROOT_BUNDLE_DIR").unwrap());
        let parity = PathBuf::from(std::env::var("GROOT_PARITY_DIR").unwrap());
        let data: serde_json::Value =
            serde_json::from_slice(&fs::read(parity.join("parity.json")).unwrap()).unwrap();
        let floats = |value: &serde_json::Value| -> Vec<f32> {
            value
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect()
        };
        let manifest = parse_manifest(&dir.join("manifest.json")).unwrap();
        let frames: Arc<dyn FrameStoreTrait> =
            Arc::new(FrameStore::new(Arc::new(RobotRos::default()), &[]).unwrap());
        let runtime = Runtime::init(frames).unwrap();
        let started = Instant::now();
        let mut loaded = load_session(&dir, &manifest, &runtime).unwrap();
        println!("sessions loaded in {:.1}s", started.elapsed().as_secs_f64());
        let ranges = floats(&data["ranges"]);
        for sample in data["samples"].as_array().unwrap() {
            let pixels = fs::read(parity.join(sample["images"].as_str().unwrap())).unwrap();
            let mut offset = 0;
            let frames: Vec<Arc<Frame>> = manifest
                .cameras
                .iter()
                .map(|camera| {
                    let bytes = (camera.width * camera.height * 3) as usize;
                    let image = Image {
                        width: camera.width,
                        height: camera.height,
                        encoding: "rgb8".into(),
                        step: camera.width * 3,
                        data: pixels[offset..offset + bytes].to_vec(),
                        ..Default::default()
                    };
                    offset += bytes;
                    Arc::new((image, Instant::now()))
                })
                .collect();
            assert_eq!(offset, pixels.len());
            let (actions, elapsed) = predict_with_noise(
                &mut loaded,
                &manifest,
                sample["task"].as_str().unwrap(),
                floats(&sample["state"]),
                Some(&frames),
                Some(&floats(&sample["noise"])),
            )
            .unwrap();
            let exact = floats(&sample["expected_exact"]);
            let lerobot = floats(&sample["expected_lerobot"]);
            assert_eq!(actions.len(), exact.len());
            let dim = manifest.action_dim;
            let worst_exact = actions
                .iter()
                .zip(&exact)
                .map(|(a, b)| (a - b).abs() - 1e-3 * b.abs())
                .fold(f32::MIN, f32::max);
            let drift = actions
                .iter()
                .zip(&lerobot)
                .enumerate()
                .map(|(i, (a, b))| (a - b).abs() / ranges[i % dim])
                .fold(0.0_f32, f32::max);
            println!(
                "seed {}: worst excess over rtol {worst_exact:.3e}, {:.3}% of the range from LeRobot, {:.1}s",
                sample["seed"],
                drift * 100.0,
                elapsed.as_secs_f64()
            );
            assert!(
                worst_exact <= 1e-4,
                "differs from the PyTorch model on the graph's pixels"
            );
            assert!(drift <= 0.01, "differs from the LeRobot pipeline");
        }
    }
}
