//! Local web app: upload a recording, watch the pipeline, inspect and download
//! the MIDI. Serves the Svelte frontend (ui/dist, embedded in release builds)
//! and a small JSON/SSE API. Jobs run one at a time in a background thread and
//! are kept on disk so the history survives restarts.

use std::collections::HashMap;
use std::convert::Infallible;
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Multipart, Path as UrlPath, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use futures_util::stream::{self, Stream, StreamExt};
use m2m_core::pipeline::{self, Event, Instrument, Options, Preset};
use m2m_core::tuning::TuningSystem;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::{broadcast, mpsc};
use tokio_stream::wrappers::BroadcastStream;

#[derive(rust_embed::Embed)]
#[folder = "../../ui/dist"]
struct Assets;

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
enum Status {
    Queued,
    Running,
    Done,
    Error,
}

/// What the browser sends with an upload. Mirrors the CLI flags.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
struct JobOptions {
    preset: String,
    /// "12tet", "12tet-expressive", "<N>edo" or "scala" (with an uploaded .scl)
    tuning: String,
    a4_hz: Option<f64>,
    match_recording_pitch: bool,
    piano_range: bool,
    expression: bool,
    instrument: String,
    harmony_voices: usize,
    commercial_safe: bool,
    stems: bool,
}

impl Default for JobOptions {
    fn default() -> Self {
        JobOptions {
            preset: "balanced".into(),
            tuning: "12tet".into(),
            a4_hz: None,
            match_recording_pitch: false,
            piano_range: true,
            expression: true,
            instrument: "auto".into(),
            harmony_voices: 3,
            commercial_safe: false,
            stems: false,
        }
    }
}

/// Persisted per job as meta.json.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct JobMeta {
    id: String,
    name: String,
    input: String,
    created: u64,
    status: Status,
    options: JobOptions,
    #[serde(default)]
    seconds: Option<f64>,
    #[serde(default)]
    error: Option<String>,
    /// Short summary for the history list (key, tempo, parts).
    #[serde(default)]
    summary: Value,
}

struct Job {
    meta: JobMeta,
    events: Vec<Value>,
    tx: broadcast::Sender<Value>,
}

#[derive(Clone)]
struct App {
    root: PathBuf,
    jobs: Arc<Mutex<HashMap<String, Job>>>,
    queue: mpsc::UnboundedSender<String>,
}

impl App {
    fn dir(&self, id: &str) -> PathBuf {
        self.root.join(id)
    }

    fn emit(&self, id: &str, ev: Value) {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(j) = jobs.get_mut(id) {
            j.events.push(ev.clone());
            let _ = j.tx.send(ev);
        }
    }

    fn update(&self, id: &str, f: impl FnOnce(&mut JobMeta)) {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(j) = jobs.get_mut(id) {
            f(&mut j.meta);
            let _ = std::fs::write(self.dir(id).join("meta.json"), serde_json::to_vec_pretty(&j.meta).unwrap_or_default());
        }
    }
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

fn data_root() -> PathBuf {
    if let Ok(d) = std::env::var("M2M_DATA_DIR") {
        return PathBuf::from(d);
    }
    let base = std::env::var("XDG_DATA_HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| ".".into())).join(".local/share"));
    base.join("mp3-to-midi").join("jobs")
}

fn load_jobs(root: &Path) -> HashMap<String, Job> {
    let mut out = HashMap::new();
    let Ok(rd) = std::fs::read_dir(root) else { return out };
    for e in rd.flatten() {
        let Ok(bytes) = std::fs::read(e.path().join("meta.json")) else { continue };
        let Ok(mut meta) = serde_json::from_slice::<JobMeta>(&bytes) else { continue };
        if matches!(meta.status, Status::Queued | Status::Running) {
            // the server stopped mid-run
            meta.status = Status::Error;
            meta.error = Some("interrupted: the app was closed while this job was running".into());
        }
        let (tx, _) = broadcast::channel(256);
        out.insert(meta.id.clone(), Job { meta, events: vec![], tx });
    }
    out
}

fn build_options(o: &JobOptions, scala: Option<&Path>) -> Result<Options> {
    let tuning = match (o.tuning.as_str(), scala) {
        ("scala", Some(p)) => TuningSystem::parse(&format!("scala:{}", p.display()))?,
        ("scala", None) => anyhow::bail!("Scala tuning selected but no .scl file was uploaded"),
        (t, _) => TuningSystem::parse(t)?,
    };
    Ok(Options {
        preset: Preset::parse(&o.preset)?,
        tuning,
        a4_hz: o.a4_hz,
        match_recording_pitch: o.match_recording_pitch,
        piano_range: o.piano_range,
        max_harmony_voices: o.harmony_voices.clamp(0, 6),
        commercial_safe: o.commercial_safe,
        instrument: match o.instrument.as_str() {
            "piano" => Instrument::Piano,
            "guitar" => Instrument::Guitar,
            "voice" => Instrument::Voice,
            _ => Instrument::Auto,
        },
        save_stems: o.stems,
        expression: o.expression,
        overrides: Default::default(),
    })
}

fn summarize(tr: &m2m_core::types::Transcription) -> Value {
    json!({
        "key": tr.key,
        "tempo_bpm": (tr.tempo_bpm * 10.0).round() / 10.0,
        "duration": tr.duration,
        "parts": tr.parts.iter().map(|p| json!({"name": p.name, "role": p.role, "notes": p.notes.len()})).collect::<Vec<_>>(),
    })
}

/// One job at a time: the neural models already use every core.
fn run_queue(app: App, mut rx: mpsc::UnboundedReceiver<String>) {
    while let Some(id) = rx.blocking_recv() {
        let (meta, dir) = {
            let jobs = app.jobs.lock().unwrap();
            let Some(j) = jobs.get(&id) else { continue };
            (j.meta.clone(), app.dir(&id))
        };
        app.update(&id, |m| m.status = Status::Running);
        app.emit(&id, json!({"type": "status", "status": "running"}));
        let a = app.clone();
        let jid = id.clone();
        let progress: pipeline::Progress = Arc::new(move |e: Event| {
            let mut v = serde_json::to_value(&e).unwrap_or(Value::Null);
            v["t"] = json!(now());
            a.emit(&jid, v);
        });
        let scala = dir.join("tuning.scl");
        let result = build_options(&meta.options, scala.exists().then_some(scala.as_path()))
            .and_then(|opt| pipeline::transcribe(&dir.join(&meta.input), Some(&dir.join("out")), opt, progress));
        match result {
            Ok(out) => {
                let secs = out.transcription.report["timings_s"]["total"].as_f64();
                app.update(&id, |m| {
                    m.status = Status::Done;
                    m.seconds = secs;
                    m.summary = summarize(&out.transcription);
                });
                app.emit(&id, json!({"type": "status", "status": "done"}));
            }
            Err(e) => {
                let msg = format!("{e:#}");
                app.update(&id, |m| {
                    m.status = Status::Error;
                    m.error = Some(msg.clone());
                });
                app.emit(&id, json!({"type": "status", "status": "error", "message": msg}));
            }
        }
        let _ = std::fs::remove_dir_all(dir.join("out").join("_work"));
    }
}

type ApiResult<T> = std::result::Result<T, ApiError>;

struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        ApiError(StatusCode::BAD_REQUEST, format!("{e:#}"))
    }
}

fn not_found() -> ApiError {
    ApiError(StatusCode::NOT_FOUND, "no such job".into())
}

async fn health() -> Json<Value> {
    let worker = tokio::task::spawn_blocking(m2m_core::ml::Worker::discover).await.ok().flatten();
    Json(json!({
        "version": env!("CARGO_PKG_VERSION"),
        "python": worker.as_ref().map(|w| w.python.display().to_string()),
        "stages": pipeline::STAGES,
    }))
}

async fn components() -> Json<Value> {
    let list = tokio::task::spawn_blocking(|| {
        let w = m2m_core::ml::Worker::discover();
        pipeline::component_status(w.as_ref())
    })
    .await
    .unwrap_or_default();
    Json(json!(list))
}

async fn list_jobs(State(app): State<App>) -> Json<Value> {
    let jobs = app.jobs.lock().unwrap();
    let mut v: Vec<&JobMeta> = jobs.values().map(|j| &j.meta).collect();
    v.sort_by(|a, b| b.created.cmp(&a.created));
    Json(json!(v))
}

fn safe_name(name: &str) -> String {
    let base = Path::new(name).file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    let clean: String = base.chars().map(|c| if c.is_alphanumeric() || ".-_ ()".contains(c) { c } else { '_' }).collect();
    let clean = clean.trim().trim_start_matches('.').to_string();
    if clean.is_empty() {
        "audio".into()
    } else {
        clean
    }
}

async fn create_job(State(app): State<App>, mut mp: Multipart) -> ApiResult<Json<Value>> {
    let id = format!("{:x}", now() * 1000 + (std::process::id() as u64 % 1000));
    let dir = app.dir(&id);
    tokio::fs::create_dir_all(&dir).await.map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
    let mut input: Option<String> = None;
    let mut options = JobOptions::default();
    let mut has_scala = false;
    while let Some(field) = mp.next_field().await.map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))? {
        match field.name().unwrap_or("") {
            "file" => {
                let name = safe_name(field.file_name().unwrap_or("audio"));
                let bytes = field.bytes().await.map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
                if bytes.is_empty() {
                    return Err(ApiError(StatusCode::BAD_REQUEST, "the uploaded file is empty".into()));
                }
                tokio::fs::write(dir.join(&name), &bytes).await.map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                input = Some(name);
            }
            "options" => {
                let text = field.text().await.map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
                options = serde_json::from_str(&text).map_err(|e| ApiError(StatusCode::BAD_REQUEST, format!("options: {e}")))?;
            }
            "scala" => {
                let bytes = field.bytes().await.map_err(|e| ApiError(StatusCode::BAD_REQUEST, e.to_string()))?;
                tokio::fs::write(dir.join("tuning.scl"), &bytes).await.map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
                has_scala = true;
            }
            _ => {}
        }
    }
    let Some(input) = input else {
        let _ = tokio::fs::remove_dir_all(&dir).await;
        return Err(ApiError(StatusCode::BAD_REQUEST, "no audio file in the upload".into()));
    };
    // validate options before queueing so mistakes surface immediately
    let scala = has_scala.then(|| dir.join("tuning.scl"));
    if let Err(e) = build_options(&options, scala.as_deref()) {
        let _ = tokio::fs::remove_dir_all(&dir).await;
        return Err(e.into());
    }
    let name = Path::new(&input).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or(input.clone());
    let meta = JobMeta { id: id.clone(), name, input, created: now(), status: Status::Queued, options, seconds: None, error: None, summary: Value::Null };
    std::fs::write(dir.join("meta.json"), serde_json::to_vec_pretty(&meta).unwrap_or_default()).ok();
    let (tx, _) = broadcast::channel(1024);
    app.jobs.lock().unwrap().insert(id.clone(), Job { meta: meta.clone(), events: vec![], tx });
    app.queue.send(id).map_err(|_| ApiError(StatusCode::INTERNAL_SERVER_ERROR, "job queue stopped".into()))?;
    Ok(Json(json!(meta)))
}

async fn get_job(State(app): State<App>, UrlPath(id): UrlPath<String>) -> ApiResult<Json<Value>> {
    let jobs = app.jobs.lock().unwrap();
    let j = jobs.get(&id).ok_or_else(not_found)?;
    let queued_ahead = jobs.values().filter(|o| o.meta.status == Status::Queued && o.meta.created < j.meta.created).count()
        + jobs.values().filter(|o| o.meta.status == Status::Running).count();
    Ok(Json(json!({"meta": j.meta, "events": j.events, "queue_position": if j.meta.status == Status::Queued { queued_ahead } else { 0 }})))
}

async fn delete_job(State(app): State<App>, UrlPath(id): UrlPath<String>) -> ApiResult<StatusCode> {
    {
        let mut jobs = app.jobs.lock().unwrap();
        let j = jobs.get(&id).ok_or_else(not_found)?;
        if j.meta.status == Status::Running {
            return Err(ApiError(StatusCode::CONFLICT, "this job is still running".into()));
        }
        jobs.remove(&id);
    }
    let _ = tokio::fs::remove_dir_all(app.dir(&id)).await;
    Ok(StatusCode::NO_CONTENT)
}

async fn job_events(State(app): State<App>, UrlPath(id): UrlPath<String>) -> ApiResult<Sse<impl Stream<Item = std::result::Result<SseEvent, Infallible>>>> {
    let (history, rx, finished) = {
        let jobs = app.jobs.lock().unwrap();
        let j = jobs.get(&id).ok_or_else(not_found)?;
        (j.events.clone(), j.tx.subscribe(), matches!(j.meta.status, Status::Done | Status::Error))
    };
    let to_sse = |v: Value| Ok::<_, Infallible>(SseEvent::default().data(v.to_string()));
    let past = stream::iter(history.into_iter().map(to_sse));
    let live = BroadcastStream::new(rx).filter_map(|r| async move { r.ok() }).map(to_sse);
    let s: std::pin::Pin<Box<dyn Stream<Item = _> + Send>> = if finished { Box::pin(past) } else { Box::pin(past.chain(live)) };
    Ok(Sse::new(s).keep_alive(KeepAlive::new().interval(Duration::from_secs(10))))
}

/// Resolve a user-supplied relative path inside `base`, refusing traversal.
fn inside(base: &Path, rel: &str) -> Option<PathBuf> {
    let p = Path::new(rel);
    if p.components().any(|c| !matches!(c, Component::Normal(_))) {
        return None;
    }
    let full = base.join(p);
    full.is_file().then_some(full)
}

async fn send_file(path: &Path, download_name: Option<&str>) -> ApiResult<Response> {
    let bytes = tokio::fs::read(path).await.map_err(|_| ApiError(StatusCode::NOT_FOUND, "file not found".into()))?;
    let mime = mime_guess::from_path(path).first_or_octet_stream();
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, mime.as_ref().parse().unwrap());
    headers.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
    if let Some(n) = download_name {
        let n: String = n.chars().filter(|c| *c != '"' && !c.is_control()).collect();
        headers.insert(header::CONTENT_DISPOSITION, format!("attachment; filename=\"{n}\"").parse().unwrap());
    }
    Ok((headers, Body::from(bytes)).into_response())
}

async fn job_file(State(app): State<App>, UrlPath((id, rel)): UrlPath<(String, String)>) -> ApiResult<Response> {
    let name = {
        let jobs = app.jobs.lock().unwrap();
        jobs.get(&id).ok_or_else(not_found)?.meta.name.clone()
    };
    let path = inside(&app.dir(&id).join("out"), &rel).ok_or_else(|| ApiError(StatusCode::NOT_FOUND, "file not found".into()))?;
    let fname = path.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default();
    // give downloads a recognisable name: "<song> - lead_vocal.mid"
    let download = if fname == "song.mid" { format!("{name}.mid") } else { format!("{name} - {fname}") };
    send_file(&path, (!rel.ends_with(".json")).then_some(download.as_str())).await
}

async fn job_audio(State(app): State<App>, UrlPath(id): UrlPath<String>) -> ApiResult<Response> {
    let input = {
        let jobs = app.jobs.lock().unwrap();
        jobs.get(&id).ok_or_else(not_found)?.meta.input.clone()
    };
    send_file(&app.dir(&id).join(input), None).await
}

async fn job_zip(State(app): State<App>, UrlPath(id): UrlPath<String>) -> ApiResult<Response> {
    let name = {
        let jobs = app.jobs.lock().unwrap();
        jobs.get(&id).ok_or_else(not_found)?.meta.name.clone()
    };
    let out = app.dir(&id).join("out");
    let bytes = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        let mut buf = std::io::Cursor::new(Vec::new());
        let mut zw = zip::ZipWriter::new(&mut buf);
        let opts = zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Deflated);
        let mut stack = vec![out.clone()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d)?.flatten() {
                let p = e.path();
                if p.is_dir() {
                    if p.file_name().is_some_and(|n| n != "_work") {
                        stack.push(p);
                    }
                    continue;
                }
                let rel = p.strip_prefix(&out)?.to_string_lossy().replace('\\', "/");
                zw.start_file(rel, opts)?;
                zw.write_all(&std::fs::read(&p)?)?;
            }
        }
        zw.finish()?;
        Ok(buf.into_inner())
    })
    .await
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")))?;
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, "application/zip".parse().unwrap());
    let n: String = name.chars().filter(|c| *c != '"' && !c.is_control()).collect();
    headers.insert(header::CONTENT_DISPOSITION, format!("attachment; filename=\"{n} (midi).zip\"").parse().unwrap());
    Ok((headers, Body::from(bytes)).into_response())
}

async fn static_asset(uri: axum::http::Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let (file, path) = match Assets::get(path) {
        Some(f) if !path.is_empty() => (f, path.to_string()),
        // SPA fallback
        _ => match Assets::get("index.html") {
            Some(f) => (f, "index.html".to_string()),
            None => return (StatusCode::NOT_FOUND, "UI not built: run `npm run build` in ui/").into_response(),
        },
    };
    let mime = mime_guess::from_path(&path).first_or_octet_stream();
    let cache = if path.starts_with("assets/") { "public, max-age=31536000, immutable" } else { "no-cache" };
    ([(header::CONTENT_TYPE, mime.as_ref().to_string()), (header::CACHE_CONTROL, cache.to_string())], Body::from(file.data.into_owned())).into_response()
}

#[tokio::main]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let port: u16 = args
        .iter()
        .position(|a| a == "--port")
        .and_then(|i| args.get(i + 1))
        .and_then(|p| p.parse().ok())
        .or_else(|| std::env::var("M2M_PORT").ok().and_then(|p| p.parse().ok()))
        .unwrap_or(7878);
    let root = data_root();
    std::fs::create_dir_all(&root).with_context(|| format!("creating {}", root.display()))?;
    let (qtx, qrx) = mpsc::unbounded_channel();
    let app = App { root: root.clone(), jobs: Arc::new(Mutex::new(load_jobs(&root))), queue: qtx };
    let worker_app = app.clone();
    std::thread::spawn(move || run_queue(worker_app, qrx));

    let api = Router::new()
        .route("/health", get(health))
        .route("/components", get(components))
        .route("/jobs", get(list_jobs).post(create_job))
        .route("/jobs/{id}", get(get_job).delete(delete_job))
        .route("/jobs/{id}/events", get(job_events))
        .route("/jobs/{id}/audio", get(job_audio))
        .route("/jobs/{id}/download.zip", get(job_zip))
        .route("/jobs/{id}/files/{*path}", get(job_file))
        .layer(DefaultBodyLimit::max(1024 * 1024 * 1024));
    let router = Router::new().nest("/api", api).fallback(get(static_asset)).with_state(app);
    let addr = std::net::SocketAddr::from(([127, 0, 0, 1], port));
    let listener = tokio::net::TcpListener::bind(addr).await.with_context(|| format!("port {port} is in use (try --port)"))?;
    println!("mp3-to-midi is running at http://{addr}  (jobs in {})", root.display());
    axum::serve(listener, router).await?;
    Ok(())
}

