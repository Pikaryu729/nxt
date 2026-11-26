use crate::model::{Prediction, StatModel};
use serde::{Deserialize, Serialize};
use std::env;
use std::fs;
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum DaemonRequest {
    Ping,
    Predict {
        cwd: String,
        prev1: String,
        prev2: String,
        exit: i32,
        prefix: String,
        k: usize,
    },
    Record {
        cmd: String,
        cwd: String,
        prev1: String,
        prev2: String,
        exit: i32,
        #[serde(default)]
        suggested: String,
    },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct DaemonResponse {
    pub ok: bool,
    #[serde(default)]
    pub latency_us: u128,
    #[serde(default)]
    pub predictions: Vec<Prediction>,
    #[serde(default)]
    pub total_events: u64,
}

pub fn default_socket_path() -> PathBuf {
    if let Ok(p) = env::var("NXT_SOCKET_PATH") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    if let Ok(runtime_dir) = env::var("XDG_RUNTIME_DIR") {
        if !runtime_dir.is_empty() {
            return PathBuf::from(runtime_dir).join("nxt-client.sock");
        }
    }
    let uid = unsafe { libc::geteuid() };
    PathBuf::from(format!("/tmp/nxt-client-{uid}.sock"))
}

pub fn send_request(socket_path: &Path, req: &DaemonRequest) -> io::Result<DaemonResponse> {
    let mut stream = UnixStream::connect(socket_path)?;
    stream.set_read_timeout(Some(Duration::from_millis(50)))?;
    stream.set_write_timeout(Some(Duration::from_millis(50)))?;

    let mut payload = serde_json::to_string(req)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
    payload.push('\n');
    stream.write_all(payload.as_bytes())?;
    stream.flush()?;

    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    serde_json::from_str(&line).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

pub fn run_daemon(
    model_path: &Path,
    socket_path: &Path,
    feedback_log: Option<&Path>,
) -> io::Result<()> {
    // If another daemon is already alive on this socket, exit cleanly
    if send_request(socket_path, &DaemonRequest::Ping).is_ok() {
        return Ok(());
    }
    if socket_path.exists() {
        let _ = fs::remove_file(socket_path);
    }
    if let Some(parent) = socket_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    let listener = UnixListener::bind(socket_path)?;
    let mut model = StatModel::load(model_path).unwrap_or_default();
    let mut dirty_writes: usize = 0;
    let mut last_flush = Instant::now();

    for stream_res in listener.incoming() {
        let Ok(stream) = stream_res else {
            continue;
        };
        let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
        let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));

        let mut reader = BufReader::new(stream.try_clone()?);
        let mut line = String::new();
        if reader.read_line(&mut line).is_err() || line.trim().is_empty() {
            continue;
        }

        let start = Instant::now();
        let resp = match serde_json::from_str::<DaemonRequest>(&line) {
            Ok(DaemonRequest::Ping) => DaemonResponse {
                ok: true,
                latency_us: start.elapsed().as_micros(),
                predictions: Vec::new(),
                total_events: model.total_events,
            },
            Ok(DaemonRequest::Predict {
                cwd,
                prev1,
                prev2,
                exit,
                prefix,
                k,
            }) => {
                let preds = model.predict(&cwd, &prev1, &prev2, exit, &prefix, k);
                DaemonResponse {
                    ok: true,
                    latency_us: start.elapsed().as_micros(),
                    predictions: preds,
                    total_events: model.total_events,
                }
            }
            Ok(DaemonRequest::Record {
                cmd,
                cwd,
                prev1,
                prev2,
                exit,
                suggested,
            }) => {
                model.record_with_feedback(&cmd, &cwd, &prev1, &prev2, exit, &suggested, feedback_log);
                dirty_writes += 1;
                if dirty_writes >= 5 || last_flush.elapsed() >= Duration::from_secs(15) {
                    let _ = model.save(model_path);
                    dirty_writes = 0;
                    last_flush = Instant::now();
                }
                DaemonResponse {
                    ok: true,
                    latency_us: start.elapsed().as_micros(),
                    predictions: Vec::new(),
                    total_events: model.total_events,
                }
            }
            Err(_) => DaemonResponse {
                ok: false,
                latency_us: 0,
                predictions: Vec::new(),
                total_events: model.total_events,
            },
        };

        if let Ok(mut out) = serde_json::to_string(&resp) {
            out.push('\n');
            let mut writer = stream;
            let _ = writer.write_all(out.as_bytes());
            let _ = writer.flush();
        }
    }

    Ok(())
}
