mod daemon;
mod model;
mod shell;
mod typeahead;

use daemon::{default_socket_path, run_daemon, send_request, DaemonRequest};
use model::{Prediction, StatModel};
use serde::Serialize;
use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

#[derive(Serialize)]
struct PredictJsonOutput {
    latency_us: u128,
    via_daemon: bool,
    predictions: Vec<Prediction>,
}

fn default_model_path() -> PathBuf {
    if let Ok(p) = env::var("NXT_MODEL_PATH") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let local = PathBuf::from("models/stat_model.json");
    if local.exists() {
        return local;
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".local/share/nxt/stat_model.json");
    }
    local
}

fn default_feedback_path() -> PathBuf {
    if let Ok(p) = env::var("NXT_FEEDBACK_PATH") {
        if !p.trim().is_empty() {
            return PathBuf::from(p);
        }
    }
    let local_dir = PathBuf::from("data");
    if local_dir.exists() {
        return local_dir.join("feedback.jsonl");
    }
    if let Ok(home) = env::var("HOME") {
        return PathBuf::from(home).join(".local/share/nxt/feedback.jsonl");
    }
    PathBuf::from("data/feedback.jsonl")
}

fn print_usage() {
    eprintln!(
        "nxt-client — Ultra-low-latency shell command predictor\n\n\
         USAGE:\n\
         \x20 nxt-client predict   [--model PATH] [--cwd DIR] [--prev CMD] [--prev2 CMD] [--exit N] [--prefix STR] [--k N] [--best] [--scores] [--json]\n\
         \x20 nxt-client record    [--model PATH] [--feedback PATH] --cmd CMD [--cwd DIR] [--prev CMD] [--prev2 CMD] [--exit N] [--suggested CMD]\n\
         \x20 nxt-client typeahead [--model PATH] [--cwd DIR] [--prev CMD] [--prev2 CMD] [--exit N] [--prefix STR]\n\
         \x20 nxt-client daemon    [--model PATH] [--feedback PATH] [--socket PATH]\n\
         \x20 nxt-client init      <bash|fish|zsh> [--model PATH] [--feedback PATH]\n"
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        process::exit(1);
    }

    match args[1].as_str() {
        "predict" => cmd_predict(&args[2..]),
        "record" => cmd_record(&args[2..]),
        "typeahead" => cmd_typeahead(&args[2..]),
        "daemon" => cmd_daemon(&args[2..]),
        "init" => cmd_init(&args[2..]),
        "-h" | "--help" => print_usage(),
        "-V" | "--version" => println!("nxt-client {}", env!("CARGO_PKG_VERSION")),
        other => {
            eprintln!("Unknown subcommand: {other}");
            print_usage();
            process::exit(2);
        }
    }
}

fn cmd_predict(args: &[String]) {
    let start = Instant::now();
    let mut model_path = default_model_path();
    let mut socket_path = default_socket_path();
    let mut cwd = String::new();
    let mut prev1 = String::new();
    let mut prev2 = String::new();
    let mut prev_exit: i32 = 0;
    let mut prefix = String::new();
    let mut k: usize = 3;
    let mut best_only = false;
    let mut show_scores = false;
    let mut json_out = false;
    let mut no_daemon = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--socket" if i + 1 < args.len() => {
                socket_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cwd" if i + 1 < args.len() => {
                cwd = args[i + 1].clone();
                i += 2;
            }
            "--prev" if i + 1 < args.len() => {
                prev1 = args[i + 1].clone();
                i += 2;
            }
            "--prev2" if i + 1 < args.len() => {
                prev2 = args[i + 1].clone();
                i += 2;
            }
            "--exit" if i + 1 < args.len() => {
                prev_exit = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--prefix" if i + 1 < args.len() => {
                prefix = args[i + 1].clone();
                i += 2;
            }
            "--k" | "-k" if i + 1 < args.len() => {
                k = args[i + 1].parse().unwrap_or(3).max(1);
                i += 2;
            }
            "--best" => {
                best_only = true;
                k = 1;
                i += 1;
            }
            "--scores" => {
                show_scores = true;
                i += 1;
            }
            "--json" => {
                json_out = true;
                i += 1;
            }
            "--no-daemon" => {
                no_daemon = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let mut via_daemon = false;
    let preds = if !no_daemon {
        let req = DaemonRequest::Predict {
            cwd: cwd.clone(),
            prev1: prev1.clone(),
            prev2: prev2.clone(),
            exit: prev_exit,
            prefix: prefix.clone(),
            k,
        };
        if let Ok(resp) = send_request(&socket_path, &req) {
            via_daemon = true;
            resp.predictions
        } else {
            match StatModel::load(&model_path) {
                Ok(m) => m.predict(&cwd, &prev1, &prev2, prev_exit, &prefix, k),
                Err(_) => Vec::new(),
            }
        }
    } else {
        match StatModel::load(&model_path) {
            Ok(m) => m.predict(&cwd, &prev1, &prev2, prev_exit, &prefix, k),
            Err(_) => Vec::new(),
        }
    };

    let elapsed_us = start.elapsed().as_micros();

    if json_out {
        let out = PredictJsonOutput {
            latency_us: elapsed_us,
            via_daemon,
            predictions: preds,
        };
        if let Ok(s) = serde_json::to_string(&out) {
            println!("{s}");
        }
        return;
    }

    if best_only {
        if let Some(first) = preds.first() {
            println!("{}", first.command);
        }
        return;
    }

    for (idx, p) in preds.iter().enumerate() {
        if show_scores {
            println!("{}. {}  (score={:.4})", idx + 1, p.command, p.score);
        } else {
            println!("{}", p.command);
        }
    }
    if show_scores {
        let mode = if via_daemon { "daemon" } else { "direct" };
        eprintln!("({:.2} ms, {mode})", elapsed_us as f64 / 1000.0);
    }
}

fn cmd_record(args: &[String]) {
    let mut model_path = default_model_path();
    let mut feedback_path = default_feedback_path();
    let mut socket_path = default_socket_path();
    let mut cmd = String::new();
    let mut cwd = String::new();
    let mut prev1 = String::new();
    let mut prev2 = String::new();
    let mut prev_exit: i32 = 0;
    let mut suggested = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--feedback" if i + 1 < args.len() => {
                feedback_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--socket" if i + 1 < args.len() => {
                socket_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cmd" if i + 1 < args.len() => {
                cmd = args[i + 1].clone();
                i += 2;
            }
            "--cwd" if i + 1 < args.len() => {
                cwd = args[i + 1].clone();
                i += 2;
            }
            "--prev" if i + 1 < args.len() => {
                prev1 = args[i + 1].clone();
                i += 2;
            }
            "--prev2" if i + 1 < args.len() => {
                prev2 = args[i + 1].clone();
                i += 2;
            }
            "--exit" if i + 1 < args.len() => {
                prev_exit = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--suggested" if i + 1 < args.len() => {
                suggested = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }

    if cmd.trim().is_empty() {
        return;
    }

    // Prefer in-memory daemon update if running
    let req = DaemonRequest::Record {
        cmd: cmd.clone(),
        cwd: cwd.clone(),
        prev1: prev1.clone(),
        prev2: prev2.clone(),
        exit: prev_exit,
        suggested: suggested.clone(),
    };
    if send_request(&socket_path, &req).is_ok() {
        return;
    }

    let mut model = StatModel::load(&model_path).unwrap_or_default();
    model.record_with_feedback(
        &cmd,
        &cwd,
        &prev1,
        &prev2,
        prev_exit,
        &suggested,
        Some(&feedback_path),
    );
    if let Err(err) = model.save(&model_path) {
        eprintln!("nxt-client record error: {err}");
        process::exit(1);
    }
}

fn cmd_typeahead(args: &[String]) {
    let mut model_path = default_model_path();
    let mut socket_path = default_socket_path();
    let mut cwd = String::new();
    let mut prev1 = String::new();
    let mut prev2 = String::new();
    let mut prev_exit: i32 = 0;
    let mut prefix = String::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--socket" if i + 1 < args.len() => {
                socket_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cwd" if i + 1 < args.len() => {
                cwd = args[i + 1].clone();
                i += 2;
            }
            "--prev" if i + 1 < args.len() => {
                prev1 = args[i + 1].clone();
                i += 2;
            }
            "--prev2" if i + 1 < args.len() => {
                prev2 = args[i + 1].clone();
                i += 2;
            }
            "--exit" if i + 1 < args.len() => {
                prev_exit = args[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "--prefix" if i + 1 < args.len() => {
                prefix = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }

    match typeahead::run_typeahead(
        &model_path,
        &socket_path,
        &cwd,
        &prev1,
        &prev2,
        prev_exit,
        &prefix,
    ) {
        Ok(chosen) => println!("{chosen}"),
        Err(err) => {
            eprintln!("nxt-client typeahead error: {err}");
            println!("{prefix}");
        }
    }
}

fn cmd_daemon(args: &[String]) {
    let mut model_path = default_model_path();
    let mut feedback_path = default_feedback_path();
    let mut socket_path = default_socket_path();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--feedback" if i + 1 < args.len() => {
                feedback_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--socket" if i + 1 < args.len() => {
                socket_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    if let Err(err) = run_daemon(&model_path, &socket_path, Some(&feedback_path)) {
        eprintln!("nxt-client daemon error: {err}");
        process::exit(1);
    }
}

fn cmd_init(args: &[String]) {
    if args.is_empty() {
        eprintln!("Usage: nxt-client init <bash|fish|zsh> [--model PATH] [--feedback PATH]");
        process::exit(2);
    }
    let shell_name = args[0].as_str();
    let mut model_path = default_model_path();
    let mut feedback_path = default_feedback_path();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" | "-m" if i + 1 < args.len() => {
                model_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--feedback" if i + 1 < args.len() => {
                feedback_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let bin_path = env::current_exe()
        .ok()
        .and_then(|p| p.to_str().map(|s| s.to_string()))
        .unwrap_or_else(|| "nxt-client".to_string());
    let model_str = model_path.to_string_lossy().to_string();
    let feedback_str = feedback_path.to_string_lossy().to_string();

    let script = match shell_name {
        "bash" => shell::bash_init(&bin_path, &model_str, &feedback_str),
        "fish" => shell::fish_init(&bin_path, &model_str, &feedback_str),
        "zsh" => shell::zsh_init(&bin_path, &model_str, &feedback_str),
        other => {
            eprintln!("Unsupported shell '{other}'. Use bash, fish, or zsh.");
            process::exit(2);
        }
    };
    print!("{script}");
}
