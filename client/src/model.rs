use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

pub const MODEL_FORMAT_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarkovWeights {
    #[serde(default = "default_trigram")]
    pub trigram: f64,
    #[serde(default = "default_bigram")]
    pub bigram: f64,
    #[serde(default = "default_exit_bigram")]
    pub exit_bigram: f64,
    #[serde(default = "default_cwd")]
    pub cwd: f64,
    #[serde(default = "default_global")]
    pub global_frecency: f64,
}

fn default_trigram() -> f64 {
    0.40
}
fn default_bigram() -> f64 {
    0.30
}
fn default_exit_bigram() -> f64 {
    0.12
}
fn default_cwd() -> f64 {
    0.12
}
fn default_global() -> f64 {
    0.06
}

impl Default for MarkovWeights {
    fn default() -> Self {
        Self {
            trigram: default_trigram(),
            bigram: default_bigram(),
            exit_bigram: default_exit_bigram(),
            cwd: default_cwd(),
            global_frecency: default_global(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StatModel {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub total_events: u64,
    #[serde(default = "default_decay")]
    pub decay: f64,
    #[serde(default = "default_max_per_ctx")]
    pub max_per_context: usize,
    #[serde(default = "default_max_global")]
    pub max_global: usize,
    #[serde(default)]
    pub weights: MarkovWeights,
    #[serde(default)]
    pub global: HashMap<String, f64>,
    #[serde(default)]
    pub bigram: HashMap<String, HashMap<String, f64>>,
    #[serde(default)]
    pub trigram: HashMap<String, HashMap<String, f64>>,
    #[serde(default)]
    pub exit_bigram: HashMap<String, HashMap<String, f64>>,
    #[serde(default)]
    pub cwd: HashMap<String, HashMap<String, f64>>,
}

fn default_version() -> u32 {
    MODEL_FORMAT_VERSION
}
fn default_decay() -> f64 {
    0.9995
}
fn default_max_per_ctx() -> usize {
    25
}
fn default_max_global() -> usize {
    5000
}

impl Default for StatModel {
    fn default() -> Self {
        Self {
            version: MODEL_FORMAT_VERSION,
            total_events: 0,
            decay: default_decay(),
            max_per_context: default_max_per_ctx(),
            max_global: default_max_global(),
            weights: MarkovWeights::default(),
            global: HashMap::new(),
            bigram: HashMap::new(),
            trigram: HashMap::new(),
            exit_bigram: HashMap::new(),
            cwd: HashMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prediction {
    pub command: String,
    pub score: f64,
}

#[derive(Debug, Serialize)]
struct FeedbackEntry<'a> {
    timestamp_ms: u128,
    cwd: &'a str,
    prev1: &'a str,
    exit_code: i32,
    suggested: &'a str,
    actual: &'a str,
    accepted: bool,
}

pub fn normalize_home_path(input: &str) -> String {
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() && input.starts_with(&home) {
            let rest = &input[home.len()..];
            if rest.is_empty() || rest.starts_with('/') {
                return format!("~{}", rest);
            }
        }
    }
    input.to_string()
}

pub fn normalize_cwd(cwd: &str) -> String {
    let norm = normalize_home_path(cwd.trim());
    let trimmed = norm.trim_end_matches('/');
    if trimmed.is_empty() {
        "~".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Fast client-side safety guard so online recording never stores obvious secrets.
pub fn is_sensitive_command(cmd: &str) -> bool {
    let trimmed = cmd.trim();
    if trimmed.len() < 2 || trimmed.len() > 512 {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    for prefix in ["export ", "passwd", "ssh-add", "gpg ", "history"] {
        if lower.starts_with(prefix) {
            return true;
        }
    }
    for marker in [
        "api_key=",
        "apikey=",
        "secret=",
        "password=",
        "passwd=",
        "token=",
        "bearer ",
        "ghp_",
        "github_pat_",
        "sk-proj-",
        "sk-ant-",
        "akia",
    ] {
        if lower.contains(marker) {
            return true;
        }
    }
    false
}

fn fuzzy_tokens_match(cmd: &str, query: &str) -> bool {
    let cmd_lower = cmd.to_ascii_lowercase();
    let mut cursor = 0;
    for tok in query.split_whitespace() {
        let tok_lower = tok.to_ascii_lowercase();
        if let Some(pos) = cmd_lower[cursor..].find(&tok_lower) {
            cursor += pos + tok_lower.len();
        } else {
            return false;
        }
    }
    true
}

fn add_table_scores(
    scores: &mut HashMap<String, f64>,
    table: Option<&HashMap<String, f64>>,
    weight: f64,
    prefix: &str,
    fuzzy: bool,
) {
    if weight <= 0.0 {
        return;
    }
    let Some(bucket) = table else {
        return;
    };

    let matches = |cmd: &str| -> bool {
        if prefix.is_empty() {
            true
        } else if !fuzzy {
            cmd.starts_with(prefix)
        } else {
            fuzzy_tokens_match(cmd, prefix)
        }
    };

    let mut total = 0.0;
    for (cmd, &count) in bucket {
        if matches(cmd) {
            total += count;
        }
    }
    if total <= 0.0 {
        return;
    }
    for (cmd, &count) in bucket {
        if matches(cmd) {
            *scores.entry(cmd.clone()).or_insert(0.0) += weight * (count / total);
        }
    }
}

fn prune_bucket(bucket: &mut HashMap<String, f64>, max_len: usize) {
    if bucket.len() <= max_len {
        return;
    }
    let mut items: Vec<(String, f64)> = bucket.drain().collect();
    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items.truncate(max_len);
    for (k, v) in items {
        bucket.insert(k, v);
    }
}

fn penalize_entry(bucket: Option<&mut HashMap<String, f64>>, key: &str, factor: f64) {
    if let Some(b) = bucket {
        if let Some(val) = b.get_mut(key) {
            *val = (*val * factor).max(0.05);
        }
    }
}

impl StatModel {
    pub fn load(path: &Path) -> io::Result<Self> {
        let content = fs::read_to_string(path)?;
        serde_json::from_str(&content)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = path.with_extension("json.tmp");
        let serialized = serde_json::to_string(self)
            .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
        fs::write(&tmp_path, serialized)?;
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    fn score_candidates(
        &self,
        cwd: &str,
        prev1: &str,
        prev2: &str,
        prev_exit: i32,
        prefix: &str,
        k: usize,
        fuzzy: bool,
    ) -> Vec<Prediction> {
        let mut scores: HashMap<String, f64> = HashMap::new();

        if !prev2.is_empty() && !prev1.is_empty() {
            let tk = format!("{}\t{}", prev2, prev1);
            add_table_scores(
                &mut scores,
                self.trigram.get(&tk),
                self.weights.trigram,
                prefix,
                fuzzy,
            );
        }
        if !prev1.is_empty() {
            add_table_scores(
                &mut scores,
                self.bigram.get(prev1),
                self.weights.bigram,
                prefix,
                fuzzy,
            );
            let status = if prev_exit != 0 { "err" } else { "ok" };
            let ek = format!("{}\t{}", prev1, status);
            add_table_scores(
                &mut scores,
                self.exit_bigram.get(&ek),
                self.weights.exit_bigram,
                prefix,
                fuzzy,
            );
        }
        if !cwd.is_empty() {
            let ncwd = normalize_cwd(cwd);
            add_table_scores(
                &mut scores,
                self.cwd.get(&ncwd),
                self.weights.cwd,
                prefix,
                fuzzy,
            );
        }
        add_table_scores(
            &mut scores,
            Some(&self.global),
            self.weights.global_frecency,
            prefix,
            fuzzy,
        );

        let mut ranked: Vec<Prediction> = scores
            .into_iter()
            .map(|(command, score)| Prediction { command, score })
            .collect();
        ranked.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.command.cmp(&b.command))
        });
        ranked.truncate(k);
        ranked
    }

    pub fn predict(
        &self,
        cwd: &str,
        prev1: &str,
        prev2: &str,
        prev_exit: i32,
        prefix: &str,
        k: usize,
    ) -> Vec<Prediction> {
        let exact = self.score_candidates(cwd, prev1, prev2, prev_exit, prefix, k, false);
        if !exact.is_empty() || prefix.is_empty() {
            return exact;
        }
        // Fallback: token-order fuzzy match (e.g. "uv py" -> "uv run pytest -v")
        self.score_candidates(cwd, prev1, prev2, prev_exit, prefix, k, true)
    }

    /// Online update with closed-loop accept/reject feedback reinforcement.
    pub fn record_with_feedback(
        &mut self,
        cmd: &str,
        cwd: &str,
        prev1: &str,
        prev2: &str,
        prev_exit: i32,
        suggested: &str,
        feedback_log: Option<&Path>,
    ) {
        let clean = normalize_home_path(cmd.trim());
        if is_sensitive_command(&clean) {
            return;
        }
        let clean_sugg = normalize_home_path(suggested.trim());
        let has_suggestion = !clean_sugg.is_empty();
        let accepted = has_suggestion && clean_sugg == clean;

        // Accepted or corrected commands get stronger reinforcement (+2.0 vs passive +1.0)
        let weight = if has_suggestion { 2.0 } else { 1.0 };

        // If user edited/rejected the suggestion, gently downweight the wrong suggestion in this context
        if has_suggestion && !accepted {
            if !prev2.is_empty() && !prev1.is_empty() {
                let tk = format!("{}\t{}", prev2, prev1);
                penalize_entry(self.trigram.get_mut(&tk), &clean_sugg, 0.75);
            }
            if !prev1.is_empty() {
                penalize_entry(self.bigram.get_mut(prev1), &clean_sugg, 0.75);
                let status = if prev_exit != 0 { "err" } else { "ok" };
                let ek = format!("{}\t{}", prev1, status);
                penalize_entry(self.exit_bigram.get_mut(&ek), &clean_sugg, 0.75);
            }
            if !cwd.is_empty() {
                let ncwd = normalize_cwd(cwd);
                penalize_entry(self.cwd.get_mut(&ncwd), &clean_sugg, 0.85);
            }
        }

        self.total_events += 1;

        *self.global.entry(clean.clone()).or_insert(0.0) += weight;
        prune_bucket(&mut self.global, self.max_global);

        if !prev1.is_empty() {
            let b = self.bigram.entry(prev1.to_string()).or_default();
            *b.entry(clean.clone()).or_insert(0.0) += weight;
            prune_bucket(b, self.max_per_context);

            let status = if prev_exit != 0 { "err" } else { "ok" };
            let ek = format!("{}\t{}", prev1, status);
            let eb = self.exit_bigram.entry(ek).or_default();
            *eb.entry(clean.clone()).or_insert(0.0) += weight;
            prune_bucket(eb, self.max_per_context);
        }

        if !prev2.is_empty() && !prev1.is_empty() {
            let tk = format!("{}\t{}", prev2, prev1);
            let tb = self.trigram.entry(tk).or_default();
            *tb.entry(clean.clone()).or_insert(0.0) += weight;
            prune_bucket(tb, self.max_per_context);
        }

        if !cwd.is_empty() {
            let ncwd = normalize_cwd(cwd);
            let cb = self.cwd.entry(ncwd).or_default();
            *cb.entry(clean.clone()).or_insert(0.0) += weight;
            prune_bucket(cb, self.max_per_context);
        }

        if has_suggestion {
            if let Some(log_path) = feedback_log {
                let _ = append_feedback_log(
                    log_path,
                    &normalize_cwd(cwd),
                    prev1,
                    prev_exit,
                    &clean_sugg,
                    &clean,
                    accepted,
                );
            }
        }
    }
}

fn append_feedback_log(
    path: &Path,
    cwd: &str,
    prev1: &str,
    exit_code: i32,
    suggested: &str,
    actual: &str,
    accepted: bool,
) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let entry = FeedbackEntry {
        timestamp_ms: ts_ms,
        cwd,
        prev1,
        exit_code,
        suggested,
        actual,
        accepted,
    };
    let line = serde_json::to_string(&entry)
        .map_err(|e| io::Error::new(io::ErrorKind::Other, e))?;
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(file, "{line}")?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_record_and_predict_with_exit_and_fuzzy_prefix() {
        let mut m = StatModel::default();
        for _ in 0..3 {
            m.record_with_feedback("git diff", "~/proj", "pytest", "", 1, "", None);
            m.record_with_feedback("git add .", "~/proj", "pytest", "", 0, "", None);
            m.record_with_feedback("uv run pytest -v", "~/proj", "git add .", "pytest", 0, "", None);
        }

        let err_preds = m.predict("~/proj", "pytest", "", 1, "", 3);
        assert_eq!(err_preds[0].command, "git diff");

        let ok_preds = m.predict("~/proj", "pytest", "", 0, "", 3);
        assert_eq!(ok_preds[0].command, "git add .");

        // Fuzzy token fallback: "uv py" -> "uv run pytest -v"
        let fuzzy_preds = m.predict("~/proj", "git add .", "pytest", 0, "uv py", 1);
        assert_eq!(fuzzy_preds[0].command, "uv run pytest -v");
    }

    #[test]
    fn test_closed_loop_feedback_penalizes_rejected_and_boosts_actual() {
        let mut m = StatModel::default();
        m.record_with_feedback("git push", "~/proj", "git status", "", 0, "", None);
        m.record_with_feedback("git push", "~/proj", "git status", "", 0, "", None);

        // User was suggested "git push", rejected it, and ran "git diff" instead
        m.record_with_feedback("git diff", "~/proj", "git status", "", 0, "git push", None);

        let preds = m.predict("~/proj", "git status", "", 0, "", 2);
        assert_eq!(preds[0].command, "git diff");
    }

    #[test]
    fn test_sensitive_command_ignored() {
        let mut m = StatModel::default();
        m.record_with_feedback(
            "OPENAI_API_KEY=sk-proj-1234567890 python app.py",
            "~",
            "",
            "",
            0,
            "",
            None,
        );
        m.record_with_feedback("export SECRET=123", "~", "", "", 0, "", None);
        assert_eq!(m.total_events, 0);
        assert!(m.global.is_empty());
    }
}
