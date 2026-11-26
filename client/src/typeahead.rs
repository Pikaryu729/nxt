use crate::daemon::{send_request, DaemonRequest};
use crate::model::{Prediction, StatModel};
use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::time::Instant;

struct RawTermGuard {
    fd: i32,
    orig: libc::termios,
}

impl RawTermGuard {
    fn enter(fd: i32) -> io::Result<Self> {
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut orig) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut raw = orig;
        unsafe { libc::cfmakeraw(&mut raw) };
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &raw) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { fd, orig })
    }
}

impl Drop for RawTermGuard {
    fn drop(&mut self) {
        unsafe {
            libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
        }
    }
}

fn fetch_predictions(
    socket_path: &Path,
    fallback_model: &Option<StatModel>,
    cwd: &str,
    prev1: &str,
    prev2: &str,
    prev_exit: i32,
    prefix: &str,
    k: usize,
) -> (Vec<Prediction>, u128) {
    let start = Instant::now();
    let req = DaemonRequest::Predict {
        cwd: cwd.to_string(),
        prev1: prev1.to_string(),
        prev2: prev2.to_string(),
        exit: prev_exit,
        prefix: prefix.to_string(),
        k,
    };
    if let Ok(resp) = send_request(socket_path, &req) {
        return (resp.predictions, start.elapsed().as_micros());
    }
    if let Some(m) = fallback_model {
        let preds = m.predict(cwd, prev1, prev2, prev_exit, prefix, k);
        return (preds, start.elapsed().as_micros());
    }
    (Vec::new(), 0)
}

fn render_drawer(
    tty: &mut impl Write,
    buffer: &str,
    preds: &[Prediction],
    selected: usize,
    latency_us: u128,
    prev_lines: usize,
) -> io::Result<usize> {
    // Move cursor back to top of our inline drawer and clear below
    if prev_lines > 0 {
        write!(tty, "\x1b[{}A", prev_lines)?;
    }
    write!(tty, "\r\x1b[J")?;

    // Compute dimmed ghost text suffix when selected candidate extends the typed buffer
    let ghost_suffix = preds
        .get(selected)
        .and_then(|p| p.command.strip_prefix(buffer))
        .unwrap_or("");

    // Line 0: prompt + live buffer + dimmed ghost text
    write!(
        tty,
        "\x1b[36mnxt>\x1b[0m {buffer}\x1b[90m{ghost_suffix}\x1b[0m  \x1b[90m({:.2}ms | Tab/→ accept, ↑↓ pick, Enter run, Esc cancel)\x1b[0m\r\n",
        latency_us as f64 / 1000.0
    )?;

    let mut lines = 1usize;
    if preds.is_empty() {
        write!(tty, "  \x1b[90m(no matching suggestions)\x1b[0m\r\n")?;
        lines += 1;
    } else {
        for (idx, p) in preds.iter().enumerate() {
            if idx == selected {
                write!(
                    tty,
                    "  \x1b[1;32m▸ {}\x1b[0m  \x1b[90m({:.2})\x1b[0m\r\n",
                    p.command, p.score
                )?;
            } else {
                write!(
                    tty,
                    "    \x1b[90m{}  ({:.2})\x1b[0m\r\n",
                    p.command, p.score
                )?;
            }
            lines += 1;
        }
    }

    // Place cursor back on the input line right after the typed buffer
    write!(tty, "\x1b[{}A\r\x1b[{}C", lines, 5 + buffer.chars().count())?;
    tty.flush()?;
    Ok(lines)
}

fn clear_drawer(tty: &mut impl Write) -> io::Result<()> {
    write!(tty, "\r\x1b[J")?;
    tty.flush()
}

/// Interactive inline live-typeahead drawer rendered on /dev/tty.
/// Returns the final command string to insert into the shell's READLINE_LINE.
pub fn run_typeahead(
    model_path: &Path,
    socket_path: &Path,
    cwd: &str,
    prev1: &str,
    prev2: &str,
    prev_exit: i32,
    initial_buffer: &str,
) -> io::Result<String> {
    let fallback_model = if send_request(socket_path, &DaemonRequest::Ping).is_ok() {
        None
    } else {
        StatModel::load(model_path).ok()
    };

    let mut tty = OpenOptions::new().read(true).write(true).open("/dev/tty")?;
    let _guard = RawTermGuard::enter(tty.as_raw_fd())?;

    let mut buffer = initial_buffer.to_string();
    let mut selected: usize = 0;

    // Move to a fresh line below the current prompt
    write!(tty, "\r\n")?;
    tty.flush()?;

    let mut byte_buf = [0u8; 8];
    let result = loop {
        let (preds, lat_us) = fetch_predictions(
            socket_path,
            &fallback_model,
            cwd,
            prev1,
            prev2,
            prev_exit,
            &buffer,
            5,
        );
        if selected >= preds.len() {
            selected = 0;
        }
        // Cursor is currently on line 0 (input line), so prev_lines for redraw is 0
        let _ = render_drawer(&mut tty, &buffer, &preds, selected, lat_us, 0)?;

        let n = tty.read(&mut byte_buf)?;
        if n == 0 {
            break initial_buffer.to_string();
        }
        match byte_buf[0] {
            // Enter (\r or \n): accept selected suggestion if buffer is empty or matches, else buffer
            b'\r' | b'\n' => {
                if let Some(p) = preds.get(selected) {
                    if buffer.is_empty() || p.command.starts_with(&buffer) {
                        break p.command.clone();
                    }
                }
                break buffer;
            }
            // Ctrl+C or Ctrl+G: cancel and restore original buffer
            3 | 7 => break initial_buffer.to_string(),
            // Tab: fill selected candidate into buffer
            b'\t' => {
                if let Some(p) = preds.get(selected) {
                    buffer = p.command.clone();
                }
            }
            // Backspace (DEL 127 or BS 8)
            127 | 8 => {
                buffer.pop();
                selected = 0;
            }
            // Ctrl+U: clear buffer
            21 => {
                buffer.clear();
                selected = 0;
            }
            // Ctrl+P / Ctrl+N: move selection up / down
            16 => {
                if !preds.is_empty() {
                    selected = if selected == 0 { preds.len() - 1 } else { selected - 1 };
                }
            }
            14 => {
                if !preds.is_empty() {
                    selected = (selected + 1) % preds.len();
                }
            }
            // Escape sequence (arrows or bare Esc)
            27 => {
                if n == 1 {
                    break initial_buffer.to_string();
                }
                if n >= 3 && byte_buf[1] == b'[' {
                    match byte_buf[2] {
                        b'A' => {
                            // Up arrow
                            if !preds.is_empty() {
                                selected = if selected == 0 { preds.len() - 1 } else { selected - 1 };
                            }
                        }
                        b'B' => {
                            // Down arrow
                            if !preds.is_empty() {
                                selected = (selected + 1) % preds.len();
                            }
                        }
                        b'C' => {
                            // Right arrow: accept ghost text into buffer
                            if let Some(p) = preds.get(selected) {
                                buffer = p.command.clone();
                            }
                        }
                        _ => {}
                    }
                }
            }
            // Printable UTF-8 / ASCII characters
            b if b >= 32 => {
                if let Ok(s) = std::str::from_utf8(&byte_buf[..n]) {
                    buffer.push_str(s);
                    selected = 0;
                }
            }
            _ => {}
        }
    };

    clear_drawer(&mut tty)?;
    // Move back up to the shell prompt line
    write!(tty, "\x1b[1A")?;
    tty.flush()?;

    Ok(result)
}
