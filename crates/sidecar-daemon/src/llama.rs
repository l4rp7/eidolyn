//! Live `llama-server` supervisor & HTTP `/completion` client for Gemma 4 E2B (Apache 2.0, NO fallback model).

use sidecar_proto::escape_json;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Gemma4RuntimeConfig {
    pub llama_server_bin: String,
    pub model_gguf_path: String,
    pub mmproj_audio_path: Option<String>,
    pub port: u16,
    pub parallel_slots: usize,
    pub cache_ram_mb: usize,
}

impl Gemma4RuntimeConfig {
    /// Exact verified CLI flags for Gemma 4 E2B (~1.9 GB active VRAM via PLE CPU offload + host-RAM KV cache).
    pub fn build_cli_args(&self) -> Vec<String> {
        let mut args = vec![
            "-m".into(),
            self.model_gguf_path.clone(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            self.port.to_string(),
            "-ot".into(),
            r"per_layer_token_embd\.weight=CPU".into(),
            "-lm".into(),
            "mmap".into(),
            "-lzm".into(),
            "on".into(),
            "-ctk".into(),
            "q8_0".into(),
            "-ctv".into(),
            "q8_0".into(),
            "--cache-ram".into(),
            self.cache_ram_mb.to_string(),
            "--reasoning".into(),
            "off".into(),
            "--reasoning-budget".into(),
            "0".into(),
            "-np".into(),
            self.parallel_slots.to_string(),
            "-c".into(),
            (self.parallel_slots * 2048).to_string(),
        ];
        if let Some(ref mm) = self.mmproj_audio_path {
            args.push("--mmproj".into());
            args.push(mm.clone());
        }
        args
    }

    pub fn spawn_supervisor(&self) -> Result<Child, String> {
        Command::new(&self.llama_server_bin)
            .args(self.build_cli_args())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("failed to spawn {}: {}", self.llama_server_bin, e))
    }

    /// Sends a `n_predict=0` Zone-A prefill request to warm a specific VRAM KV slot at 15m proximity.
    pub fn warm_kv_slot(&self, slot_id: usize, zone_a_prefix: &str) -> Result<(), String> {
        let body = format!(
            r#"{{"prompt":"{}","n_predict":0,"cache_prompt":true,"id_slot":{}}}"#,
            escape_json(zone_a_prefix),
            slot_id
        );
        self.post_completion(&body).map(|_| ())
    }

    /// Sends a grammar-constrained completion request to `llama-server` on the assigned KV slot.
    pub fn complete_with_grammar(
        &self,
        slot_id: usize,
        full_prompt: &str,
        gbnf_grammar: &str,
        max_tokens: usize,
    ) -> Result<String, String> {
        let body = format!(
            r#"{{"prompt":"{}","n_predict":{},"temperature":0.7,"cache_prompt":true,"id_slot":{},"grammar":"{}"}}"#,
            escape_json(full_prompt),
            max_tokens,
            slot_id,
            escape_json(gbnf_grammar)
        );
        self.post_completion(&body)
    }

    fn post_completion(&self, json_body: &str) -> Result<String, String> {
        let addr = format!("127.0.0.1:{}", self.port);
        let mut stream = TcpStream::connect(&addr)
            .map_err(|e| format!("llama-server unreachable on {}: {}", addr, e))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
        let req = format!(
            "POST /completion HTTP/1.1\r\nHost: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            addr,
            json_body.len(),
            json_body
        );
        stream.write_all(req.as_bytes()).map_err(|e| e.to_string())?;
        stream.flush().map_err(|e| e.to_string())?;

        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        // Skip HTTP headers
        loop {
            line.clear();
            let n = reader.read_line(&mut line).map_err(|e| e.to_string())?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
        }
        let mut body = String::new();
        for l in reader.lines().flatten() {
            body.push_str(&l);
        }
        Ok(body)
    }
}
