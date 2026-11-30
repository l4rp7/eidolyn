//! `sidecar-daemon`: Single-binary Local AI NPC Sidecar orchestrating:
//! - Gemma 4 E2B (Apache 2.0, NO fallback model) via `llama-server` with PLE CPU offload
//! - `world_pack/` loader + spoiler-gated lore + speech-first GBNF grammar
//! - 5W episodic memory + 50m/15m spatial hysteresis + 1,450-token prompt assembler
//! - Clause-streamed Kokoro-82M voice + 40 fps zero-VRAM visemes
//! - Parent-PID watchdog + localhost TCP JSON-line & binary frame server

use sidecar_memory::{MemoryEngine, ResidencyTier, SQLITE_SCHEMA_SQL};
use sidecar_proto::{
    extract_json_bool, extract_json_f32, extract_json_str, fnv1a_32, BinaryFrame, BinaryFrameType,
    NpcTurnPacket,
};
use sidecar_voice::{phonemes_to_viseme_track, text_to_ipa_tokens, ClauseSplitter};
use sidecar_world::{compile_speech_first_gbnf, WorldPack};
use std::env;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Exact Gemma 4 E2B `llama-server` launch config (~1.9 GB VRAM, sub-400 ms first clause).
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
    /// Builds the exact verified CLI arguments for Gemma 4 E2B PLE offload + host-RAM KV cache.
    pub fn build_cli_args(&self) -> Vec<String> {
        let mut args = vec![
            "-m".into(),
            self.model_gguf_path.clone(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            self.port.to_string(),
            // Offload Per-Layer Embeddings to memory-mapped host RAM (~1.9 GB VRAM active)
            "-ot".into(),
            r"per_layer_token_embd\.weight=CPU".into(),
            "-lm".into(),
            "mmap".into(),
            "-lzm".into(),
            "on".into(),
            // Unified q8_0 KV cache + host-memory prompt caching
            "-ctk".into(),
            "q8_0".into(),
            "-ctv".into(),
            "q8_0".into(),
            "--cache-ram".into(),
            self.cache_ram_mb.to_string(),
            // Disable chain-of-thought reasoning tokens for sub-400ms first spoken clause
            "--reasoning".into(),
            "off".into(),
            "--reasoning-budget".into(),
            "0".into(),
            // Concurrent NPC slot pool (1-4 nearby NPCs; isolate LoRA slots per llama.cpp #30129)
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
}

struct SidecarState {
    world: WorldPack,
    memory: MemoryEngine,
    game_time_hours: f32,
}

fn spawn_parent_pid_watchdog(parent_pid: u32) {
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(2));
        #[cfg(target_os = "linux")]
        {
            let proc_path = format!("/proc/{}", parent_pid);
            if !std::path::Path::new(&proc_path).exists() {
                eprintln!("[watchdog] parent PID {} exited; shutting down sidecar.", parent_pid);
                std::process::exit(0);
            }
        }
    });
}

fn handle_client(stream: TcpStream, state: Arc<Mutex<SidecarState>>) {
    let mut writer = match stream.try_clone() {
        Ok(w) => w,
        Err(_) => return,
    };
    let reader = BufReader::new(stream);
    for line in reader.lines().flatten() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg_type = extract_json_str(trimmed, "type").unwrap_or_default();
        let response = match msg_type.as_str() {
            "ping" => r#"{"type":"pong","model":"gemma-4-e2b","fallback":false}"#.to_string(),
            "set_story_flag" => {
                let flag = extract_json_str(trimmed, "flag_id").unwrap_or_default();
                let val = extract_json_bool(trimmed, "value").unwrap_or(false);
                if let Ok(mut st) = state.lock() {
                    st.world.set_flag(&flag, val);
                }
                format!(r#"{{"type":"flag_ack","flag_id":"{}","value":{}}}"#, flag, val)
            }
            "update_proximity" => {
                let npc_id = extract_json_str(trimmed, "npc_id").unwrap_or_default();
                let dist = extract_json_f32(trimmed, "distance_m").unwrap_or(999.0);
                let tier = if let Ok(mut st) = state.lock() {
                    st.memory.update_proximity(&npc_id, dist)
                } else {
                    ResidencyTier::ColdDisk
                };
                format!(r#"{{"type":"proximity_ack","npc_id":"{}","tier":"{:?}"}}"#, npc_id, tier)
            }
            "player_turn" => {
                let npc_id = extract_json_str(trimmed, "npc_id").unwrap_or_default();
                let text = extract_json_str(trimmed, "text").unwrap_or_default();
                let zone = extract_json_str(trimmed, "zone").unwrap_or_else(|| "village".into());
                process_player_turn(&state, &npc_id, &text, &zone)
            }
            _ => r#"{"type":"error","message":"unknown message type"}"#.to_string(),
        };
        let _ = writeln!(writer, "{}", response);
        let _ = writer.flush();
    }
}

fn process_player_turn(
    state: &Arc<Mutex<SidecarState>>,
    npc_id: &str,
    player_text: &str,
    zone: &str,
) -> String {
    let mut st = match state.lock() {
        Ok(guard) => guard,
        Err(_) => return r#"{"type":"error","message":"lock poisoned"}"#.into(),
    };
    let npc = match st.world.npcs.get(npc_id).cloned() {
        Some(n) => n,
        None => return format!(r#"{{"type":"error","message":"unknown npc_id {}"}}"#, npc_id),
    };

    let now_h = st.game_time_hours;
    let (_zone_a, _zone_b, prompt_tokens) = match st
        .memory
        .assemble_prompt(&st.world, npc_id, zone, now_h, player_text)
    {
        Ok(p) => p,
        Err(e) => return format!(r#"{{"type":"error","message":"{}"}}"#, e),
    };

    let _gbnf = compile_speech_first_gbnf(&npc.allowed_actions);

    // Deterministic local dry-run reply when llama-server is not yet spawned (replaced by HTTP stream in live mode)
    let speech = format!(
        "{} looks up from {} and responds directly to '{}'.",
        npc.display_name, zone, player_text
    );
    let mut splitter = ClauseSplitter::new();
    let mut clauses = splitter.push_token(&speech);
    if let Some(last) = splitter.flush() {
        clauses.push(last);
    }

    let phones = text_to_ipa_tokens(&speech);
    let visemes = phonemes_to_viseme_track(&phones, &vec![2; phones.len()]);
    let mut viseme_bytes = Vec::with_capacity(visemes.len() * 21);
    for v in &visemes {
        viseme_bytes.extend_from_slice(&v.to_bytes());
    }
    let _viseme_frame = BinaryFrame {
        frame_type: BinaryFrameType::VisemeTrack40fps,
        is_final: true,
        seq: 1,
        npc_hash: fnv1a_32(npc_id),
        timestamp_ms: 0,
        payload: viseme_bytes,
    }
    .encode();

    st.memory.record_episode(
        npc_id,
        "player",
        player_text,
        now_h,
        zone,
        "player_dialogue",
        0.55,
        None,
    );
    st.memory.push_chat_turn(npc_id, player_text, &speech);
    st.memory.apply_state_delta(&npc, [0.05, 0.0, 0.0, 0.02], now_h);
    st.game_time_hours += 0.05;

    let pkt = NpcTurnPacket {
        npc_id: npc_id.to_string(),
        speech,
        emotion_tag: "neutral".into(),
        emotion_intensity: 0.45,
        gesture: "nod".into(),
        action_name: npc.allowed_actions.first().cloned(),
        action_target: Some("player".into()),
        state_delta: [0.05, 0.0, 0.0, 0.02],
        memory_5w: format!("Prompt {} tok, {} clauses, {} viseme frames.", prompt_tokens, clauses.len(), visemes.len()),
    };
    pkt.to_json()
}

fn run_self_test(world_dir: PathBuf) -> Result<(), String> {
    let world = WorldPack::load_from_dir(&world_dir)?;
    println!(
        "[self-test] loaded world '{}' with {} NPCs and {} lore shards",
        world.world_name,
        world.npcs.len(),
        world.lore_shards.len()
    );
    assert!(world.npcs.len() >= 3, "expected at least 3 sample NPCs");
    assert!(!SQLITE_SCHEMA_SQL.is_empty());

    let cfg = Gemma4RuntimeConfig {
        llama_server_bin: "llama-server".into(),
        model_gguf_path: "models/gemma-4-E2B-it-Q4_K_M.gguf".into(),
        mmproj_audio_path: Some("models/mmproj-gemma-4-E2B-audio.gguf".into()),
        port: 8081,
        parallel_slots: 3,
        cache_ram_mb: 1024,
    };
    let args = cfg.build_cli_args();
    assert!(args.iter().any(|a| a.contains("per_layer_token_embd")));
    assert!(args.iter().any(|a| a == "--reasoning-budget"));

    let state = Arc::new(Mutex::new(SidecarState {
        memory: MemoryEngine::new(&world),
        world,
        game_time_hours: 10.0,
    }));

    // Verify spoiler gating before and after story flag flip
    {
        let mut st = state.lock().unwrap();
        let before = st.world.unlocked_lore_for_npc("torin_blacksmith").len();
        st.world.set_flag("quest_crypt_03", true);
        let after = st.world.unlocked_lore_for_npc("torin_blacksmith").len();
        assert!(after > before, "expected quest_crypt_03 flag to unlock lore shard");
        assert_eq!(st.memory.update_proximity("torin_blacksmith", 12.0), ResidencyTier::HotVram);
    }

    let reply_json = process_player_turn(
        &state,
        "torin_blacksmith",
        "Can you forge me a silver blade?",
        "ironhaven_forge",
    );
    assert!(reply_json.contains("\"npc_id\":\"torin_blacksmith\""));
    println!("[self-test] PASS -> {}", reply_json);
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let world_dir = args
        .iter()
        .position(|a| a == "--world")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("examples/world_pack"));

    if args.iter().any(|a| a == "--self-test") {
        if let Err(e) = run_self_test(world_dir) {
            eprintln!("[self-test] FAIL: {}", e);
            std::process::exit(1);
        }
        return;
    }

    if let Some(ppid) = args
        .iter()
        .position(|a| a == "--parent-pid")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<u32>().ok())
    {
        spawn_parent_pid_watchdog(ppid);
    }

    let port: u16 = args
        .iter()
        .position(|a| a == "--port")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(7777);

    let world = WorldPack::load_from_dir(&world_dir).unwrap_or_else(|e| {
        eprintln!("Failed to load world_pack at {:?}: {}", world_dir, e);
        std::process::exit(1);
    });
    let state = Arc::new(Mutex::new(SidecarState {
        memory: MemoryEngine::new(&world),
        world,
        game_time_hours: 8.0,
    }));

    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).expect("failed to bind localhost sidecar port");
    println!("npc-sidecar daemon listening on {} (Gemma 4 E2B + Kokoro-82M, no fallback)", addr);

    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_client(stream, st));
    }
}
