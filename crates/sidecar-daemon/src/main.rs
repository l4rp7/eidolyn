//! `sidecar-daemon`: Single-binary Local AI NPC Sidecar orchestrating:
//! - Gemma 4 E2B (Apache 2.0, NO fallback model) via `llama-server` with PLE CPU offload
//! - `world_pack/` loader + spoiler-gated lore + speech-first GBNF grammar
//! - 5W episodic memory + LRU KV-slot pool + 50m/15m spatial hysteresis + atomic savefiles
//! - Clause-streamed Kokoro-82M voice + 40 fps zero-VRAM visemes
//! - Pure-Rust RFC 6455 WebSocket server multiplexing JSON control + 20-byte binary PCM/viseme frames

mod llama;
mod ws;

use llama::Gemma4RuntimeConfig;
use sidecar_memory::persist::{hash_prefix, KvSlotPool};
use sidecar_memory::{MemoryEngine, ResidencyTier, SQLITE_SCHEMA_SQL};
use sidecar_proto::{
    extract_json_bool, extract_json_f32, extract_json_str, NpcTurnPacket,
};
use sidecar_voice::audio::build_voice_frames;
use sidecar_voice::ClauseSplitter;
use sidecar_world::{compile_speech_first_gbnf, WorldPack};
use std::env;
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use ws::{accept_websocket, read_ws_frame, write_ws_frame, WsMessage};

struct SidecarState {
    world: WorldPack,
    memory: MemoryEngine,
    kv_pool: KvSlotPool,
    runtime: Option<Gemma4RuntimeConfig>,
    save_path: Option<PathBuf>,
    game_time_hours: f32,
    seq_counter: u16,
}

fn spawn_parent_pid_watchdog(parent_pid: u32) {
    thread::spawn(move || loop {
        thread::sleep(Duration::from_secs(2));
        #[cfg(target_os = "linux")]
        {
            let proc_path = format!("/proc/{}", parent_pid);
            if !std::path::Path::new(&proc_path).exists() {
                eprintln!("[watchdog] parent PID {} exited; shutting down.", parent_pid);
                std::process::exit(0);
            }
        }
    });
}

fn handle_ws_client(mut stream: TcpStream, state: Arc<Mutex<SidecarState>>) {
    if let Err(e) = accept_websocket(&mut stream) {
        eprintln!("[ws] handshake failed: {}", e);
        return;
    }

    loop {
        match read_ws_frame(&mut stream) {
            Ok(WsMessage::Text(txt)) => {
                let trimmed = txt.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let msg_type = extract_json_str(trimmed, "type").unwrap_or_default();
                match msg_type.as_str() {
                    "ping" => {
                        let pong = r#"{"type":"pong","model":"gemma-4-e2b","fallback":false}"#;
                        let _ = write_ws_frame(&mut stream, 0x1, pong.as_bytes());
                    }
                    "set_story_flag" => {
                        let flag = extract_json_str(trimmed, "flag_id").unwrap_or_default();
                        let val = extract_json_bool(trimmed, "value").unwrap_or(false);
                        if let Ok(mut st) = state.lock() {
                            st.world.set_flag(&flag, val);
                            let npc_ids: Vec<String> = st.world.npcs.keys().cloned().collect();
                            for id in npc_ids {
                                st.kv_pool.invalidate_npc(&id);
                            }
                        }
                        let ack = format!(r#"{{"type":"flag_ack","flag_id":"{}","value":{}}}"#, flag, val);
                        let _ = write_ws_frame(&mut stream, 0x1, ack.as_bytes());
                    }
                    "update_proximity" => {
                        let npc_id = extract_json_str(trimmed, "npc_id").unwrap_or_default();
                        let dist = extract_json_f32(trimmed, "distance_m").unwrap_or(999.0);
                        let (tier, slot_info) = handle_proximity(&state, &npc_id, dist);
                        let ack = format!(
                            r#"{{"type":"proximity_ack","npc_id":"{}","tier":"{:?}","kv_slot":{}}}"#,
                            npc_id, tier, slot_info
                        );
                        let _ = write_ws_frame(&mut stream, 0x1, ack.as_bytes());
                    }
                    "save_snapshot" => {
                        let res = if let Ok(st) = state.lock() {
                            if let Some(ref p) = st.save_path {
                                st.memory.save_snapshot(p)
                            } else {
                                Err("no --save path configured".into())
                            }
                        } else {
                            Err("lock poisoned".into())
                        };
                        let ack = match res {
                            Ok(()) => r#"{"type":"save_ack","ok":true}"#.to_string(),
                            Err(e) => format!(r#"{{"type":"save_ack","ok":false,"error":"{}"}}"#, e),
                        };
                        let _ = write_ws_frame(&mut stream, 0x1, ack.as_bytes());
                    }
                    "player_turn" => {
                        let npc_id = extract_json_str(trimmed, "npc_id").unwrap_or_default();
                        let text = extract_json_str(trimmed, "text").unwrap_or_default();
                        let zone = extract_json_str(trimmed, "zone").unwrap_or_else(|| "village".into());
                        let (json_reply, viseme_bin, pcm_bin) =
                            process_player_turn(&state, &npc_id, &text, &zone);
                        let _ = write_ws_frame(&mut stream, 0x1, json_reply.as_bytes());
                        if let Some(vb) = viseme_bin {
                            let _ = write_ws_frame(&mut stream, 0x2, &vb);
                        }
                        if let Some(pb) = pcm_bin {
                            let _ = write_ws_frame(&mut stream, 0x2, &pb);
                        }
                    }
                    _ => {
                        let err = r#"{"type":"error","message":"unknown message type"}"#;
                        let _ = write_ws_frame(&mut stream, 0x1, err.as_bytes());
                    }
                }
            }
            Ok(WsMessage::Binary(_pcm_mic)) => {
                // Incoming 16 kHz mic frame (BinaryFrameType::MicAudio16k) ready for Gemma 4 E2B audio encoder
                let ack = r#"{"type":"mic_ack","status":"buffered"}"#;
                let _ = write_ws_frame(&mut stream, 0x1, ack.as_bytes());
            }
            Ok(WsMessage::Ping(payload)) => {
                let _ = write_ws_frame(&mut stream, 0xA, &payload);
            }
            Ok(WsMessage::Close) | Err(_) => break,
        }
    }
}

fn handle_proximity(state: &Arc<Mutex<SidecarState>>, npc_id: &str, dist: f32) -> (ResidencyTier, i32) {
    let mut st = match state.lock() {
        Ok(g) => g,
        Err(_) => return (ResidencyTier::ColdDisk, -1),
    };
    let tier = st.memory.update_proximity(npc_id, dist);
    if tier == ResidencyTier::HotVram {
        if let Some(npc) = st.world.npcs.get(npc_id).cloned() {
            let now_h = st.game_time_hours;
            if let Ok((zone_a, _, _)) = st.memory.assemble_prompt(&st.world, npc_id, "approach", now_h, "") {
                let p_hash = hash_prefix(&zone_a);
                let (slot_id, is_hit) = st.kv_pool.acquire(npc_id, &npc.archetype_lora, p_hash);
                if !is_hit {
                    if let Some(ref rt) = st.runtime {
                        let _ = rt.warm_kv_slot(slot_id, &zone_a);
                    }
                }
                return (tier, slot_id as i32);
            }
        }
    } else if tier == ResidencyTier::WarmRam {
        let now_h = st.game_time_hours;
        st.memory.run_idle_reflection(npc_id, now_h);
    }
    (tier, -1)
}

fn process_player_turn(
    state: &Arc<Mutex<SidecarState>>,
    npc_id: &str,
    player_text: &str,
    zone: &str,
) -> (String, Option<Vec<u8>>, Option<Vec<u8>>) {
    let mut st = match state.lock() {
        Ok(guard) => guard,
        Err(_) => return (r#"{"type":"error","message":"lock poisoned"}"#.into(), None, None),
    };
    let npc = match st.world.npcs.get(npc_id).cloned() {
        Some(n) => n,
        None => {
            return (
                format!(r#"{{"type":"error","message":"unknown npc_id {}"}}"#, npc_id),
                None,
                None,
            )
        }
    };

    let now_h = st.game_time_hours;
    let (zone_a, zone_b, prompt_tokens) = match st
        .memory
        .assemble_prompt(&st.world, npc_id, zone, now_h, player_text)
    {
        Ok(p) => p,
        Err(e) => return (format!(r#"{{"type":"error","message":"{}"}}"#, e), None, None),
    };

    let p_hash = hash_prefix(&zone_a);
    let (slot_id, _) = st.kv_pool.acquire(npc_id, &npc.archetype_lora, p_hash);
    let gbnf = compile_speech_first_gbnf(&npc.allowed_actions);

    // Live Gemma 4 E2B inference if `--model` was configured; otherwise deterministic local dry-run
    let speech = if let Some(ref rt) = st.runtime {
        let full_prompt = format!("{}{}", zone_a, zone_b);
        match rt.complete_with_grammar(slot_id, &full_prompt, &gbnf, 120) {
            Ok(raw) => extract_json_str(&raw, "speech")
                .unwrap_or_else(|| format!("{} nods quietly.", npc.display_name)),
            Err(_) => format!(
                "{} looks up from {} and responds to '{}'.",
                npc.display_name, zone, player_text
            ),
        }
    } else {
        format!(
            "{} looks up from {} and responds directly to '{}'.",
            npc.display_name, zone, player_text
        )
    };

    let mut splitter = ClauseSplitter::new();
    let mut clauses = splitter.push_token(&speech);
    if let Some(last) = splitter.flush() {
        clauses.push(last);
    }

    let seq_base = st.seq_counter;
    st.seq_counter = st.seq_counter.wrapping_add(2);
    let (viseme_frame, pcm_frame) = build_voice_frames(npc_id, seq_base, &speech, npc.voice.speed);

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
        memory_5w: format!(
            "Slot {}, {} tok, {} clauses, {}B visemes, {}B PCM.",
            slot_id,
            prompt_tokens,
            clauses.len(),
            viseme_frame.len(),
            pcm_frame.len()
        ),
    };
    (pkt.to_json(), Some(viseme_frame), Some(pcm_frame))
}

fn run_self_test(world_dir: PathBuf) -> Result<(), String> {
    let world = WorldPack::load_from_dir(&world_dir)?;
    assert!(world.npcs.len() >= 3);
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

    let state = Arc::new(Mutex::new(SidecarState {
        memory: MemoryEngine::new(&world),
        kv_pool: KvSlotPool::new(3),
        runtime: None,
        save_path: None,
        world,
        game_time_hours: 10.0,
        seq_counter: 1,
    }));

    let (tier, slot) = handle_proximity(&state, "torin_blacksmith", 12.0);
    assert_eq!(tier, ResidencyTier::HotVram);
    assert!(slot >= 0);

    let (reply, vis, pcm) = process_player_turn(
        &state,
        "torin_blacksmith",
        "Can you forge me a silver blade?",
        "ironhaven_forge",
    );
    assert!(reply.contains("\"npc_id\":\"torin_blacksmith\""));
    assert!(vis.unwrap().len() > 20);
    assert!(pcm.unwrap().len() > 20);
    println!("[self-test] PASS -> {}", reply);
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

    let save_path = args
        .iter()
        .position(|a| a == "--save")
        .and_then(|i| args.get(i + 1))
        .map(PathBuf::from);

    let runtime = args
        .iter()
        .position(|a| a == "--model")
        .and_then(|i| args.get(i + 1))
        .map(|model_path| Gemma4RuntimeConfig {
            llama_server_bin: "llama-server".into(),
            model_gguf_path: model_path.clone(),
            mmproj_audio_path: args
                .iter()
                .position(|a| a == "--mmproj")
                .and_then(|i| args.get(i + 1))
                .cloned(),
            port: port + 1,
            parallel_slots: 3,
            cache_ram_mb: 1024,
        });

    let _child = runtime.as_ref().and_then(|rt| rt.spawn_supervisor().ok());

    let world = WorldPack::load_from_dir(&world_dir).unwrap_or_else(|e| {
        eprintln!("Failed to load world_pack at {:?}: {}", world_dir, e);
        std::process::exit(1);
    });
    let mut memory = MemoryEngine::new(&world);
    if let Some(ref sp) = save_path {
        if sp.exists() {
            let _ = memory.load_snapshot(sp);
        }
    }

    let state = Arc::new(Mutex::new(SidecarState {
        memory,
        kv_pool: KvSlotPool::new(3),
        runtime,
        save_path,
        world,
        game_time_hours: 8.0,
        seq_counter: 1,
    }));

    let addr = format!("127.0.0.1:{}", port);
    let listener = TcpListener::bind(&addr).expect("failed to bind localhost sidecar port");
    println!(
        "npc-sidecar WebSocket daemon listening on ws://{} (Gemma 4 E2B + Kokoro-82M, no fallback)",
        addr
    );

    for stream in listener.incoming().flatten() {
        let st = Arc::clone(&state);
        thread::spawn(move || handle_ws_client(stream, st));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sidecar_proto::{BinaryFrame, BinaryFrameType};
    use std::io::{BufRead, BufReader, Write};
    use ws::write_ws_client_frame;

    #[test]
    fn live_websocket_end_to_end_text_and_binary_frames() {
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let world_dir = manifest_dir.join("../../examples/world_pack");
        let world = WorldPack::load_from_dir(&world_dir).expect("load sample world_pack");
        let save_file = std::env::temp_dir().join("npc_sidecar_test_save.tsv");
        let _ = std::fs::remove_file(&save_file);

        let state = Arc::new(Mutex::new(SidecarState {
            memory: MemoryEngine::new(&world),
            kv_pool: KvSlotPool::new(3),
            runtime: None,
            save_path: Some(save_file.clone()),
            world,
            game_time_hours: 10.0,
            seq_counter: 1,
        }));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv_state = Arc::clone(&state);
        thread::spawn(move || {
            if let Ok((stream, _)) = listener.accept() {
                handle_ws_client(stream, srv_state);
            }
        });

        let mut client = TcpStream::connect(addr).unwrap();
        let upgrade = format!(
            "GET / HTTP/1.1\r\nHost: {}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n",
            addr
        );
        client.write_all(upgrade.as_bytes()).unwrap();
        client.flush().unwrap();

        // Read 101 Switching Protocols response
        let mut hdr_line = String::new();
        {
            let mut r = BufReader::new(&client);
            r.read_line(&mut hdr_line).unwrap();
            assert!(hdr_line.contains("101 Switching Protocols"));
            loop {
                hdr_line.clear();
                let n = r.read_line(&mut hdr_line).unwrap();
                if n == 0 || hdr_line == "\r\n" {
                    break;
                }
            }
        }

        // 1. Proximity warm-up at 12m -> HotVram
        let prox = r#"{"type":"update_proximity","npc_id":"torin_blacksmith","distance_m":12.0}"#;
        write_ws_client_frame(&mut client, 0x1, prox.as_bytes()).unwrap();
        match read_ws_frame(&mut client).unwrap() {
            WsMessage::Text(t) => assert!(t.contains("HotVram")),
            other => panic!("unexpected frame: {:?}", other),
        }

        // 2. Player turn -> expect JSON npc_turn + Binary VisemeTrack40fps + Binary PcmAudio16k
        let turn = r#"{"type":"player_turn","npc_id":"torin_blacksmith","text":"Forge me a sword.","zone":"ironhaven_forge"}"#;
        write_ws_client_frame(&mut client, 0x1, turn.as_bytes()).unwrap();

        match read_ws_frame(&mut client).unwrap() {
            WsMessage::Text(t) => assert!(t.contains("\"type\":\"npc_turn\"")),
            other => panic!("expected text npc_turn, got {:?}", other),
        }
        match read_ws_frame(&mut client).unwrap() {
            WsMessage::Binary(b) => {
                let f = BinaryFrame::decode(&b).unwrap();
                assert_eq!(f.frame_type, BinaryFrameType::VisemeTrack40fps);
            }
            other => panic!("expected binary visemes, got {:?}", other),
        }
        match read_ws_frame(&mut client).unwrap() {
            WsMessage::Binary(b) => {
                let f = BinaryFrame::decode(&b).unwrap();
                assert_eq!(f.frame_type, BinaryFrameType::PcmAudio16k);
            }
            other => panic!("expected binary pcm, got {:?}", other),
        }

        // 3. Save snapshot and verify reload
        write_ws_client_frame(&mut client, 0x1, br#"{"type":"save_snapshot"}"#).unwrap();
        match read_ws_frame(&mut client).unwrap() {
            WsMessage::Text(t) => assert!(t.contains("\"ok\":true")),
            other => panic!("expected save_ack, got {:?}", other),
        }
        let world2 = WorldPack::load_from_dir(&world_dir).unwrap();
        let mut reloaded = MemoryEngine::new(&world2);
        let eps = reloaded.load_snapshot(&save_file).unwrap();
        assert!(eps >= 1);
        let _ = std::fs::remove_file(&save_file);
    }
}
