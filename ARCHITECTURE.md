# Architecture — `eidolyn`

This document details the wire protocol, memory hierarchy, prompt budget, and inference flags behind **`eidolyn`**.

## 1. Localhost Wire Protocol (`ws://127.0.0.1:7777`)

`sidecar-daemon` implements a pure-Rust RFC 6455 WebSocket server that multiplexes **UTF-8 JSON text frames** (control & structured NPC turns) and **binary frames** (PCM audio & 40 fps visemes) over a single localhost socket.

### 20-Byte Binary Frame Header (`NPCS`)

| Offset | Size | Type | Description |
| :--- | :--- | :--- | :--- |
| `0..4` | 4 B | `[u8; 4]` | Magic bytes `b"NPCS"` |
| `4` | 1 B | `u8` | `1` = `PcmAudio16k`, `2` = `VisemeTrack40fps`, `3` = `MicAudio16k` |
| `5` | 1 B | `u8` | Flags (`bit 0` = `is_final_chunk`) |
| `6..8` | 2 B | `u16 LE` | Monotonic sequence number |
| `8..12` | 4 B | `u32 LE` | `fnv1a_32(npc_id)` |
| `12..16` | 4 B | `u32 LE` | Playback timestamp in milliseconds |
| `16..20` | 4 B | `u32 LE` | Payload byte length |
| `20..` | `N` B | `[u8]` | Raw 16 kHz i16 PCM or packed 21-byte 40 fps viseme structs |

## 2. Gemma 4 E2B Inference & LoRA Isolation

When launched with `--model`, `eidolyn` supervises `llama-server` with memory-mapped Per-Layer Embeddings (PLE) offloaded to CPU RAM so active GPU VRAM stays near **~1.9 GB**:

```text
-ot "per_layer_token_embd\.weight=CPU" -lm mmap -lzm on
-ctk q8_0 -ctv q8_0 --cache-ram 1024
--reasoning off --reasoning-budget 0
```

`KvSlotPool` keys every VRAM slot by `(npc_id, archetype_lora, prefix_hash)` so changing an NPC's LoRA adapter or flipping a story flag never reuses a stale or cross-LoRA KV prefix.

## 3. Spatial Hysteresis & 1,450-Token Prompt Budget

| Residency Tier | Enter | Exit | Action |
| :--- | :--- | :--- | :--- |
| `ColdDisk` | `> 65m` | `<= 50m` | Persisted in save snapshot only |
| `WarmRam` | `<= 50m` | `> 65m` | Episodes loaded in RAM; runs idle reflection consolidation |
| `HotVram` | `<= 15m` | `> 25m` | Acquires LRU KV slot and pre-warms Zone A (`n_predict=0`) |
| `ActiveTalk` | Interact | End | Zero disk I/O; streams speech-first JSON + binary visemes/PCM |

Every prompt is capped at **1,450 tokens**:
- **Zone A (650 tokens, KV-cached at 15m):** System action contract + NPC persona + unlocked spoiler-gated lore + active anti-spoiler guards.
- **Zone B (800 tokens, dynamic per turn):** Live `[trust, fear, anger, loyalty]` state + top-5 RRF/ACT-R 5W memories + rolling 4-turn dialogue + player utterance.
