# npc-sidecar

Commercial-safe (**Apache 2.0**), single-binary local AI NPC sidecar daemon designed to plug into **Unity, Unreal Engine 5, or Godot** with minimal integration code.

## Architecture Highlights

- **Single Primary Model (No Fallback):** Built around **[Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it)** (Apache 2.0) running via `llama-server` with memory-mapped Per-Layer Embeddings (`-ot "per_layer_token_embd\.weight=CPU" -lm mmap -lzm on`), `q8_0` KV cache, `--reasoning off --reasoning-budget 0`, and `--cache-ram 1024` (~1.9 GB active GPU VRAM).
- **Drop-In `world_pack/` Folder:** Describe your entire game in `manifest.yaml`, `lore.md` (with `@requires:` spoiler gates), `story_graph.yaml`, `actions.json` (compiled into speech-first GBNF), and `npcs/*.yaml`.
- **Zero Talk-Time Disk I/O:** Spatial proximity hysteresis (**COLD > 65m** -> **WARM_RAM <= 50m** -> **HOT_VRAM <= 15m**) + 5W episodic memory with RRF hybrid search, ACT-R decay, and a hard **1,450-token** Zone A / Zone B prompt ceiling.
- **Voice & Zero-VRAM 40 fps Lip-Sync:** Clause-streamed **[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M)** (Apache 2.0) on CPU using pure-Rust Misaki-style G2P (zero GPL-3.0 eSpeak NG) + ARKit 52 / 2D Preston Blair viseme output.

## Quick Start

```bash
# Run all unit tests across all 5 crates
cargo test --workspace

# Run the end-to-end self-test against examples/world_pack
cargo run -p sidecar-daemon -- --world examples/world_pack --self-test

# Launch the localhost daemon on port 7777
cargo run -p sidecar-daemon -- --world examples/world_pack --port 7777
```

## Workspace Layout

- `crates/sidecar-proto` — JSON control helpers + 20-byte binary PCM/viseme frame codec
- `crates/sidecar-world` — `world_pack/` parser, spoiler-gate evaluator, speech-first GBNF compiler
- `crates/sidecar-memory` — 5W memory, RRF hybrid retrieval, ACT-R decay, 50m/15m hysteresis, 1,450-token assembler
- `crates/sidecar-voice` — incremental clause splitter, Apache-2.0 G2P, Kokoro voice blender, 40 fps viseme mapper
- `crates/sidecar-daemon` — standalone daemon binary, Gemma 4 E2B PLE launcher config, parent-PID watchdog, TCP server
- `sdks/unity` & `sdks/unreal` — drop-in engine client SDKs
- `examples/world_pack` — 3-NPC Ironhaven village pack
