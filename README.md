<p align="center">
  <img src="assets/banner.svg" alt="eidolyn — Local AI NPC Runtime" width="100%">
</p>

<p align="center">
  <a href="https://github.com/l4rp7/eidolyn/actions/workflows/ci.yml"><img src="https://github.com/l4rp7/eidolyn/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="Apache 2.0"></a>
  <a href="https://doi.org/10.5281/zenodo.25083226"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25083226.svg" alt="DOI 10.5281/zenodo.25083226"></a>
  <img src="https://img.shields.io/badge/rust-zero--dep%20workspace-orange.svg" alt="Rust">
  <img src="https://img.shields.io/badge/model-Gemma%204%20E2B%20(no%20fallback)-38bdf8.svg" alt="Gemma 4 E2B">
  <img src="https://img.shields.io/badge/gpl--free-100%25%20commercial--safe-10b981.svg" alt="Commercial Safe">
</p>


<p align="center">
  <strong>Author:</strong> <a href="https://l4rp7.github.io/">Shlok Bendkule</a> · <a href="https://orcid.org/0009-0004-8376-4387">ORCID 0009-0004-8376-4387</a> · <a href="https://doi.org/10.6084/m9.figshare.35306332">Figshare Preprint DOI</a>
</p>
**`eidolyn`** is a standalone, single-binary Rust sidecar daemon that gives every NPC in your game persistent 5W episodic memory, spoiler-gated lore, distinct blended voices, 40 fps lip-sync, and grammar-locked Behavior Tree actions—running **100% locally** alongside a 3D game in **~1.9 GB active GPU VRAM**.

Drop one declarative `world_pack/` folder next to your game, attach a ~100-line client component in **Unity, Unreal Engine 5, or Godot 4**, and talk to your cast over `ws://127.0.0.1:7777`.

## Why eidolyn?

| Problem | How `eidolyn` Solves It |
| :--- | :--- |
| **VRAM blown out by a 3D game + LLM** | Offloads [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) Per-Layer Embeddings to memory-mapped host RAM (`-ot "per_layer_token_embd\.weight=CPU" -lm mmap -lzm on`) with `q8_0` KV caching (~1.9 GB active GPU VRAM). |
| **Disk I/O stalls when talking to NPCs** | Spatial hysteresis tiers (**COLD > 65m** → **WARM_RAM ≤ 50m** → **HOT_VRAM ≤ 15m**) pre-warm each NPC's static persona KV prefix before the player presses Talk. |
| **Context bloat over 50-hour campaigns** | Hard **1,450-token** prompt ceiling (**650 Zone A** KV-cached + **800 Zone B** dynamic) backed by 5W episodic memory, RRF hybrid retrieval, ACT-R decay, and idle-only reflection. |
| **NPCs breaking character or spoiling quests** | Declarative `lore.md` `@requires:` spoiler gates, speech-first GBNF action grammars, and continuous exponential drift on `[trust, fear, anger, loyalty]`. |
| **Every NPC sounding identical & GPL risk** | Per-NPC blended [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) voice vectors on CPU using Apache-2.0 [Misaki](https://github.com/hexgrad/misaki)-style G2P (zero GPL-3.0 eSpeak NG) + zero-VRAM 40 fps ARKit 52 / 2D visemes. |

## 30-Second Quickstart

```bash
# 1. Clone and verify all 15 unit + live RFC 6455 WebSocket integration tests
git clone https://github.com/l4rp7/eidolyn.git
cd eidolyn
cargo test --workspace

# 2. Run the self-test against the included 3-NPC Ironhaven village pack
cargo run -p sidecar-daemon -- --world examples/world_pack --self-test

# 3. Boot the local WebSocket daemon (mock voice/speech mode, no GGUF needed yet)
cargo run -p sidecar-daemon -- --world examples/world_pack --save ironhaven.tsv --port 7777

# 4. In a second terminal, walk around Ironhaven and chat live
python3 examples/playtest.py
```

To run with live **Gemma 4 E2B** inference via `llama-server`:

```bash
cargo run --release -p sidecar-daemon -- \
  --world examples/world_pack \
  --model models/gemma-4-E2B-it-Q4_K_M.gguf \
  --mmproj models/mmproj-gemma-4-E2B-audio.gguf \
  --save ironhaven.tsv \
  --port 7777
```

## Drop-In `world_pack/` Format

Any game teaches `eidolyn` its entire story and cast through one declarative folder:

```text
world_pack/
├── manifest.yaml                # World metadata & embedding dimension
├── lore.md                      # H2 lore shards with @requires: spoiler-gate expressions
├── story_graph.yaml             # Global story flags & anti-spoiler prompt guards
├── actions.json                 # Valid engine commands compiled to speech-first GBNF
└── npcs/
    ├── torin_blacksmith.yaml    # Persona, scopes, Kokoro voice blend, initial mood floats
    ├── mara_alchemist.yaml
    └── captain_vance.yaml
```

## Engine Integration

Connect any engine over `ws://127.0.0.1:7777` using the included thin clients:

- **Unity (C#):** `sdks/unity/NpcSidecarClient.cs` — auto-launches the daemon with `--parent-pid`, streams JSON `npc_turn` events, and decodes 20-byte `NPCS` binary PCM + 40 fps viseme frames.
- **Godot 4 (GDScript):** `sdks/godot/npc_sidecar_client.gd` — drop-in `WebSocketPeer` node emitting `npc_turn_received`, `viseme_track_received`, and `pcm_audio_received`.
- **Unreal Engine 5 (C++):** `sdks/unreal/NpcSidecarComponent.h` — Blueprint-spawnable `UActorComponent` contract for MetaHuman Live Link visemes and Behavior Tree blackboards.

## Workspace Layout

```text
eidolyn/
├── crates/
│   ├── sidecar-proto/     # JSON control helpers + 20-byte NPCS binary PCM/viseme frame codec
│   ├── sidecar-world/     # world_pack/ loader, boolean spoiler gates, speech-first GBNF compiler
│   ├── sidecar-memory/    # 5W memory, RRF + ACT-R decay, LRU KV-slot pool, atomic savefiles
│   ├── sidecar-voice/     # Clause splitter, Apache-2.0 G2P, Kokoro voice blender, 40fps visemes
│   └── sidecar-daemon/    # Pure-Rust RFC 6455 WebSocket server, llama-server supervisor, watchdog
├── sdks/                  # Thin Unity (C#), Unreal 5 (C++), and Godot 4 (GDScript) clients
├── examples/
│   ├── world_pack/        # Ready-to-run 3-NPC Ironhaven village pack
│   └── playtest.py        # Zero-dependency Python WebSocket playtest CLI
├── ARCHITECTURE.md        # Wire protocol, memory math, and VRAM/latency budgets
└── CONTRIBUTING.md        # Build instructions & strict Apache-2.0/MIT dependency policy
```

## Commercial License Audit

Every crate in `eidolyn` compiles with **zero external dependencies** under **Apache 2.0**, and the full recommended runtime stack is 100% commercially permissive:

| Component | License | Commercial Shipping |
| :--- | :--- | :--- |
| `eidolyn` (this repo) | Apache 2.0 | Yes |
| [Gemma 4 E2B](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html) | Apache 2.0 | Yes |
| [llama.cpp / llama-server](https://github.com/ggml-org/llama.cpp) | MIT | Yes |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) + [Misaki](https://github.com/hexgrad/misaki) | Apache 2.0 | Yes |
| [NVIDIA Audio2Face-3D](https://github.com/NVIDIA/Audio2Face-3D) *(optional)* | MIT | Yes |

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the wire protocol, KV-slot isolation rules, and memory formulas.

## Measured CPU Spatial-Memory Latency (`v0.2.0`)

Reproduce on any machine with zero external crates:

```bash
cargo run --release -p sidecar-memory --example bench_spatial_memory
```

Measured on `x86_64` (`Intel Xeon 6985P-C`, `rustc 1.63.0`, `--release`, 11 independent trials):

| Operation | Median | p95 | Throughput / Per-Unit |
| :--- | ---: | ---: | ---: |
| Spatial hysteresis tick (64 active NPCs) | **2.97 µs** | 3.32 µs | **46.4 ns / NPC** |
| FNV-1a Zone-A prefix hash + LRU KV-slot acquire | **520.0 ns** | 536.1 ns | 1,923,003 ops/s |
| 5W Hybrid RRF + ACT-R retrieval (50 episodes) | **39.24 µs** | 39.80 µs | 25,484 q/s |
| 5W Hybrid RRF + ACT-R retrieval (250 episodes) | **185.95 µs** | 191.34 µs | 5,378 q/s |
| 5W Hybrid RRF + ACT-R retrieval (1,000 episodes) | **845.43 µs** | 888.02 µs | 1,183 q/s |
| 5W Hybrid RRF + ACT-R retrieval (5,000 episodes) | **4,010.13 µs** | 4,171.36 µs | 249 q/s |
| Full 1,450-token prompt assembly (50 episodes) | **41.33 µs** | 42.46 µs | 24,197 ops/s |
| Full 1,450-token prompt assembly (250 episodes) | **190.88 µs** | 196.53 µs | 5,239 ops/s |
| Full 1,450-token prompt assembly (1,000 episodes) | **777.25 µs** | 880.48 µs | 1,287 ops/s |
| Atomic TSV snapshot load (1,000 episodes + embed) | **1,112.57 µs** | 1,137.99 µs | — |
| Atomic TSV snapshot save (1,000 episodes, rename) | **10,149.49 µs** | 11,265.85 µs | — |

## Author & Citation

**Shlok Bendkule (`l4rp7`)** — ORCID [0009-0004-8376-4387](https://orcid.org/0009-0004-8376-4387) — [l4rp7.github.io](https://l4rp7.github.io/)
