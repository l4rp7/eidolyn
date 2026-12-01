# Contributing to `eidolyn`

Thanks for helping make local AI NPCs fast, open, and commercial-safe!

## Core Rules

1. **Strict Apache-2.0 / MIT / Public Domain policy:** Never introduce GPL, LGPL, or AGPL dependencies (for example, do not link `eSpeak NG`; keep G2P pure-Rust Apache-2.0).
2. **Single-model discipline:** Optimize around the primary local omni model (`Gemma 4 E2B`) rather than adding fallback models.
3. **Zero warnings & passing tests:** Every pull request must pass:
   ```bash
   cargo test --workspace
   cargo run -p sidecar-daemon -- --world examples/world_pack --self-test
   ```

## Opening a Pull Request

1. Fork the repository and create a feature branch from `main`.
2. Add unit or live WebSocket integration tests for any protocol, memory, or voice changes.
3. Open a PR with a brief summary of what changed and how you verified it.
