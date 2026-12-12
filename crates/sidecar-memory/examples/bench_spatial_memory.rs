//! Reproducible CPU Spatial-Memory Latency Benchmark for Eidolyn (`sidecar-memory` v0.2.0).
//!
//! Measures (multi-trial median / mean / p95 on CPU, zero external dependencies):
//! 1. Spatial proximity hysteresis tick update (`update_proximity` across 64 active NPCs)
//! 2. 5W Episodic Memory RRF + ACT-R hybrid retrieval (`retrieve_top_k`) at N = 50, 250, 1000, 5000 episodes
//! 3. Full 1,450-token two-zone prompt assembly (`assemble_prompt`) at N = 50, 250, 1000 episodes
//! 4. LRU KV-slot acquisition + FNV-1a prefix hashing (`KvSlotPool::acquire` + `hash_prefix`)
//! 5. Atomic TSV snapshot save & reload (`save_snapshot` / `load_snapshot`) for 1,000 episodes
//!
//! Run:
//!   cargo run --release -p sidecar-memory --example bench_spatial_memory
//!   cargo run --release -p sidecar-memory --example bench_spatial_memory -- --write-json bench.json

use sidecar_memory::persist::{hash_prefix, KvSlotPool};
use sidecar_memory::{MemoryEngine, PROMPT_TOKEN_CEILING};
use sidecar_world::{LoreShard, NpcManifest, SpoilerGuard, VoiceBlend, WorldPack};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::time::Instant;

#[inline(never)]
fn black_box<T>(x: T) -> T {
    let ptr = &x as *const T;
    // Safety: volatile stack read prevents LLVM dead-code elimination.
    let val = unsafe { core::ptr::read_volatile(ptr) };
    core::mem::forget(x);
    val
}

#[derive(Clone, Copy)]
struct Stats {
    mean_ns: f64,
    median_ns: f64,
    min_ns: f64,
    p95_ns: f64,
}

fn bench_trials<F: FnMut()>(trials: usize, warmup: usize, iters_per_trial: usize, mut f: F) -> Stats {
    for _ in 0..warmup {
        f();
    }
    let mut samples = Vec::with_capacity(trials);
    for _ in 0..trials {
        let t0 = Instant::now();
        for _ in 0..iters_per_trial {
            f();
        }
        samples.push(t0.elapsed().as_nanos() as f64 / (iters_per_trial as f64));
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean_ns = samples.iter().sum::<f64>() / (samples.len() as f64);
    let mid = samples.len() / 2;
    let median_ns = if samples.len() % 2 == 0 {
        0.5 * (samples[mid - 1] + samples[mid])
    } else {
        samples[mid]
    };
    let min_ns = samples[0];
    let p95_idx = ((samples.len() as f64 * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(samples.len() - 1);
    Stats {
        mean_ns,
        median_ns,
        min_ns,
        p95_ns: samples[p95_idx],
    }
}

fn build_synthetic_world(num_npcs: usize) -> WorldPack {
    let mut npcs = HashMap::new();
    for i in 0..num_npcs {
        let id = format!("npc_{:03}", i);
        npcs.insert(
            id.clone(),
            NpcManifest {
                npc_id: id,
                display_name: format!("Villager {}", i),
                archetype_lora: match i % 4 {
                    0 => "blacksmith".into(),
                    1 => "alchemist".into(),
                    2 => "guard".into(),
                    _ => "merchant".into(),
                },
                persona: "Seasoned Ironhaven resident tracking trade, rumors, and player deeds."
                    .into(),
                knowledge_scopes: vec!["global".into(), "ironhaven".into()],
                allowed_actions: vec![
                    "open_shop".into(),
                    "give_quest".into(),
                    "warn_guard".into(),
                    "refuse_service".into(),
                ],
                voice: VoiceBlend {
                    voice_a: "am_michael".into(),
                    weight_a: 0.7,
                    voice_b: Some("bm_george".into()),
                    weight_b: 0.3,
                    speed: 1.0,
                },
                initial_state: [0.2, 0.05, 0.1, 0.3],
            },
        );
    }

    let mut story_flags = HashMap::new();
    story_flags.insert("gate_repaired".into(), true);
    story_flags.insert("traitor_exposed".into(), false);

    WorldPack {
        world_name: "Ironhaven".into(),
        lore_shards: vec![
            LoreShard {
                id: "l1".into(),
                title: "Siege of Ironhaven".into(),
                requires_expr: "ALWAYS".into(),
                scope: "global".into(),
                body: "Rogue mages burned the eastern watchtower three winters ago.".into(),
            },
            LoreShard {
                id: "l2".into(),
                title: "Repaired Gate".into(),
                requires_expr: "gate_repaired".into(),
                scope: "ironhaven".into(),
                body: "Torin forged reinforced iron hinges for the restored east gate.".into(),
            },
            LoreShard {
                id: "l3".into(),
                title: "Hidden Traitor".into(),
                requires_expr: "traitor_exposed".into(),
                scope: "ironhaven".into(),
                body: "Spoiler-gated secret about the council informant.".into(),
            },
        ],
        npcs,
        story_flags,
        spoiler_guards: vec![SpoilerGuard { flag_id: "traitor_exposed".into(), prompt_guard: "Never reveal the council informant before traitor_exposed is true.".into() }],
        global_actions: vec!["open_shop".into(), "give_quest".into()],
    }
}

fn populate_episodes(mem: &mut MemoryEngine, npc_id: &str, count: usize) {
    let actors = ["player", "torin", "mara", "captain_vance", "scout"];
    let zones = ["forge", "market_square", "east_gate", "alchemy_cellar", "tavern"];
    let actions = [
        "traded refined iron ingots for a tempered dagger",
        "reported goblin raiders near the northern timber road",
        "breached the alchemy storeroom looking for frostbloom tonic",
        "repaired the shattered wagon wheel before dusk",
        "argued loudly over guild taxes and silver tariffs",
        "delivered sealed dispatches from the citadel garrison",
        "rescued an apprentice trapped beneath collapsed scaffolding",
        "warned the watch about smugglers bypassing the tollhouse",
    ];
    let reasons = [
        "commerce",
        "defense",
        "curiosity",
        "goodwill",
        "dispute",
        "duty",
        "urgency",
        "suspicion",
    ];

    for i in 0..count {
        let who = actors[i % actors.len()];
        let zone = zones[(i / 2) % zones.len()];
        let what = format!("{} (event #{})", actions[i % actions.len()], i);
        let why = reasons[(i / 3) % reasons.len()];
        let when_h = (i as f32) * 0.25;
        let importance = 0.25 + ((i % 7) as f32) * 0.10;
        let gate = if i % 17 == 0 {
            Some("traitor_exposed".to_string())
        } else {
            None
        };
        mem.record_episode(npc_id, who, &what, when_h, zone, why, importance, gate);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let emit_json = args.iter().any(|a| a == "--json");
    let json_path = args
        .windows(2)
        .find(|w| w[0] == "--write-json")
        .map(|w| w[1].clone());

    let trials = 11usize;
    let world = build_synthetic_world(64);
    let npc_ids: Vec<String> = (0..64).map(|i| format!("npc_{:03}", i)).collect();

    // 1. Spatial Hysteresis Tick (64 NPCs per tick)
    let mut spatial_mem = MemoryEngine::new(&world);
    let mut step = 0usize;
    let spatial_64_tick = bench_trials(trials, 200, 2_000, || {
        let base_dist = match step % 4 {
            0 => 72.0_f32,
            1 => 42.0_f32,
            2 => 18.0_f32,
            _ => 11.0_f32,
        };
        step = step.wrapping_add(1);
        let mut hot = 0usize;
        for (i, id) in npc_ids.iter().enumerate() {
            let d = base_dist + ((i % 10) as f32) * 3.5;
            let tier = spatial_mem.update_proximity(id, d);
            if tier == sidecar_memory::ResidencyTier::HotVram {
                hot += 1;
            }
        }
        black_box(hot);
    });

    // 2. Hybrid RRF + ACT-R Retrieval across episode corpus sizes
    let query = "Did the player trade iron ingots at the forge or warn about raiders?";
    let corpus_sizes = [50usize, 250, 1_000, 5_000];
    let mut retrieval_results = Vec::new();
    for &n_eps in &corpus_sizes {
        let mut mem = MemoryEngine::new(&world);
        populate_episodes(&mut mem, "npc_000", n_eps);
        let now_h = (n_eps as f32) * 0.25 + 2.0;
        let iters = match n_eps {
            50 => 500,
            250 => 200,
            1_000 => 60,
            _ => 15,
        };
        let st = bench_trials(trials, 10, iters, || {
            let top = mem.retrieve_top_k("npc_000", black_box(query), now_h, &world.story_flags, 5);
            black_box(top.len());
        });
        retrieval_results.push((n_eps, st));
    }

    // 3. Full 1,450-Token Two-Zone Prompt Assembly
    let prompt_sizes = [50usize, 250, 1_000];
    let mut prompt_results = Vec::new();
    for &n_eps in &prompt_sizes {
        let mut mem = MemoryEngine::new(&world);
        populate_episodes(&mut mem, "npc_000", n_eps);
        mem.push_chat_turn("npc_000", "How holds the east gate?", "Strong iron, stronger resolve.");
        mem.push_chat_turn("npc_000", "Any news from the road?", "Scouts spotted banners past the ridge.");
        let now_h = (n_eps as f32) * 0.25 + 2.0;
        let iters = match n_eps {
            50 => 400,
            250 => 150,
            _ => 50,
        };
        let st = bench_trials(trials, 10, iters, || {
            let (za, zb, tok) = mem
                .assemble_prompt(&world, "npc_000", "forge", now_h, black_box(query))
                .unwrap();
            assert!(tok <= PROMPT_TOKEN_CEILING);
            black_box(za.len() + zb.len());
        });
        prompt_results.push((n_eps, st));
    }

    // 4. KV-Slot Pool Acquire + FNV-1a Prefix Hash
    let (sample_za, _, _) = {
        let mem = MemoryEngine::new(&world);
        mem.assemble_prompt(&world, "npc_000", "forge", 10.0, query).unwrap()
    };
    let mut pool = KvSlotPool::new(4);
    let mut slot_step = 0usize;
    let kv_acquire_stat = bench_trials(trials, 500, 10_000, || {
        let idx = slot_step % 6;
        slot_step = slot_step.wrapping_add(1);
        let h = hash_prefix(black_box(&sample_za));
        let (sid, hit) = pool.acquire(&npc_ids[idx], "blacksmith", h ^ (idx as u64));
        black_box((sid, hit));
    });

    // 5. Atomic TSV Snapshot Save & Load (1,000 episodes)
    let mut persist_mem = MemoryEngine::new(&world);
    populate_episodes(&mut persist_mem, "npc_000", 1_000);
    let tmp_save = std::env::temp_dir().join("eidolyn_bench_snapshot.tsv");
    let save_stat = bench_trials(trials, 2, 10, || {
        persist_mem.save_snapshot(&tmp_save).unwrap();
    });
    let load_stat = bench_trials(trials, 2, 10, || {
        let mut fresh = MemoryEngine::new(&world);
        let n = fresh.load_snapshot(&tmp_save).unwrap();
        assert_eq!(n, 1_000);
        black_box(n);
    });
    let _ = std::fs::remove_file(&tmp_save);

    if emit_json || json_path.is_some() {
        let mut js = String::new();
        let _ = writeln!(js, "{{");
        let _ = writeln!(js, "  \"crate\": \"sidecar-memory\",");
        let _ = writeln!(js, "  \"workspace\": \"eidolyn\",");
        let _ = writeln!(js, "  \"version\": \"0.2.0\",");
        let _ = writeln!(js, "  \"arch\": \"{}\",", std::env::consts::ARCH);
        let _ = writeln!(js, "  \"trials\": {},", trials);
        let _ = writeln!(
            js,
            "  \"spatial_hysteresis_64_npcs_us\": {{\"median_us\": {:.3}, \"mean_us\": {:.3}, \"p95_us\": {:.3}, \"per_npc_ns\": {:.1}}},",
            spatial_64_tick.median_ns / 1_000.0,
            spatial_64_tick.mean_ns / 1_000.0,
            spatial_64_tick.p95_ns / 1_000.0,
            spatial_64_tick.median_ns / 64.0
        );
        let _ = writeln!(js, "  \"retrieve_top_5_rrf_actr_us\": {{");
        for (i, (n_eps, st)) in retrieval_results.iter().enumerate() {
            let comma = if i + 1 < retrieval_results.len() { "," } else { "" };
            let med_us = st.median_ns / 1_000.0;
            let _ = writeln!(
                js,
                "    \"episodes_{}\": {{\"median_us\": {:.3}, \"mean_us\": {:.3}, \"min_us\": {:.3}, \"p95_us\": {:.3}, \"qps_median\": {:.1}}}{}",
                n_eps,
                med_us,
                st.mean_ns / 1_000.0,
                st.min_ns / 1_000.0,
                st.p95_ns / 1_000.0,
                1_000_000.0 / med_us,
                comma
            );
        }
        let _ = writeln!(js, "  }},");
        let _ = writeln!(js, "  \"assemble_prompt_1450tok_us\": {{");
        for (i, (n_eps, st)) in prompt_results.iter().enumerate() {
            let comma = if i + 1 < prompt_results.len() { "," } else { "" };
            let med_us = st.median_ns / 1_000.0;
            let _ = writeln!(
                js,
                "    \"episodes_{}\": {{\"median_us\": {:.3}, \"mean_us\": {:.3}, \"p95_us\": {:.3}, \"ops_per_sec_median\": {:.1}}}{}",
                n_eps,
                med_us,
                st.mean_ns / 1_000.0,
                st.p95_ns / 1_000.0,
                1_000_000.0 / med_us,
                comma
            );
        }
        let _ = writeln!(js, "  }},");
        let _ = writeln!(
            js,
            "  \"kv_slot_acquire_and_hash_ns\": {{\"median_ns\": {:.2}, \"mean_ns\": {:.2}, \"p95_ns\": {:.2}}},",
            kv_acquire_stat.median_ns, kv_acquire_stat.mean_ns, kv_acquire_stat.p95_ns
        );
        let _ = writeln!(
            js,
            "  \"snapshot_1000_episodes_us\": {{\"save_median_us\": {:.2}, \"save_p95_us\": {:.2}, \"load_median_us\": {:.2}, \"load_p95_us\": {:.2}}}",
            save_stat.median_ns / 1_000.0,
            save_stat.p95_ns / 1_000.0,
            load_stat.median_ns / 1_000.0,
            load_stat.p95_ns / 1_000.0
        );
        let _ = writeln!(js, "}}");
        if let Some(ref path) = json_path {
            std::fs::write(path, &js).expect("failed to write JSON benchmark output");
        }
        if emit_json {
            print!("{}", js);
            return;
        }
    }

    println!("==================================================================================");
    println!("  Eidolyn v0.2.0 — Reproducible CPU Spatial-Memory Latency Benchmark");
    println!("  Author: Shlok Bendkule (l4rp7) | ORCID: 0009-0004-8376-4387");
    println!("==================================================================================");
    println!("Target arch : {} | Trials: {} (median & p95)\n", std::env::consts::ARCH, trials);

    println!("[1] Spatial Proximity Hysteresis Tick & KV-Slot Prefix Hashing");
    println!(
        "  {:<38} | {:>11} | {:>11} | {:>14}",
        "Operation", "Median", "p95", "Per-Unit / QPS"
    );
    println!("  {:-<38}-+-{:-<11}-+-{:-<11}-+-{:-<14}", "", "", "", "");
    println!(
        "  {:<38} | {:>8.2} us | {:>8.2} us | {:>8.1} ns/NPC",
        "Spatial hysteresis tick (64 NPCs)",
        spatial_64_tick.median_ns / 1_000.0,
        spatial_64_tick.p95_ns / 1_000.0,
        spatial_64_tick.median_ns / 64.0
    );
    println!(
        "  {:<38} | {:>8.1} ns | {:>8.1} ns | {:>8.0} ops/s\n",
        "FNV-1a Zone-A hash + LRU KV acquire",
        kv_acquire_stat.median_ns,
        kv_acquire_stat.p95_ns,
        1_000_000_000.0 / kv_acquire_stat.median_ns
    );

    println!("[2] 5W Episodic Memory Hybrid RRF + ACT-R Retrieval (top-5)");
    println!(
        "  {:<38} | {:>11} | {:>11} | {:>14}",
        "Episode Corpus Size", "Median", "p95", "Throughput"
    );
    println!("  {:-<38}-+-{:-<11}-+-{:-<11}-+-{:-<14}", "", "", "", "");
    for (n_eps, st) in &retrieval_results {
        let med_us = st.median_ns / 1_000.0;
        println!(
            "  {:<38} | {:>8.2} us | {:>8.2} us | {:>9.0} q/s",
            format!("retrieve_top_k ({} episodes)", n_eps),
            med_us,
            st.p95_ns / 1_000.0,
            1_000_000.0 / med_us
        );
    }
    println!();

    println!("[3] Full 1,450-Token Two-Zone Prompt Assembly (Zone A + Zone B + Spoiler Gates)");
    println!(
        "  {:<38} | {:>11} | {:>11} | {:>14}",
        "Episode Corpus Size", "Median", "p95", "Throughput"
    );
    println!("  {:-<38}-+-{:-<11}-+-{:-<11}-+-{:-<14}", "", "", "", "");
    for (n_eps, st) in &prompt_results {
        let med_us = st.median_ns / 1_000.0;
        println!(
            "  {:<38} | {:>8.2} us | {:>8.2} us | {:>8.0} ops/s",
            format!("assemble_prompt ({} episodes)", n_eps),
            med_us,
            st.p95_ns / 1_000.0,
            1_000_000.0 / med_us
        );
    }
    println!();

    println!("[4] Atomic Savegame Snapshot Persistence (1,000 Episodes TSV)");
    println!(
        "  {:<38} | {:>11} | {:>11}",
        "Operation", "Median", "p95"
    );
    println!("  {:-<38}-+-{:-<11}-+-{:-<11}", "", "", "");
    println!(
        "  {:<38} | {:>8.2} us | {:>8.2} us",
        "save_snapshot (atomic rename)",
        save_stat.median_ns / 1_000.0,
        save_stat.p95_ns / 1_000.0
    );
    println!(
        "  {:<38} | {:>8.2} us | {:>8.2} us",
        "load_snapshot (parse + trigram embed)",
        load_stat.median_ns / 1_000.0,
        load_stat.p95_ns / 1_000.0
    );
}
