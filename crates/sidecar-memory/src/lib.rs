
//! 5W Episodic Memory, RRF Hybrid Search, ACT-R Decay, Spatial Hysteresis, and 1,450-Token Prompt Assembler.

pub mod persist;

use sidecar_world::{NpcManifest, WorldPack};
use std::collections::{HashMap, HashSet};

pub const PROMPT_TOKEN_CEILING: usize = 1450;
pub const ZONE_A_BUDGET: usize = 650;
pub const ZONE_B_BUDGET: usize = 800;

/// SQLite WAL + FTS5 + sqlite-vec schema for single-file savegame persistence.
pub const SQLITE_SCHEMA_SQL: &str = r#"
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS story_flags (
    flag_id TEXT PRIMARY KEY,
    is_set INTEGER NOT NULL DEFAULT 0,
    updated_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS npc_state (
    npc_id TEXT PRIMARY KEY,
    trust REAL NOT NULL CHECK (trust BETWEEN -1.0 AND 1.0),
    fear REAL NOT NULL CHECK (fear BETWEEN 0.0 AND 1.0),
    anger REAL NOT NULL CHECK (anger BETWEEN 0.0 AND 1.0),
    loyalty REAL NOT NULL CHECK (loyalty BETWEEN -1.0 AND 1.0),
    reflection_accum REAL NOT NULL DEFAULT 0.0,
    kv_prefix_hash TEXT NOT NULL,
    last_interaction_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    npc_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('episodic', 'reflection')),
    who TEXT NOT NULL,
    what TEXT NOT NULL,
    when_game_ts REAL NOT NULL,
    where_zone TEXT NOT NULL,
    why TEXT NOT NULL,
    importance REAL NOT NULL CHECK (importance BETWEEN 0.0 AND 1.0),
    decay_rate REAL NOT NULL DEFAULT 0.5,
    story_flag_gate TEXT,
    archived INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_episodes_npc_active ON episodes(npc_id, archived, when_game_ts DESC);
"#;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidencyTier {
    ColdDisk,   // > 65m
    WarmRam,    // <= 50m (exit > 65m)
    HotVram,    // <= 15m (exit > 25m)
    ActiveTalk, // locked during active dialogue
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PersonalityState {
    pub trust: f32,
    pub fear: f32,
    pub anger: f32,
    pub loyalty: f32,
    pub last_ts_hours: f32,
}

impl PersonalityState {
    pub fn from_array(a: [f32; 4], ts_hours: f32) -> Self {
        Self {
            trust: a[0],
            fear: a[1],
            anger: a[2],
            loyalty: a[3],
            last_ts_hours: ts_hours,
        }
    }

    /// Applies continuous exponential homeostatic drift toward baseline + clamped event delta.
    pub fn update(&mut self, baseline: [f32; 4], delta: [f32; 4], now_hours: f32) {
        let dt = (now_hours - self.last_ts_hours).max(0.0);
        let decay_slow = (-0.005 * dt).exp();
        let decay_fast = (-0.12 * dt).exp();

        self.trust = (baseline[0] + (self.trust - baseline[0]) * decay_slow + delta[0].clamp(-0.25, 0.25))
            .clamp(-1.0, 1.0);
        self.fear = (baseline[1] + (self.fear - baseline[1]) * decay_fast + delta[1].clamp(-0.25, 0.25))
            .clamp(0.0, 1.0);
        self.anger = (baseline[2] + (self.anger - baseline[2]) * decay_fast + delta[2].clamp(-0.25, 0.25))
            .clamp(0.0, 1.0);
        self.loyalty = (baseline[3] + (self.loyalty - baseline[3]) * decay_slow + delta[3].clamp(-0.25, 0.25))
            .clamp(-1.0, 1.0);
        self.last_ts_hours = now_hours;
    }
}

#[derive(Debug, Clone)]
pub struct Episode5W {
    pub id: u64,
    pub npc_id: String,
    pub is_reflection: bool,
    pub who: String,
    pub what: String,
    pub when_hours: f32,
    pub where_zone: String,
    pub why: String,
    pub importance: f32,
    pub access_hours: Vec<f32>,
    pub story_flag_gate: Option<String>,
    pub embedding: [f32; 32], // compact deterministic bag-of-trigrams vector for zero-dep RAM cosine search
}

impl Episode5W {
    pub fn format_compact(&self) -> String {
        format!(
            "[t={:.1}h|{}] {}: {} ({})",
            self.when_hours, self.where_zone, self.who, self.what, self.why
        )
    }

    /// ACT-R base-level activation B_i = ln(sum(dt_j ^ -d)).
    pub fn act_r_activation(&self, now_hours: f32) -> f32 {
        let d = if self.is_reflection { 0.25 } else { 0.5 };
        let sum: f32 = self
            .access_hours
            .iter()
            .map(|&t| (now_hours - t).max(0.05).powf(-d))
            .sum();
        sum.max(1e-6).ln()
    }
}

pub struct MemoryEngine {
    pub(crate) next_id: u64,
    pub(crate) episodes: HashMap<String, Vec<Episode5W>>,
    pub(crate) states: HashMap<String, PersonalityState>,
    tiers: HashMap<String, ResidencyTier>,
    rolling_chat: HashMap<String, Vec<(String, String)>>,
}

impl MemoryEngine {
    pub fn new(world: &WorldPack) -> Self {
        let mut states = HashMap::new();
        let mut tiers = HashMap::new();
        for (id, npc) in &world.npcs {
            states.insert(id.clone(), PersonalityState::from_array(npc.initial_state, 0.0));
            tiers.insert(id.clone(), ResidencyTier::ColdDisk);
        }
        Self {
            next_id: 1,
            episodes: HashMap::new(),
            states,
            tiers,
            rolling_chat: HashMap::new(),
        }
    }

    /// Spatial proximity hysteresis update: 50m RAM warm (exit 65m), 15m VRAM KV warm (exit 25m).
    pub fn update_proximity(&mut self, npc_id: &str, dist_meters: f32) -> ResidencyTier {
        let current = self.tiers.get(npc_id).copied().unwrap_or(ResidencyTier::ColdDisk);
        if current == ResidencyTier::ActiveTalk {
            return current;
        }
        let next = match current {
            ResidencyTier::ColdDisk => {
                if dist_meters <= 15.0 {
                    ResidencyTier::HotVram
                } else if dist_meters <= 50.0 {
                    ResidencyTier::WarmRam
                } else {
                    ResidencyTier::ColdDisk
                }
            }
            ResidencyTier::WarmRam => {
                if dist_meters <= 15.0 {
                    ResidencyTier::HotVram
                } else if dist_meters > 65.0 {
                    ResidencyTier::ColdDisk
                } else {
                    ResidencyTier::WarmRam
                }
            }
            ResidencyTier::HotVram => {
                if dist_meters > 65.0 {
                    ResidencyTier::ColdDisk
                } else if dist_meters > 25.0 {
                    ResidencyTier::WarmRam
                } else {
                    ResidencyTier::HotVram
                }
            }
            ResidencyTier::ActiveTalk => ResidencyTier::ActiveTalk,
        };
        self.tiers.insert(npc_id.to_string(), next);
        next
    }

    pub fn tier(&self, npc_id: &str) -> ResidencyTier {
        self.tiers.get(npc_id).copied().unwrap_or(ResidencyTier::ColdDisk)
    }

    pub fn state(&self, npc_id: &str) -> Option<PersonalityState> {
        self.states.get(npc_id).copied()
    }

    pub fn record_episode(
        &mut self,
        npc_id: &str,
        who: &str,
        what: &str,
        when_hours: f32,
        where_zone: &str,
        why: &str,
        importance: f32,
        story_flag_gate: Option<String>,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        let combined = format!("{} {} {} {}", who, what, where_zone, why);
        let ep = Episode5W {
            id,
            npc_id: npc_id.to_string(),
            is_reflection: false,
            who: who.to_string(),
            what: what.to_string(),
            when_hours,
            where_zone: where_zone.to_string(),
            why: why.to_string(),
            importance: importance.clamp(0.0, 1.0),
            access_hours: vec![when_hours],
            story_flag_gate,
            embedding: embed_trigrams(&combined),
        };
        self.episodes.entry(npc_id.to_string()).or_default().push(ep);
        id
    }

    pub fn push_chat_turn(&mut self, npc_id: &str, player_msg: &str, npc_reply: &str) {
        let hist = self.rolling_chat.entry(npc_id.to_string()).or_default();
        hist.push((player_msg.to_string(), npc_reply.to_string()));
        if hist.len() > 4 {
            hist.remove(0);
        }
    }

    pub fn apply_state_delta(&mut self, npc: &NpcManifest, delta: [f32; 4], now_hours: f32) {
        let st = self
            .states
            .entry(npc.npc_id.clone())
            .or_insert_with(|| PersonalityState::from_array(npc.initial_state, now_hours));
        st.update(npc.initial_state, delta, now_hours);
    }

    /// Hybrid RRF (cosine + BM25-like token overlap) + ACT-R decay + importance scoring.
    pub fn retrieve_top_k(
        &self,
        npc_id: &str,
        query: &str,
        now_hours: f32,
        flags: &HashMap<String, bool>,
        k: usize,
    ) -> Vec<&Episode5W> {
        let list = match self.episodes.get(npc_id) {
            Some(v) => v,
            None => return Vec::new(),
        };
        let eligible: Vec<&Episode5W> = list
            .iter()
            .filter(|e| match &e.story_flag_gate {
                Some(f) => flags.get(f).copied().unwrap_or(false),
                None => true,
            })
            .collect();
        if eligible.is_empty() {
            return Vec::new();
        }

        let q_vec = embed_trigrams(query);
        let q_terms: HashSet<String> = tokenize_words(query).into_iter().collect();

        let mut vec_ranked: Vec<(usize, f32)> = eligible
            .iter()
            .enumerate()
            .map(|(i, e)| (i, cosine(&q_vec, &e.embedding)))
            .collect();
        vec_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut lex_ranked: Vec<(usize, f32)> = eligible
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let doc = format!("{} {} {}", e.who, e.what, e.why);
                let hits = tokenize_words(&doc)
                    .into_iter()
                    .filter(|w| q_terms.contains(w))
                    .count() as f32;
                (i, hits / (1.0 + doc.len() as f32 * 0.01))
            })
            .collect();
        lex_ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        let mut rrf_scores = vec![0.0_f32; eligible.len()];
        for (rank, (idx, _)) in vec_ranked.iter().enumerate() {
            rrf_scores[*idx] += 1.0 / (60.0 + (rank as f32 + 1.0));
        }
        for (rank, (idx, _)) in lex_ranked.iter().enumerate() {
            rrf_scores[*idx] += 1.0 / (60.0 + (rank as f32 + 1.0));
        }
        let max_rrf = rrf_scores.iter().cloned().fold(1e-6_f32, f32::max);

        let mut scored: Vec<(usize, f32)> = eligible
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let rrf_norm = rrf_scores[i] / max_rrf;
                let act_r = sigmoid(e.act_r_activation(now_hours));
                let composite = 0.50 * rrf_norm + 0.25 * act_r + 0.25 * e.importance;
                (i, composite)
            })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored.into_iter().take(k).map(|(i, _)| eligible[i]).collect()
    }

    /// Assembles Zone A (static KV-warmed prefix, <=650 tok) + Zone B (dynamic suffix, <=800 tok).
    pub fn assemble_prompt(
        &self,
        world: &WorldPack,
        npc_id: &str,
        zone: &str,
        now_hours: f32,
        player_text: &str,
    ) -> Result<(String, String, usize), String> {
        let npc = world
            .npcs
            .get(npc_id)
            .ok_or_else(|| format!("unknown npc_id: {}", npc_id))?;

        // Zone A: Static Prefix (KV-cached at 15m)
        let mut lore_block = String::new();
        for shard in world.unlocked_lore_for_npc(npc_id) {
            let line = format!("- {}: {}\n", shard.title, shard.body);
            if estimate_tokens(&lore_block) + estimate_tokens(&line) <= 280 {
                lore_block.push_str(&line);
            }
        }
        let guards = world.active_spoiler_guards().join(" ");
        let zone_a = truncate_to_tokens(
            &format!(
                "SYSTEM: Reply ONLY with strict speech-first JSON. Stay in character.\nNPC: {} ({})\nPERSONA: {}\nALLOWED_ACTIONS: {:?}\nLORE:\n{}GUARDS: {}\n",
                npc.display_name, npc.npc_id, npc.persona, npc.allowed_actions, lore_block, guards
            ),
            ZONE_A_BUDGET,
        );

        // Zone B: Dynamic Suffix
        let st = self
            .states
            .get(npc_id)
            .copied()
            .unwrap_or_else(|| PersonalityState::from_array(npc.initial_state, now_hours));
        let top_mems = self.retrieve_top_k(npc_id, player_text, now_hours, &world.story_flags, 5);
        let mut mem_block = String::new();
        for m in top_mems {
            let line = format!("- {}\n", m.format_compact());
            if estimate_tokens(&mem_block) + estimate_tokens(&line) <= 290 {
                mem_block.push_str(&line);
            }
        }
        let mut chat_block = String::new();
        if let Some(hist) = self.rolling_chat.get(npc_id) {
            for (p, r) in hist.iter().rev() {
                let turn = format!("Player: {}\n{}: {}\n", p, npc.display_name, r);
                if estimate_tokens(&chat_block) + estimate_tokens(&turn) <= 250 {
                    chat_block = format!("{}{}", turn, chat_block);
                }
            }
        }
        let clipped_input = truncate_to_tokens(player_text, 150);
        let zone_b = truncate_to_tokens(
            &format!(
                "STATE: zone={} time={:.1}h trust={:.2} fear={:.2} anger={:.2} loyalty={:.2}\nMEMORIES:\n{}RECENT:\n{}PLAYER: {}\n",
                zone, now_hours, st.trust, st.fear, st.anger, st.loyalty, mem_block, chat_block, clipped_input
            ),
            ZONE_B_BUDGET,
        );

        let total_tokens = estimate_tokens(&zone_a) + estimate_tokens(&zone_b);
        Ok((zone_a, zone_b, total_tokens))
    }
}

pub fn estimate_tokens(s: &str) -> usize {
    (s.len() + 3) / 4
}

fn truncate_to_tokens(s: &str, max_tokens: usize) -> String {
    let max_bytes = max_tokens * 4;
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_string()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn tokenize_words(s: &str) -> Vec<String> {
    s.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| w.len() >= 2)
        .map(|w| w.to_string())
        .collect()
}

pub(crate) fn embed_trigrams(s: &str) -> [f32; 32] {
    let mut v = [0.0_f32; 32];
    let bytes = s.to_lowercase().into_bytes();
    if bytes.len() < 3 {
        return v;
    }
    for w in bytes.windows(3) {
        let mut h: usize = 5381;
        for &b in w {
            h = h.wrapping_mul(33).wrapping_add(b as usize);
        }
        v[h % 32] += 1.0;
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

fn cosine(a: &[f32; 32], b: &[f32; 32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sidecar_world::{LoreShard, VoiceBlend};

    fn sample_world() -> WorldPack {
        let mut npcs = HashMap::new();
        npcs.insert(
            "torin".into(),
            NpcManifest {
                npc_id: "torin".into(),
                display_name: "Torin".into(),
                archetype_lora: "blacksmith".into(),
                persona: "Blunt master blacksmith.".into(),
                knowledge_scopes: vec!["global".into()],
                allowed_actions: vec!["open_shop".into(), "refuse_service".into()],
                voice: VoiceBlend {
                    voice_a: "am_michael".into(),
                    weight_a: 0.7,
                    voice_b: Some("bm_george".into()),
                    weight_b: 0.3,
                    speed: 0.95,
                },
                initial_state: [0.2, 0.0, 0.1, 0.3],
            },
        );
        WorldPack {
            world_name: "Oakhaven".into(),
            lore_shards: vec![LoreShard {
                id: "l1".into(),
                title: "Siege".into(),
                requires_expr: "ALWAYS".into(),
                scope: "global".into(),
                body: "Mages burned the east gate.".into(),
            }],
            npcs,
            story_flags: HashMap::new(),
            spoiler_guards: vec![],
            global_actions: vec!["open_shop".into()],
        }
    }

    #[test]
    fn spatial_hysteresis_prevents_boundary_thrashing() {
        let world = sample_world();
        let mut mem = MemoryEngine::new(&world);
        assert_eq!(mem.update_proximity("torin", 80.0), ResidencyTier::ColdDisk);
        assert_eq!(mem.update_proximity("torin", 48.0), ResidencyTier::WarmRam);
        // Stepping back to 55m stays WarmRam (exit threshold is 65m)
        assert_eq!(mem.update_proximity("torin", 55.0), ResidencyTier::WarmRam);
        assert_eq!(mem.update_proximity("torin", 12.0), ResidencyTier::HotVram);
        // Stepping back to 20m stays HotVram (exit threshold is 25m)
        assert_eq!(mem.update_proximity("torin", 20.0), ResidencyTier::HotVram);
        assert_eq!(mem.update_proximity("torin", 30.0), ResidencyTier::WarmRam);
    }

    #[test]
    fn prompt_assembly_respects_1450_token_ceiling() {
        let world = sample_world();
        let mut mem = MemoryEngine::new(&world);
        mem.record_episode(
            "torin",
            "player",
            "stole iron ingots from the anvil",
            10.0,
            "forge",
            "greed",
            0.9,
            None,
        );
        let (_, _, total) = mem
            .assemble_prompt(&world, "torin", "forge", 12.0, "Can you forge me a dagger?")
            .unwrap();
        assert!(total <= PROMPT_TOKEN_CEILING);
    }

    #[test]
    fn rrf_retrieval_respects_spoiler_gates_and_recency() {
        let mut world = sample_world();
        let mut mem = MemoryEngine::new(&world);
        mem.record_episode(
            "torin",
            "player",
            "forged iron blades at the anvil",
            1.0,
            "forge",
            "trade",
            0.7,
            None,
        );
        mem.record_episode(
            "torin",
            "player",
            "uncovered the secret royal betrayal at the anvil",
            9.0,
            "forge",
            "plot",
            0.99,
            Some("act2_unlocked".into()),
        );
        // Gate locked: spoiler-gated episode must not be retrieved
        let top_locked = mem.retrieve_top_k("torin", "royal betrayal anvil", 10.0, &world.story_flags, 5);
        assert_eq!(top_locked.len(), 1);
        assert!(top_locked[0].what.contains("iron blades"));

        // Gate unlocked: both episodes eligible, high-importance recent gated match ranks #1
        world.story_flags.insert("act2_unlocked".into(), true);
        let top_open = mem.retrieve_top_k("torin", "royal betrayal anvil", 10.0, &world.story_flags, 5);
        assert_eq!(top_open.len(), 2);
        assert!(top_open[0].what.contains("royal betrayal"));
    }

    #[test]
    fn atomic_snapshot_save_and_reload_preserves_episodes() {
        let world = sample_world();
        let mut mem = MemoryEngine::new(&world);
        mem.record_episode("torin", "player", "repaired bellows", 4.5, "forge", "help", 0.8, None);
        let p = std::env::temp_dir().join("eidolyn_unit_snapshot_test.tsv");
        mem.save_snapshot(&p).unwrap();

        let mut loaded = MemoryEngine::new(&world);
        let count = loaded.load_snapshot(&p).unwrap();
        let _ = std::fs::remove_file(&p);
        assert_eq!(count, 1);
        let hits = loaded.retrieve_top_k("torin", "bellows", 5.0, &world.story_flags, 5);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].what, "repaired bellows");
    }
}
