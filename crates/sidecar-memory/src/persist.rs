//! Durable savegame persistence, LRU KV-slot pool, and idle-only reflection/consolidation.

use crate::{Episode5W, MemoryEngine, PersonalityState, ResidencyTier};
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, Write};
use std::path::Path;

/// Tracks GPU VRAM KV slots (typically 3-4 active slots) with LRU eviction and prefix-hash validation.
#[derive(Debug, Clone)]
pub struct KvSlot {
    pub slot_id: usize,
    pub npc_id: Option<String>,
    pub archetype_lora: Option<String>,
    pub prefix_hash: u64,
    pub last_used_tick: u64,
}

#[derive(Debug)]
pub struct KvSlotPool {
    slots: Vec<KvSlot>,
    tick: u64,
    pub host_ram_cached_npcs: HashMap<String, u64>,
}

impl KvSlotPool {
    pub fn new(num_slots: usize) -> Self {
        let slots = (0..num_slots.max(1))
            .map(|slot_id| KvSlot {
                slot_id,
                npc_id: None,
                archetype_lora: None,
                prefix_hash: 0,
                last_used_tick: 0,
            })
            .collect();
        Self {
            slots,
            tick: 0,
            host_ram_cached_npcs: HashMap::new(),
        }
    }

    /// Assigns or reuses a VRAM KV slot for `(npc_id, archetype_lora, prefix_hash)`.
    /// Isolates slots by `archetype_lora` to avoid llama.cpp #30129 cross-LoRA prompt-cache bleed.
    pub fn acquire(&mut self, npc_id: &str, archetype_lora: &str, prefix_hash: u64) -> (usize, bool) {
        self.tick += 1;
        for slot in &mut self.slots {
            if slot.npc_id.as_deref() == Some(npc_id)
                && slot.archetype_lora.as_deref() == Some(archetype_lora)
                && slot.prefix_hash == prefix_hash
            {
                slot.last_used_tick = self.tick;
                return (slot.slot_id, true);
            }
        }
        let target_idx = self
            .slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| if s.npc_id.is_none() { 0 } else { s.last_used_tick })
            .map(|(i, _)| i)
            .unwrap_or(0);

        let slot = &mut self.slots[target_idx];
        if let Some(evicted) = slot.npc_id.take() {
            self.host_ram_cached_npcs.insert(evicted, slot.prefix_hash);
        }
        slot.npc_id = Some(npc_id.to_string());
        slot.archetype_lora = Some(archetype_lora.to_string());
        slot.prefix_hash = prefix_hash;
        slot.last_used_tick = self.tick;
        (slot.slot_id, false)
    }

    pub fn invalidate_npc(&mut self, npc_id: &str) {
        for slot in &mut self.slots {
            if slot.npc_id.as_deref() == Some(npc_id) {
                slot.prefix_hash = 0;
            }
        }
        self.host_ram_cached_npcs.remove(npc_id);
    }
}

pub fn hash_prefix(zone_a: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in zone_a.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl MemoryEngine {
    /// Idle-only reflection & consolidation when player is >25m away.
    pub fn run_idle_reflection(&mut self, npc_id: &str, now_hours: f32) -> usize {
        if matches!(
            self.tier(npc_id),
            ResidencyTier::HotVram | ResidencyTier::ActiveTalk
        ) {
            return 0;
        }
        let list = match self.episodes.get_mut(npc_id) {
            Some(v) => v,
            None => return 0,
        };
        let raw_count = list.iter().filter(|e| !e.is_reflection).count();
        if raw_count < 6 {
            return 0;
        }
        let mut raw_indices: Vec<usize> = list
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.is_reflection)
            .map(|(i, _)| i)
            .collect();
        raw_indices.sort_by(|&a, &b| {
            list[b]
                .importance
                .partial_cmp(&list[a].importance)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let highlights: Vec<String> = raw_indices
            .iter()
            .take(3)
            .map(|&i| list[i].what.clone())
            .collect();
        let summary = format!("Consolidated pattern: {}", highlights.join("; "));

        let before = list.len();
        list.retain(|e| {
            e.is_reflection || e.importance >= 0.4 || e.act_r_activation(now_hours) >= -3.0
        });
        let pruned = before - list.len();

        let id = self.next_id;
        self.next_id += 1;
        list.push(Episode5W {
            id,
            npc_id: npc_id.to_string(),
            is_reflection: true,
            who: format!("player, {}", npc_id),
            what: summary.clone(),
            when_hours: now_hours,
            where_zone: "reflection".into(),
            why: "consolidated_belief".into(),
            importance: 0.85,
            access_hours: vec![now_hours],
            story_flag_gate: None,
            embedding: crate::embed_trigrams(&summary),
        });
        pruned + 1
    }

    pub fn save_snapshot<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let tmp = path.as_ref().with_extension("tmp");
        let mut f = File::create(&tmp).map_err(|e| format!("create save failed: {}", e))?;
        for (npc_id, st) in &self.states {
            writeln!(
                f,
                "STATE\t{}\t{:.4}\t{:.4}\t{:.4}\t{:.4}\t{:.4}",
                npc_id, st.trust, st.fear, st.anger, st.loyalty, st.last_ts_hours
            )
            .map_err(|e| e.to_string())?;
        }
        for eps in self.episodes.values() {
            for e in eps {
                writeln!(
                    f,
                    "EP\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}\t{}\t{:.3}\t{}",
                    e.id,
                    e.npc_id,
                    if e.is_reflection { 1 } else { 0 },
                    clean_tsv(&e.who),
                    clean_tsv(&e.what),
                    e.when_hours,
                    clean_tsv(&e.where_zone),
                    clean_tsv(&e.why),
                    e.importance,
                    e.story_flag_gate.as_deref().unwrap_or("")
                )
                .map_err(|e| e.to_string())?;
            }
        }
        f.flush().map_err(|e| e.to_string())?;
        fs::rename(&tmp, path).map_err(|e| format!("atomic rename failed: {}", e))
    }

    pub fn load_snapshot<P: AsRef<Path>>(&mut self, path: P) -> Result<usize, String> {
        let f = File::open(path).map_err(|e| format!("open save failed: {}", e))?;
        let mut loaded_eps = 0usize;
        for line in BufReader::new(f).lines().flatten() {
            let parts: Vec<&str> = line.split('\t').collect();
            if parts.first() == Some(&"STATE") && parts.len() >= 7 {
                let npc_id = parts[1].to_string();
                let st = PersonalityState {
                    trust: parts[2].parse().unwrap_or(0.0),
                    fear: parts[3].parse().unwrap_or(0.0),
                    anger: parts[4].parse().unwrap_or(0.0),
                    loyalty: parts[5].parse().unwrap_or(0.0),
                    last_ts_hours: parts[6].parse().unwrap_or(0.0),
                };
                self.states.insert(npc_id, st);
            } else if parts.first() == Some(&"EP") && parts.len() >= 11 {
                let id: u64 = parts[1].parse().unwrap_or(self.next_id);
                self.next_id = self.next_id.max(id + 1);
                let npc_id = parts[2].to_string();
                let is_reflection = parts[3] == "1";
                let who = parts[4].to_string();
                let what = parts[5].to_string();
                let when_hours: f32 = parts[6].parse().unwrap_or(0.0);
                let where_zone = parts[7].to_string();
                let why = parts[8].to_string();
                let importance: f32 = parts[9].parse().unwrap_or(0.5);
                let story_flag_gate = if parts[10].is_empty() {
                    None
                } else {
                    Some(parts[10].to_string())
                };
                let combined = format!("{} {} {} {}", who, what, where_zone, why);
                self.episodes.entry(npc_id.clone()).or_default().push(Episode5W {
                    id,
                    npc_id,
                    is_reflection,
                    who,
                    what,
                    when_hours,
                    where_zone,
                    why,
                    importance,
                    access_hours: vec![when_hours],
                    story_flag_gate,
                    embedding: crate::embed_trigrams(&combined),
                });
                loaded_eps += 1;
            }
        }
        Ok(loaded_eps)
    }
}

fn clean_tsv(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_slot_pool_isolates_loras_and_evicts_lru() {
        let mut pool = KvSlotPool::new(2);
        let (s0, hit0) = pool.acquire("torin", "blacksmith", 111);
        assert!(!hit0);
        let (s0_again, hit1) = pool.acquire("torin", "blacksmith", 111);
        assert!(hit1);
        assert_eq!(s0, s0_again);

        let (_, hit_diff_lora) = pool.acquire("torin", "guard", 111);
        assert!(!hit_diff_lora);

        let (_, hit_third) = pool.acquire("mara", "alchemist", 222);
        assert!(!hit_third);
        assert!(!pool.host_ram_cached_npcs.is_empty());
    }
}
