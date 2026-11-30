//! Declarative `world_pack/` loader, spoiler-gate evaluator, and speech-first GBNF compiler.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct LoreShard {
    pub id: String,
    pub title: String,
    pub requires_expr: String,
    pub scope: String,
    pub body: String,
}

#[derive(Debug, Clone)]
pub struct VoiceBlend {
    pub voice_a: String,
    pub weight_a: f32,
    pub voice_b: Option<String>,
    pub weight_b: f32,
    pub speed: f32,
}

#[derive(Debug, Clone)]
pub struct NpcManifest {
    pub npc_id: String,
    pub display_name: String,
    pub archetype_lora: String,
    pub persona: String,
    pub knowledge_scopes: Vec<String>,
    pub allowed_actions: Vec<String>,
    pub voice: VoiceBlend,
    pub initial_state: [f32; 4], // [trust, fear, anger, loyalty]
}

#[derive(Debug, Clone)]
pub struct SpoilerGuard {
    pub flag_id: String,
    pub prompt_guard: String,
}

#[derive(Debug, Clone)]
pub struct WorldPack {
    pub world_name: String,
    pub lore_shards: Vec<LoreShard>,
    pub npcs: HashMap<String, NpcManifest>,
    pub story_flags: HashMap<String, bool>,
    pub spoiler_guards: Vec<SpoilerGuard>,
    pub global_actions: Vec<String>,
}

impl WorldPack {
    pub fn load_from_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let root = dir.as_ref();
        let manifest_txt = fs::read_to_string(root.join("manifest.yaml"))
            .map_err(|e| format!("failed to read manifest.yaml: {}", e))?;
        let world_name = parse_kv(&manifest_txt, "world_name").unwrap_or_else(|| "UnnamedWorld".into());

        let lore_txt = fs::read_to_string(root.join("lore.md"))
            .map_err(|e| format!("failed to read lore.md: {}", e))?;
        let lore_shards = parse_lore_markdown(&lore_txt);

        let story_txt = fs::read_to_string(root.join("story_graph.yaml"))
            .map_err(|e| format!("failed to read story_graph.yaml: {}", e))?;
        let (story_flags, spoiler_guards) = parse_story_graph(&story_txt);

        let actions_txt = fs::read_to_string(root.join("actions.json"))
            .map_err(|e| format!("failed to read actions.json: {}", e))?;
        let global_actions = parse_actions_list(&actions_txt);

        let mut npcs = HashMap::new();
        let npcs_dir = root.join("npcs");
        let entries = fs::read_dir(&npcs_dir)
            .map_err(|e| format!("failed to read npcs/ dir: {}", e))?;
        for entry in entries {
            let path = entry.map_err(|e| e.to_string())?.path();
            if path.extension().and_then(|s| s.to_str()) == Some("yaml") {
                let raw = fs::read_to_string(&path)
                    .map_err(|e| format!("failed to read {:?}: {}", path, e))?;
                let npc = parse_npc_yaml(&raw)?;
                npcs.insert(npc.npc_id.clone(), npc);
            }
        }

        Ok(Self {
            world_name,
            lore_shards,
            npcs,
            story_flags,
            spoiler_guards,
            global_actions,
        })
    }

    pub fn set_flag(&mut self, flag_id: &str, value: bool) {
        self.story_flags.insert(flag_id.to_string(), value);
    }

    /// Returns only lore shards unlocked by current `story_flags` and matching the NPC's scopes.
    pub fn unlocked_lore_for_npc(&self, npc_id: &str) -> Vec<&LoreShard> {
        let npc = match self.npcs.get(npc_id) {
            Some(n) => n,
            None => return Vec::new(),
        };
        let scopes: HashSet<&str> = npc.knowledge_scopes.iter().map(|s| s.as_str()).collect();
        self.lore_shards
            .iter()
            .filter(|shard| {
                (shard.scope == "global" || scopes.contains(shard.scope.as_str()))
                    && eval_flag_expr(&shard.requires_expr, &self.story_flags)
            })
            .collect()
    }

    /// Returns active anti-spoiler prompt guard lines for all flags currently false.
    pub fn active_spoiler_guards(&self) -> Vec<&str> {
        self.spoiler_guards
            .iter()
            .filter(|g| !self.story_flags.get(&g.flag_id).copied().unwrap_or(false))
            .map(|g| g.prompt_guard.as_str())
            .collect()
    }
}

/// Evaluates boolean flag expressions such as `ALWAYS`, `quest_crypt_03 && !ending_amnesia`.
pub fn eval_flag_expr(expr: &str, flags: &HashMap<String, bool>) -> bool {
    let trimmed = expr.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("ALWAYS") {
        return true;
    }
    for part in trimmed.split("&&") {
        let token = part.trim();
        if let Some(neg) = token.strip_prefix('!') {
            if flags.get(neg.trim()).copied().unwrap_or(false) {
                return false;
            }
        } else if !flags.get(token).copied().unwrap_or(false) {
            return false;
        }
    }
    true
}

/// Compiles an NPC's allowed actions into a speech-first `llama.cpp` GBNF grammar.
/// Putting `"speech"` FIRST lets the sidecar stream the first spoken clause into Kokoro-82M
/// before emotion, state_delta, and action tokens finish decoding.
pub fn compile_speech_first_gbnf(allowed_actions: &[String]) -> String {
    let action_rule = if allowed_actions.is_empty() {
        "\"null\"".to_string()
    } else {
        let alts: Vec<String> = allowed_actions
            .iter()
            .map(|a| format!("\"\\\"{}\\\"\"", a))
            .collect();
        format!(
            "\"null\" | \"{{\" ws \"\\\"name\\\":\" ws ({}) ws \",\" ws \"\\\"target\\\":\" ws string ws \"}}\"",
            alts.join(" | ")
        )
    };

    format!(
        r#"root ::= "{{" ws "\"speech\":" ws string "," ws "\"emotion\":" ws emotion "," ws "\"gesture\":" ws gesture "," ws "\"action\":" ws action "," ws "\"state_delta\":" ws state-delta "," ws "\"memory_5w\":" ws string ws "}}"
emotion ::= "{{" ws "\"tag\":" ws ("\"neutral\"" | "\"warm\"" | "\"suspicious\"" | "\"angry\"" | "\"afraid\"") "," ws "\"intensity\":" ws number ws "}}"
gesture ::= "\"idle\"" | "\"nod\"" | "\"shrug\"" | "\"point_to\"" | "\"hand_warning\"" | "\"wave\""
action ::= {}
state-delta ::= "{{" ws "\"trust\":" ws number "," ws "\"fear\":" ws number "," ws "\"anger\":" ws number "," ws "\"loyalty\":" ws number ws "}}"
string ::= "\"" ([^"\\] | "\\" ["\\/bfnrt])* "\""
number ::= "-"? ([0-9] | [1-9] [0-9]*) ("." [0-9]+)?
ws ::= [ \t\n]*
"#,
        action_rule
    )
}

fn parse_lore_markdown(md: &str) -> Vec<LoreShard> {
    let mut shards = Vec::new();
    let mut cur: Option<LoreShard> = None;

    for line in md.lines() {
        if let Some(rest) = line.strip_prefix("## ") {
            if let Some(mut prev) = cur.take() {
                prev.body = prev.body.trim().to_string();
                shards.push(prev);
            }
            let (title, meta) = match rest.find("<!--") {
                Some(i) => (rest[..i].trim(), &rest[i..]),
                None => (rest.trim(), ""),
            };
            let id = extract_tag(meta, "@id:").unwrap_or_else(|| title.to_lowercase().replace(' ', "_"));
            let requires_expr = extract_tag(meta, "@requires:").unwrap_or_else(|| "ALWAYS".into());
            let scope = extract_tag(meta, "@scope:").unwrap_or_else(|| "global".into());
            cur = Some(LoreShard {
                id,
                title: title.to_string(),
                requires_expr,
                scope,
                body: String::new(),
            });
        } else if let Some(ref mut shard) = cur {
            if !shard.body.is_empty() {
                shard.body.push('\n');
            }
            shard.body.push_str(line);
        }
    }
    if let Some(mut last) = cur {
        last.body = last.body.trim().to_string();
        shards.push(last);
    }
    shards
}

fn extract_tag(meta: &str, tag: &str) -> Option<String> {
    let start = meta.find(tag)? + tag.len();
    let rest = meta[start..].trim_start();
    let end = rest
        .find('@')
        .or_else(|| rest.find("-->"))
        .unwrap_or(rest.len());
    Some(rest[..end].trim().to_string())
}

fn parse_story_graph(txt: &str) -> (HashMap<String, bool>, Vec<SpoilerGuard>) {
    let mut flags = HashMap::new();
    let mut guards = Vec::new();
    let mut section = "";
    let mut pending_flag: Option<String> = None;

    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "flags:" {
            section = "flags";
            continue;
        }
        if line == "spoiler_guards:" {
            section = "guards";
            continue;
        }
        match section {
            "flags" => {
                if let Some((k, v)) = line.split_once(':') {
                    flags.insert(k.trim().to_string(), v.trim() == "true");
                }
            }
            "guards" => {
                if let Some(rest) = line.strip_prefix("- flag:") {
                    pending_flag = Some(rest.trim().to_string());
                } else if let Some(rest) = line.strip_prefix("prompt_guard:") {
                    if let Some(flag_id) = pending_flag.take() {
                        guards.push(SpoilerGuard {
                            flag_id,
                            prompt_guard: rest.trim().trim_matches('"').to_string(),
                        });
                    }
                }
            }
            _ => {}
        }
    }
    (flags, guards)
}

fn parse_actions_list(json: &str) -> Vec<String> {
    let mut actions = Vec::new();
    if let Some(start) = json.find('[') {
        if let Some(end) = json[start..].find(']') {
            for part in json[start + 1..start + end].split(',') {
                let item = part.trim().trim_matches('"');
                if !item.is_empty() {
                    actions.push(item.to_string());
                }
            }
        }
    }
    actions
}

fn parse_npc_yaml(txt: &str) -> Result<NpcManifest, String> {
    let npc_id = parse_kv(txt, "npc_id").ok_or("missing npc_id")?;
    let display_name = parse_kv(txt, "display_name").unwrap_or_else(|| npc_id.clone());
    let archetype_lora = parse_kv(txt, "archetype_lora").unwrap_or_else(|| "default".into());
    let persona = parse_kv(txt, "persona").unwrap_or_default();
    let knowledge_scopes = parse_inline_list(txt, "knowledge_scopes");
    let allowed_actions = parse_inline_list(txt, "allowed_actions");
    let voice_a = parse_kv(txt, "voice_a").unwrap_or_else(|| "af_sarah".into());
    let weight_a = parse_kv(txt, "weight_a").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let voice_b = parse_kv(txt, "voice_b").filter(|s| !s.is_empty() && s != "none");
    let weight_b = parse_kv(txt, "weight_b").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let speed = parse_kv(txt, "speed").and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let trust = parse_kv(txt, "trust").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let fear = parse_kv(txt, "fear").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let anger = parse_kv(txt, "anger").and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let loyalty = parse_kv(txt, "loyalty").and_then(|v| v.parse().ok()).unwrap_or(0.0);

    Ok(NpcManifest {
        npc_id,
        display_name,
        archetype_lora,
        persona,
        knowledge_scopes,
        allowed_actions,
        voice: VoiceBlend {
            voice_a,
            weight_a,
            voice_b,
            weight_b,
            speed,
        },
        initial_state: [trust, fear, anger, loyalty],
    })
}

fn parse_kv(txt: &str, key: &str) -> Option<String> {
    let prefix = format!("{}:", key);
    for line in txt.lines() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(&prefix) {
            return Some(rest.trim().trim_matches('"').to_string());
        }
    }
    None
}

fn parse_inline_list(txt: &str, key: &str) -> Vec<String> {
    let val = match parse_kv(txt, key) {
        Some(v) => v,
        None => return Vec::new(),
    };
    val.trim_matches(|c| c == '[' || c == ']')
        .split(',')
        .map(|s| s.trim().trim_matches('"').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spoiler_gate_expression_blocks_and_unlocks() {
        let mut flags = HashMap::new();
        flags.insert("quest_crypt_03".into(), false);
        flags.insert("ending_amnesia".into(), false);
        assert!(!eval_flag_expr("quest_crypt_03 && !ending_amnesia", &flags));
        flags.insert("quest_crypt_03".into(), true);
        assert!(eval_flag_expr("quest_crypt_03 && !ending_amnesia", &flags));
        flags.insert("ending_amnesia".into(), true);
        assert!(!eval_flag_expr("quest_crypt_03 && !ending_amnesia", &flags));
    }

    #[test]
    fn speech_first_gbnf_places_speech_before_action() {
        let gbnf = compile_speech_first_gbnf(&["open_shop".into(), "call_guards".into()]);
        let speech_idx = gbnf.find("speech").unwrap();
        let action_idx = gbnf.find("action").unwrap();
        assert!(speech_idx < action_idx);
        assert!(gbnf.contains("open_shop"));
        assert!(gbnf.contains("call_guards"));
    }
}
