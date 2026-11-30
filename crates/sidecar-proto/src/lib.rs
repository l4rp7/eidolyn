//! Shared IPC protocol types and 20-byte binary frame codec for `npc-sidecar`.
//!
//! Wire layout for binary frames (20-byte little-endian header + payload):
//! - bytes 0..4   : magic `b"NPCS"` (0x5343504E)
//! - byte  4      : frame_type (1 = PcmAudio16k, 2 = VisemeTrack40fps, 3 = MicAudio16k)
//! - byte  5      : flags (bit 0 = is_final_chunk)
//! - bytes 6..8   : sequence number (u16 LE)
//! - bytes 8..12  : npc_hash (u32 LE, FNV-1a of npc_id)
//! - bytes 12..16 : timestamp_ms (u32 LE)
//! - bytes 16..20 : payload_len (u32 LE)
//! - bytes 20..   : raw payload bytes

pub const FRAME_MAGIC: [u8; 4] = *b"NPCS";
pub const HEADER_LEN: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BinaryFrameType {
    PcmAudio16k = 1,
    VisemeTrack40fps = 2,
    MicAudio16k = 3,
}

impl BinaryFrameType {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            1 => Ok(Self::PcmAudio16k),
            2 => Ok(Self::VisemeTrack40fps),
            3 => Ok(Self::MicAudio16k),
            _ => Err(format!("unknown binary frame type: {}", v)),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryFrame {
    pub frame_type: BinaryFrameType,
    pub is_final: bool,
    pub seq: u16,
    pub npc_hash: u32,
    pub timestamp_ms: u32,
    pub payload: Vec<u8>,
}

impl BinaryFrame {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(HEADER_LEN + self.payload.len());
        out.extend_from_slice(&FRAME_MAGIC);
        out.push(self.frame_type as u8);
        out.push(if self.is_final { 1 } else { 0 });
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.npc_hash.to_le_bytes());
        out.extend_from_slice(&self.timestamp_ms.to_le_bytes());
        out.extend_from_slice(&(self.payload.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.payload);
        out
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() < HEADER_LEN {
            return Err(format!("frame too short: {} bytes", bytes.len()));
        }
        if bytes[0..4] != FRAME_MAGIC {
            return Err("invalid frame magic".to_string());
        }
        let frame_type = BinaryFrameType::from_u8(bytes[4])?;
        let is_final = (bytes[5] & 1) != 0;
        let seq = u16::from_le_bytes([bytes[6], bytes[7]]);
        let npc_hash = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
        let timestamp_ms = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
        let payload_len = u32::from_le_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        if bytes.len() < HEADER_LEN + payload_len {
            return Err(format!(
                "truncated payload: expected {} bytes, got {}",
                payload_len,
                bytes.len() - HEADER_LEN
            ));
        }
        Ok(Self {
            frame_type,
            is_final,
            seq,
            npc_hash,
            timestamp_ms,
            payload: bytes[HEADER_LEN..HEADER_LEN + payload_len].to_vec(),
        })
    }
}

/// Deterministic 32-bit FNV-1a hash for mapping string `npc_id` into binary headers.
pub fn fnv1a_32(s: &str) -> u32 {
    let mut hash: u32 = 0x811c9dc5;
    for b in s.as_bytes() {
        hash ^= *b as u32;
        hash = hash.wrapping_mul(0x01000193);
    }
    hash
}

/// Client -> Sidecar control messages (JSON text frames over WebSocket).
#[derive(Debug, Clone, PartialEq)]
pub enum ClientMessage {
    RegisterWorld {
        world_pack_dir: String,
    },
    UpdateProximity {
        player_pos: [f32; 3],
        game_time_hours: f32,
        npc_positions: Vec<(String, [f32; 3])>,
    },
    SetStoryFlag {
        flag_id: String,
        value: bool,
    },
    PlayerTurn {
        npc_id: String,
        text: String,
        zone: String,
    },
}

/// Sidecar -> Client structured NPC response packet (3-channel animation + state contract).
#[derive(Debug, Clone, PartialEq)]
pub struct NpcTurnPacket {
    pub npc_id: String,
    pub speech: String,
    pub emotion_tag: String,
    pub emotion_intensity: f32,
    pub gesture: String,
    pub action_name: Option<String>,
    pub action_target: Option<String>,
    pub state_delta: [f32; 4], // [trust, fear, anger, loyalty]
    pub memory_5w: String,
}

impl NpcTurnPacket {
    pub fn to_json(&self) -> String {
        let action_json = match (&self.action_name, &self.action_target) {
            (Some(name), Some(target)) => format!(
                r#"{{"name":"{}","target":"{}"}}"#,
                escape_json(name),
                escape_json(target)
            ),
            (Some(name), None) => format!(r#"{{"name":"{}","target":null}}"#, escape_json(name)),
            _ => "null".to_string(),
        };
        format!(
            r#"{{"type":"npc_turn","npc_id":"{}","speech":"{}","emotion":{{"tag":"{}","intensity":{:.2}}},"gesture":"{}","action":{},"state_delta":{{"trust":{:.2},"fear":{:.2},"anger":{:.2},"loyalty":{:.2}}},"memory_5w":"{}"}}"#,
            escape_json(&self.npc_id),
            escape_json(&self.speech),
            escape_json(&self.emotion_tag),
            self.emotion_intensity,
            escape_json(&self.gesture),
            action_json,
            self.state_delta[0],
            self.state_delta[1],
            self.state_delta[2],
            self.state_delta[3],
            escape_json(&self.memory_5w)
        )
    }
}

pub fn escape_json(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

/// Minimal zero-dependency JSON string field extractor for control frames.
pub fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let idx = json.find(&needle)?;
    let rest = &json[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if !after_colon.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut escaped = false;
    for ch in after_colon[1..].chars() {
        if escaped {
            match ch {
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                other => out.push(other),
            }
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(out);
        } else {
            out.push(ch);
        }
    }
    None
}

pub fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{}\"", key);
    let idx = json.find(&needle)?;
    let rest = &json[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    if after_colon.starts_with("true") {
        Some(true)
    } else if after_colon.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

pub fn extract_json_f32(json: &str, key: &str) -> Option<f32> {
    let needle = format!("\"{}\"", key);
    let idx = json.find(&needle)?;
    let rest = &json[idx + needle.len()..];
    let colon = rest.find(':')?;
    let after_colon = rest[colon + 1..].trim_start();
    let num_str: String = after_colon
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '-' || *c == '.' || *c == '+' || *c == 'e' || *c == 'E')
        .collect();
    num_str.parse::<f32>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary_frame_roundtrip() {
        let frame = BinaryFrame {
            frame_type: BinaryFrameType::PcmAudio16k,
            is_final: true,
            seq: 42,
            npc_hash: fnv1a_32("torin_blacksmith"),
            timestamp_ms: 1250,
            payload: vec![1, 2, 3, 4, 5, 6],
        };
        let encoded = frame.encode();
        assert_eq!(encoded.len(), HEADER_LEN + 6);
        let decoded = BinaryFrame::decode(&encoded).expect("decode failed");
        assert_eq!(decoded, frame);
    }

    #[test]
    fn json_packet_serialization_and_extraction() {
        let pkt = NpcTurnPacket {
            npc_id: "torin_blacksmith".into(),
            speech: "Keep your magic out of my forge.".into(),
            emotion_tag: "suspicious".into(),
            emotion_intensity: 0.78,
            gesture: "hand_warning".into(),
            action_name: Some("refuse_service".into()),
            action_target: Some("player".into()),
            state_delta: [-0.15, 0.0, 0.20, -0.05],
            memory_5w: "Player showed magic in forge.".into(),
        };
        let json = pkt.to_json();
        assert_eq!(
            extract_json_str(&json, "npc_id").as_deref(),
            Some("torin_blacksmith")
        );
        assert_eq!(
            extract_json_str(&json, "speech").as_deref(),
            Some("Keep your magic out of my forge.")
        );
        assert!((extract_json_f32(&json, "intensity").unwrap() - 0.78).abs() < 0.01);
    }
}
