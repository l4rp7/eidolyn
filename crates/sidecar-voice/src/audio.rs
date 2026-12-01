//! 16 kHz PCM synthesis preview + synchronized 20-byte binary frame builder.

use crate::{phonemes_to_viseme_track, text_to_ipa_tokens};
use sidecar_proto::{fnv1a_32, BinaryFrame, BinaryFrameType};

pub const SAMPLE_RATE_HZ: usize = 16_000;

/// Synthesizes a 16 kHz 16-bit PCM speech-cadence buffer synchronized to the 40 fps viseme track.
pub fn synthesize_cadence_pcm(text: &str, base_pitch_hz: f32) -> (Vec<u8>, Vec<u8>) {
    let phones = text_to_ipa_tokens(text);
    let durs = vec![2usize; phones.len()];
    let visemes = phonemes_to_viseme_track(&phones, &durs);

    let samples_per_frame = SAMPLE_RATE_HZ / 40; // 400 samples = 25 ms
    let mut pcm_bytes = Vec::with_capacity(visemes.len() * samples_per_frame * 2);

    for (i, v) in visemes.iter().enumerate() {
        let amp = (v.jaw_open * 0.25).clamp(0.0, 0.25);
        for s in 0..samples_per_frame {
            let t = ((i * samples_per_frame + s) as f32) / (SAMPLE_RATE_HZ as f32);
            let sample_f = (2.0 * std::f32::consts::PI * base_pitch_hz * t).sin() * amp;
            let sample_i16 = (sample_f * 32767.0) as i16;
            pcm_bytes.extend_from_slice(&sample_i16.to_le_bytes());
        }
    }

    let mut viseme_bytes = Vec::with_capacity(visemes.len() * 21);
    for v in &visemes {
        viseme_bytes.extend_from_slice(&v.to_bytes());
    }
    (pcm_bytes, viseme_bytes)
}

/// Packages PCM audio and 40 fps visemes into 20-byte-header `BinaryFrame` packets.
pub fn build_voice_frames(npc_id: &str, seq_base: u16, text: &str, speed: f32) -> (Vec<u8>, Vec<u8>) {
    let pitch = 150.0 * speed.clamp(0.75, 1.35);
    let (pcm, visemes) = synthesize_cadence_pcm(text, pitch);
    let npc_hash = fnv1a_32(npc_id);

    let viseme_frame = BinaryFrame {
        frame_type: BinaryFrameType::VisemeTrack40fps,
        is_final: true,
        seq: seq_base,
        npc_hash,
        timestamp_ms: 0,
        payload: visemes,
    }
    .encode();

    let pcm_frame = BinaryFrame {
        frame_type: BinaryFrameType::PcmAudio16k,
        is_final: true,
        seq: seq_base.wrapping_add(1),
        npc_hash,
        timestamp_ms: 0,
        payload: pcm,
    }
    .encode();

    (viseme_frame, pcm_frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_frames_decode_cleanly_with_matching_npc_hash() {
        let (vis_bytes, pcm_bytes) = build_voice_frames("torin_blacksmith", 10, "Keep magic out.", 0.92);
        let vis = BinaryFrame::decode(&vis_bytes).unwrap();
        let pcm = BinaryFrame::decode(&pcm_bytes).unwrap();
        assert_eq!(vis.frame_type, BinaryFrameType::VisemeTrack40fps);
        assert_eq!(pcm.frame_type, BinaryFrameType::PcmAudio16k);
        assert_eq!(vis.npc_hash, pcm.npc_hash);
        assert!(!vis.payload.is_empty());
        assert!(!pcm.payload.is_empty());
    }
}
