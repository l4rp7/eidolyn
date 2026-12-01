# Drop-in Godot 4 GDScript WebSocket client for npc-sidecar (Apache-2.0).
extends Node
class_name NpcSidecarClient

signal npc_turn_received(packet: Dictionary)
signal viseme_track_received(npc_hash: int, payload: PackedByteArray)
signal pcm_audio_received(npc_hash: int, payload: PackedByteArray)

@export var ws_url: String = "ws://127.0.0.1:7777"
var _ws := WebSocketPeer.new()

func _ready() -> void:
	_ws.connect_to_url(ws_url)

func _process(_delta: float) -> void:
	_ws.poll()
	if _ws.get_ready_state() != WebSocketPeer.STATE_OPEN:
		return
	while _ws.get_available_packet_count() > 0:
		var pkt: PackedByteArray = _ws.get_packet()
		if _ws.was_string_packet():
			var parsed = JSON.parse_string(pkt.get_string_from_utf8())
			if typeof(parsed) == TYPE_DICTIONARY:
				emit_signal("npc_turn_received", parsed)
		elif pkt.size() >= 20 and pkt.slice(0, 4) == "NPCS".to_ascii_buffer():
			var frame_type := pkt[4]
			var npc_hash := pkt.decode_u32(8)
			var payload := pkt.slice(20)
			if frame_type == 1:
				emit_signal("pcm_audio_received", npc_hash, payload)
			elif frame_type == 2:
				emit_signal("viseme_track_received", npc_hash, payload)

func send_proximity(npc_id: String, distance_m: float) -> void:
	_ws.send_text(JSON.stringify({"type": "update_proximity", "npc_id": npc_id, "distance_m": distance_m}))

func set_story_flag(flag_id: String, value: bool) -> void:
	_ws.send_text(JSON.stringify({"type": "set_story_flag", "flag_id": flag_id, "value": value}))

func send_player_turn(npc_id: String, text: String, zone: String) -> void:
	_ws.send_text(JSON.stringify({"type": "player_turn", "npc_id": npc_id, "text": text, "zone": zone}))
