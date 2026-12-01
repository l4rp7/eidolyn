#!/usr/bin/env python3
"""Zero-dependency interactive WebSocket playtest CLI for eidolyn (examples/world_pack)."""

import base64
import json
import os
import socket
import struct
import sys


def ws_connect(host: str, port: int) -> socket.socket:
    sock = socket.create_connection((host, port), timeout=5)
    key = base64.b64encode(os.urandom(16)).decode()
    req = (
        f"GET / HTTP/1.1\r\n"
        f"Host: {host}:{port}\r\n"
        f"Upgrade: websocket\r\n"
        f"Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\n"
        f"Sec-WebSocket-Version: 13\r\n\r\n"
    )
    sock.sendall(req.encode())
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            raise RuntimeError("WebSocket handshake closed unexpectedly")
        buf += chunk
    if b"101 Switching Protocols" not in buf:
        raise RuntimeError(f"Handshake failed: {buf.decode(errors='replace')}")
    return sock


def ws_send_text(sock: socket.socket, text: str) -> None:
    payload = text.encode("utf-8")
    mask = os.urandom(4)
    header = bytearray([0x81])
    n = len(payload)
    if n < 126:
        header.append(0x80 | n)
    elif n <= 65535:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", n))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", n))
    header.extend(mask)
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    sock.sendall(bytes(header) + masked)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    out = bytearray()
    while len(out) < n:
        chunk = sock.recv(n - len(out))
        if not chunk:
            raise EOFError("Connection closed")
        out.extend(chunk)
    return bytes(out)


def ws_recv(sock: socket.socket):
    h0, h1 = recv_exact(sock, 2)
    opcode = h0 & 0x0F
    length = h1 & 0x7F
    if length == 126:
        length = struct.unpack("!H", recv_exact(sock, 2))[0]
    elif length == 127:
        length = struct.unpack("!Q", recv_exact(sock, 8))[0]
    payload = recv_exact(sock, length)
    return opcode, payload


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 7777
    sock = ws_connect("127.0.0.1", port)
    npc = "torin_blacksmith"
    print(f"Connected to eidolyn on ws://127.0.0.1:{port} (active NPC: {npc})")
    print("Commands: /npc <id> | /near <meters> | /flag <id> <true|false> | /save | /quit")

    ws_send_text(sock, json.dumps({"type": "update_proximity", "npc_id": npc, "distance_m": 10.0}))
    _, ack = ws_recv(sock)
    print(f"[proximity] {ack.decode()}")

    while True:
        try:
            line = input(f"\nYou -> {npc}> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line or line == "/quit":
            break
        if line.startswith("/npc "):
            npc = line.split()[1]
            print(f"Switched active NPC to {npc}")
            continue
        if line.startswith("/near "):
            dist = float(line.split()[1])
            ws_send_text(sock, json.dumps({"type": "update_proximity", "npc_id": npc, "distance_m": dist}))
            _, resp = ws_recv(sock)
            print(resp.decode())
            continue
        if line.startswith("/flag "):
            _, fid, val = line.split()
            ws_send_text(sock, json.dumps({"type": "set_story_flag", "flag_id": fid, "value": val.lower() == "true"}))
            _, resp = ws_recv(sock)
            print(resp.decode())
            continue
        if line == "/save":
            ws_send_text(sock, json.dumps({"type": "save_snapshot"}))
            _, resp = ws_recv(sock)
            print(resp.decode())
            continue

        ws_send_text(sock, json.dumps({"type": "player_turn", "npc_id": npc, "text": line, "zone": "ironhaven_forge"}))
        _, turn_raw = ws_recv(sock)
        _, vis_raw = ws_recv(sock)
        _, pcm_raw = ws_recv(sock)
        turn = json.loads(turn_raw.decode())
        print(f"{turn['npc_id']} [{turn['emotion']['tag']}]: {turn['speech']}")
        print(f"  action={turn['action']} | visemes={len(vis_raw)-20}B | pcm={len(pcm_raw)-20}B")


if __name__ == "__main__":
    main()
