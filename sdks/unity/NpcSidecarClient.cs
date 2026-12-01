// Drop-in Unity C# WebSocket client SDK for npc-sidecar (Apache-2.0).
// Auto-launches sidecar-daemon, multiplexes JSON control packets + 20-byte binary PCM/viseme frames.

using System;
using System.Diagnostics;
using System.Net.WebSockets;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using UnityEngine;

namespace NpcSidecar
{
    public class NpcSidecarClient : MonoBehaviour
    {
        [Header("Sidecar Configuration")]
        public string daemonExecutablePath = "StreamingAssets/npc-sidecar/sidecar-daemon";
        public string worldPackPath = "StreamingAssets/world_pack";
        public string savePath = "npc_save.tsv";
        public int port = 7777;

        public event Action<string> OnNpcTurnJson;
        public event Action<uint, byte[]> OnVisemeTrack40fps;
        public event Action<uint, byte[]> OnPcmAudio16k;

        private Process _daemonProcess;
        private ClientWebSocket _ws;
        private CancellationTokenSource _cts;

        private async void Start()
        {
            _cts = new CancellationTokenSource();
            LaunchDaemon();
            await Task.Delay(400);
            await ConnectAsync();
        }

        private void LaunchDaemon()
        {
            var pid = Process.GetCurrentProcess().Id;
            var psi = new ProcessStartInfo
            {
                FileName = daemonExecutablePath,
                Arguments = $"--world \"{worldPackPath}\" --save \"{savePath}\" --port {port} --parent-pid {pid}",
                UseShellExecute = false,
                CreateNoWindow = true
            };
            _daemonProcess = Process.Start(psi);
        }

        private async Task ConnectAsync()
        {
            _ws = new ClientWebSocket();
            await _ws.ConnectAsync(new Uri($"ws://127.0.0.1:{port}"), _cts.Token);
            _ = ReceiveLoopAsync();
        }

        public Task SendProximityAsync(string npcId, float distanceMeters) =>
            SendTextAsync($"{{\"type\":\"update_proximity\",\"npc_id\":\"{npcId}\",\"distance_m\":{distanceMeters:F2}}}");

        public Task SetStoryFlagAsync(string flagId, bool value) =>
            SendTextAsync($"{{\"type\":\"set_story_flag\",\"flag_id\":\"{flagId}\",\"value\":{(value ? "true" : "false")}}}");

        public Task SendPlayerTurnAsync(string npcId, string text, string zone) =>
            SendTextAsync($"{{\"type\":\"player_turn\",\"npc_id\":\"{npcId}\",\"text\":\"{Escape(text)}\",\"zone\":\"{zone}\"}}");

        public Task SaveSnapshotAsync() => SendTextAsync("{\"type\":\"save_snapshot\"}");

        private async Task SendTextAsync(string json)
        {
            if (_ws?.State != WebSocketState.Open) return;
            var bytes = Encoding.UTF8.GetBytes(json);
            await _ws.SendAsync(new ArraySegment<byte>(bytes), WebSocketMessageType.Text, true, _cts.Token);
        }

        private async Task ReceiveLoopAsync()
        {
            var buf = new byte[131072];
            while (_ws?.State == WebSocketState.Open && !_cts.IsCancellationRequested)
            {
                var res = await _ws.ReceiveAsync(new ArraySegment<byte>(buf), _cts.Token);
                if (res.MessageType == WebSocketMessageType.Close) break;
                if (res.MessageType == WebSocketMessageType.Text)
                {
                    OnNpcTurnJson?.Invoke(Encoding.UTF8.GetString(buf, 0, res.Count));
                }
                else if (res.MessageType == WebSocketMessageType.Binary && res.Count >= 20)
                {
                    // Parse 20-byte NPCS binary header
                    byte frameType = buf[4];
                    uint npcHash = BitConverter.ToUInt32(buf, 8);
                    int payloadLen = (int)BitConverter.ToUInt32(buf, 16);
                    var payload = new byte[Math.Min(payloadLen, res.Count - 20)];
                    Buffer.BlockCopy(buf, 20, payload, 0, payload.Length);
                    if (frameType == 1) OnPcmAudio16k?.Invoke(npcHash, payload);
                    else if (frameType == 2) OnVisemeTrack40fps?.Invoke(npcHash, payload);
                }
            }
        }

        private static string Escape(string s) => s.Replace("\\", "\\\\").Replace("\"", "\\\"");

        private void OnApplicationQuit()
        {
            _cts?.Cancel();
            _ws?.Dispose();
            if (_daemonProcess != null && !_daemonProcess.HasExited) _daemonProcess.Kill();
        }
    }
}
