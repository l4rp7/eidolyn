// Drop-in Unity C# client SDK (~110 lines) for npc-sidecar (Apache-2.0).
// Auto-launches sidecar-daemon with parent-PID watchdog and streams NPC dialogue, emotions, and actions.

using System;
using System.Diagnostics;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Threading.Tasks;
using UnityEngine;

namespace NpcSidecar
{
    public class NpcSidecarClient : MonoBehaviour
    {
        [Header("Sidecar Configuration")]
        public string daemonExecutablePath = "StreamingAssets/npc-sidecar/sidecar-daemon";
        public string worldPackPath = "StreamingAssets/world_pack";
        public int port = 7777;

        public event Action<string> OnNpcTurnJson;

        private Process _daemonProcess;
        private TcpClient _tcp;
        private StreamWriter _writer;
        private StreamReader _reader;

        private async void Start()
        {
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
                Arguments = $"--world \"{worldPackPath}\" --port {port} --parent-pid {pid}",
                UseShellExecute = false,
                CreateNoWindow = true
            };
            _daemonProcess = Process.Start(psi);
        }

        private async Task ConnectAsync()
        {
            _tcp = new TcpClient();
            await _tcp.ConnectAsync("127.0.0.1", port);
            var stream = _tcp.GetStream();
            _writer = new StreamWriter(stream, Encoding.UTF8) { AutoFlush = true };
            _reader = new StreamReader(stream, Encoding.UTF8);
            _ = ReadLoopAsync();
        }

        public Task SendProximityAsync(string npcId, float distanceMeters) =>
            SendRawAsync($"{{\"type\":\"update_proximity\",\"npc_id\":\"{npcId}\",\"distance_m\":{distanceMeters:F2}}}");

        public Task SetStoryFlagAsync(string flagId, bool value) =>
            SendRawAsync($"{{\"type\":\"set_story_flag\",\"flag_id\":\"{flagId}\",\"value\":{(value ? "true" : "false")}}}");

        public Task SendPlayerTurnAsync(string npcId, string text, string zone) =>
            SendRawAsync($"{{\"type\":\"player_turn\",\"npc_id\":\"{npcId}\",\"text\":\"{Escape(text)}\",\"zone\":\"{zone}\"}}");

        private async Task SendRawAsync(string jsonLine)
        {
            if (_writer != null) await _writer.WriteLineAsync(jsonLine);
        }

        private async Task ReadLoopAsync()
        {
            while (_reader != null)
            {
                var line = await _reader.ReadLineAsync();
                if (line == null) break;
                OnNpcTurnJson?.Invoke(line);
            }
        }

        private static string Escape(string s) => s.Replace("\\", "\\\\").Replace("\"", "\\\"");

        private void OnApplicationQuit()
        {
            _tcp?.Close();
            if (_daemonProcess != null && !_daemonProcess.HasExited)
                _daemonProcess.Kill();
        }
    }
}
