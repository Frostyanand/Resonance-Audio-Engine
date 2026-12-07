using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using System.Web.Script.Serialization;
using Microsoft.Win32;

namespace JarvisCore
{
    internal static class JsonUtil
    {
        private static readonly JavaScriptSerializer Serializer = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };

        public static string Serialize(object obj)
        {
            return Serializer.Serialize(obj);
        }

        public static Dictionary<string, object> ParseObject(string json)
        {
            if (string.IsNullOrWhiteSpace(json)) return new Dictionary<string, object>();
            var obj = Serializer.DeserializeObject(json) as Dictionary<string, object>;
            return obj ?? new Dictionary<string, object>();
        }

        public static object TryParseAny(string json)
        {
            if (string.IsNullOrWhiteSpace(json)) return null;
            try { return Serializer.DeserializeObject(json); }
            catch { return null; }
        }

        public static string GetStr(Dictionary<string, object> d, string key, string def = "")
        {
            if (d == null || !d.ContainsKey(key) || d[key] == null) return def;
            return Convert.ToString(d[key]);
        }

        public static int GetInt(Dictionary<string, object> d, string key, int def = 0)
        {
            if (d == null || !d.ContainsKey(key) || d[key] == null) return def;
            int val;
            return int.TryParse(Convert.ToString(d[key]), out val) ? val : def;
        }

        public static double GetDouble(Dictionary<string, object> d, string key, double def = 0.0)
        {
            if (d == null || !d.ContainsKey(key) || d[key] == null) return def;
            double val;
            return double.TryParse(Convert.ToString(d[key]), System.Globalization.NumberStyles.Any, System.Globalization.CultureInfo.InvariantCulture, out val) ? val : def;
        }

        public static bool GetBool(Dictionary<string, object> d, string key, bool def = false)
        {
            if (d == null || !d.ContainsKey(key) || d[key] == null) return def;
            if (d[key] is bool) return (bool)d[key];
            bool val;
            return bool.TryParse(Convert.ToString(d[key]), out val) ? val : def;
        }
    }

    internal static class HardwareProbe
    {
        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Auto)]
        private class MEMORYSTATUSEX
        {
            public uint dwLength;
            public uint dwMemoryLoad;
            public ulong ullTotalPhys;
            public ulong ullAvailPhys;
            public ulong ullTotalPageFile;
            public ulong ullAvailPageFile;
            public ulong ullTotalVirtual;
            public ulong ullAvailVirtual;
            public ulong ullAvailExtendedVirtual;
            public MEMORYSTATUSEX()
            {
                dwLength = (uint)Marshal.SizeOf(typeof(MEMORYSTATUSEX));
            }
        }

        [return: MarshalAs(UnmanagedType.Bool)]
        [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
        private static extern bool GlobalMemoryStatusEx([In, Out] MEMORYSTATUSEX lpBuffer);

        private static string GetCpuName()
        {
            try
            {
                using (var key = Registry.LocalMachine.OpenSubKey(@"HARDWARE\DESCRIPTION\System\CentralProcessor\0"))
                {
                    if (key != null)
                    {
                        var val = key.GetValue("ProcessorNameString") as string;
                        if (!string.IsNullOrWhiteSpace(val))
                            return Regex.Replace(val.Trim(), @"\s+", " ");
                    }
                }
            }
            catch { }
            return Environment.GetEnvironmentVariable("PROCESSOR_IDENTIFIER") ?? "Unknown x64 CPU";
        }

        private static string FindNvidiaSmi()
        {
            string[] candidates = new[]
            {
                "nvidia-smi.exe",
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.System), "nvidia-smi.exe"),
                Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.ProgramFiles), "NVIDIA Corporation", "NVSMI", "nvidia-smi.exe")
            };
            foreach (var c in candidates)
            {
                if (c == "nvidia-smi.exe")
                {
                    var pathEnv = Environment.GetEnvironmentVariable("PATH") ?? "";
                    foreach (var dir in pathEnv.Split(';'))
                    {
                        if (string.IsNullOrWhiteSpace(dir)) continue;
                        var p = Path.Combine(dir.Trim(), "nvidia-smi.exe");
                        if (File.Exists(p)) return p;
                    }
                }
                else if (File.Exists(c))
                {
                    return c;
                }
            }
            return null;
        }

        public static Dictionary<string, object> Probe(string coreRoot)
        {
            var mem = new MEMORYSTATUSEX();
            ulong totalBytes = 0;
            ulong freeBytes = 0;
            if (GlobalMemoryStatusEx(mem))
            {
                totalBytes = mem.ullTotalPhys;
                freeBytes = mem.ullAvailPhys;
            }
            double totalRamMb = Math.Round(totalBytes / (1024.0 * 1024.0), 0);
            double freeRamMb = Math.Round(freeBytes / (1024.0 * 1024.0), 0);
            double totalRamGb = Math.Round(totalBytes / (1024.0 * 1024.0 * 1024.0), 2);
            double freeRamGb = Math.Round(freeBytes / (1024.0 * 1024.0 * 1024.0), 2);

            bool gpuFound = false;
            string gpuName = "None detected";
            string driverVersion = "N/A";
            int totalVramMb = 0;
            int freeVramMb = 0;
            string smiPath = FindNvidiaSmi();

            if (!string.IsNullOrEmpty(smiPath))
            {
                try
                {
                    var psi = new ProcessStartInfo
                    {
                        FileName = smiPath,
                        Arguments = "--query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader,nounits",
                        UseShellExecute = false,
                        RedirectStandardOutput = true,
                        RedirectStandardError = true,
                        CreateNoWindow = true
                    };
                    using (var proc = Process.Start(psi))
                    {
                        string output = proc.StandardOutput.ReadToEnd();
                        proc.WaitForExit(3000);
                        if (!string.IsNullOrWhiteSpace(output))
                        {
                            var lines = output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
                            if (lines.Length > 0)
                            {
                                var parts = lines[0].Split(',');
                                if (parts.Length >= 4)
                                {
                                    gpuFound = true;
                                    gpuName = parts[0].Trim();
                                    driverVersion = parts[1].Trim();
                                    int.TryParse(parts[2].Trim(), out totalVramMb);
                                    int.TryParse(parts[3].Trim(), out freeVramMb);
                                }
                            }
                        }
                    }
                }
                catch { }
            }

            double totalVramGb = Math.Round(totalVramMb / 1024.0, 2);
            double freeVramGb = Math.Round(freeVramMb / 1024.0, 2);

            string tier = "cpu_only";
            string gpuStatus = "Unavailable (CPU-only)";
            if (gpuFound)
            {
                if (totalVramMb >= 20000)
                {
                    tier = "workstation_20gb_plus";
                    gpuStatus = "Workstation (Full GPU offload + multi-model concurrency)";
                }
                else if (totalVramMb >= 11500)
                {
                    tier = "mid_12gb_vram";
                    gpuStatus = "Optimal for 7B-14B (Full GPU VRAM offload)";
                }
                else if (totalVramMb >= 4000)
                {
                    tier = "laptop_hybrid_vram";
                    gpuStatus = "Supported (Hybrid GPU/CPU offload - partial VRAM offload)";
                }
                else
                {
                    tier = "low_vram";
                    gpuStatus = "Limited (Low VRAM - CPU fallback likely)";
                }
            }

            string ollamaExe = Path.Combine(coreRoot, "runtime", "ollama", "ollama.exe");
            string llamaServerExe = Path.Combine(coreRoot, "runtime", "ollama", "lib", "ollama", "llama-server.exe");
            string uvExe = Path.Combine(coreRoot, "toolchain", "uv.exe");

            return new Dictionary<string, object>
            {
                { "probed_utc", DateTime.UtcNow.ToString("o") },
                { "os", Environment.OSVersion.VersionString },
                { "is_64bit", Environment.Is64BitOperatingSystem },
                { "cpu", GetCpuName() },
                { "logical_processors", Environment.ProcessorCount },
                { "total_ram_mb", (long)totalRamMb },
                { "free_ram_mb", (long)freeRamMb },
                { "total_ram_gb", totalRamGb },
                { "free_ram_gb", freeRamGb },
                { "nvidia_gpu_found", gpuFound },
                { "nvidia_gpu_name", gpuName },
                { "nvidia_driver_version", driverVersion },
                { "total_vram_mb", totalVramMb },
                { "free_vram_mb", freeVramMb },
                { "total_vram_gb", totalVramGb },
                { "free_vram_gb", freeVramGb },
                { "tier", tier },
                { "gpu_acceleration_status", gpuStatus },
                {
                    "recommendations",
                    new Dictionary<string, object>
                    {
                        { "compact_model_ctx", ComputeAdaptiveContext(totalRamGb, freeRamGb, totalVramGb, 5.5, "qwen3.5:9b") },
                        { "mid_14b_ctx", ComputeAdaptiveContext(totalRamGb, freeRamGb, totalVramGb, 8.5, "qwen2.5-coder:14b") },
                        { "num_parallel", totalVramGb >= 16.0 ? 2 : 1 },
                        { "prefer_exclusive_gpu_leases", totalVramMb < 12000 },
                        { "audio_tier", totalVramMb >= 20000 ? "workstation_24gb" : (totalVramMb >= 10000 ? "mid_12gb" : (gpuFound && totalVramMb >= 4000 ? "laptop_6gb" : "cpu_only")) }
                    }
                },
                {
                    "runtimes_available",
                    new Dictionary<string, object>
                    {
                        { "ollama", File.Exists(ollamaExe) },
                        { "llama_server", File.Exists(llamaServerExe) },
                        { "uv", File.Exists(uvExe) },
                        { "sqlite3", File.Exists(Path.Combine(coreRoot, "tools", "sqlite3.exe")) },
                        { "ripgrep", File.Exists(Path.Combine(coreRoot, "tools", "rg.exe")) }
                    }
                }
            };
        }

        public static int ComputeAdaptiveContext(double totalRamGb, double freeRamGb, double vramGb, double modelSizeGb, string modelTag)
        {
            string tag = (modelTag ?? "").ToLowerInvariant();
            bool isSmallCompact = (modelSizeGb > 0 && modelSizeGb <= 6.8) || Regex.IsMatch(tag, @"(^|[:\-_])(1b|2b|3b|4b|7b|8b|9b)($|[:\-_])");
            bool isMoeWorkstation = Regex.IsMatch(tag, @"(30b-a3b|35b-a3b|qwen4)");
            bool isLarge24Plus = (modelSizeGb > 12.0) || Regex.IsMatch(tag, @"(^|[:\-_])(24b|27b|30b|32b|35b|70b|devstral|qwen4)($|[:\-_])");

            if (isSmallCompact)
            {
                if (totalRamGb >= 30 || vramGb >= 16) return 65536;
                if (vramGb > 0 && vramGb < 10 && totalRamGb < 24) return 16384;
                if (totalRamGb >= 14) return 32768;
                return 16384;
            }
            if (isLarge24Plus)
            {
                if (isMoeWorkstation && (totalRamGb >= 48 || vramGb >= 24)) return 65536;
                if (totalRamGb >= 48 || vramGb >= 24) return 32768;
                if (totalRamGb >= 30 || vramGb >= 16) return 24576;
                if (totalRamGb >= 22) return 16384;
                return 8192;
            }
            if (totalRamGb >= 30 || vramGb >= 16) return 32768;
            if (totalRamGb >= 20 || vramGb >= 12) return 24576;
            if (totalRamGb >= 14)
            {
                if (freeRamGb < 8.0 && vramGb < 10) return 12288;
                return 16384;
            }
            return 8192;
        }
    }

    internal static class ModelScanner
    {
        private static readonly HashSet<string> ModelExts = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            ".gguf", ".safetensors", ".ckpt", ".onnx", ".pt", ".pth", ".bin"
        };

        private static void ScanSingleModelsDir(
            string moduleName,
            string domain,
            string domainDir,
            List<Dictionary<string, object>> entries,
            List<string> domains,
            Dictionary<string, string> moduleModelDirs)
        {
            if (string.IsNullOrWhiteSpace(domainDir) || !Directory.Exists(domainDir)) return;
            string fullDir = Path.GetFullPath(domainDir);
            if (!domains.Contains(domain)) domains.Add(domain);
            if (!moduleModelDirs.ContainsKey(domain)) moduleModelDirs[domain] = fullDir;

            var seenTags = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            // 1. Ollama manifests-v2 & manifests inside this module's models directory
            string[] manifestRoots = new[]
            {
                Path.Combine(fullDir, "manifests-v2"),
                Path.Combine(fullDir, "manifests")
            };
            foreach (var mRoot in manifestRoots)
            {
                if (!Directory.Exists(mRoot)) continue;
                foreach (var mf in Directory.GetFiles(mRoot, "*", SearchOption.AllDirectories))
                {
                    if (mf.EndsWith("schema.json", StringComparison.OrdinalIgnoreCase)) continue;
                    string rel = mf.Substring(mRoot.Length).TrimStart('\\', '/');
                    var parts = rel.Split(new[] { '\\', '/' }, StringSplitOptions.RemoveEmptyEntries);
                    string tag = parts.Length >= 4
                        ? parts[2] + ":" + parts[3]
                        : (parts.Length >= 2 ? string.Join(":", parts) : Path.GetFileName(mf));

                    if (!seenTags.Add(tag)) continue;

                    long totalBytes = 0;
                    try
                    {
                        var parsed = JsonUtil.TryParseAny(File.ReadAllText(mf, Encoding.UTF8)) as Dictionary<string, object>;
                        if (parsed != null && parsed.ContainsKey("layers"))
                        {
                            var layers = parsed["layers"] as object[];
                            if (layers != null)
                            {
                                foreach (var l in layers)
                                {
                                    var ld = l as Dictionary<string, object>;
                                    if (ld != null && ld.ContainsKey("size"))
                                    {
                                        long sz;
                                        if (long.TryParse(Convert.ToString(ld["size"]), out sz)) totalBytes += sz;
                                    }
                                }
                            }
                        }
                    }
                    catch { }

                    double sizeGb = Math.Round(totalBytes / (1024.0 * 1024.0 * 1024.0), 2);
                    int vramEstMb = totalBytes > 0 ? (int)Math.Ceiling((totalBytes / (1024.0 * 1024.0)) * 1.12) : 4096;

                    entries.Add(new Dictionary<string, object>
                    {
                        { "id", domain + "/" + tag },
                        { "tag", tag },
                        { "domain", domain },
                        { "module", moduleName },
                        { "format", "ollama" },
                        { "engine_hint", "ollama" },
                        { "ollama_models_dir", fullDir },
                        { "path", mf },
                        { "size_bytes", totalBytes },
                        { "size_gb", sizeGb },
                        { "vram_est_mb", vramEstMb }
                    });
                }
            }

            // 2. Standalone model files (.gguf, .safetensors, .onnx, etc.) skipping Ollama internal dirs
            foreach (var file in Directory.GetFiles(fullDir, "*", SearchOption.AllDirectories))
            {
                string rel = file.Substring(fullDir.Length).TrimStart('\\', '/');
                var relParts = rel.Split(new[] { '\\', '/' }, StringSplitOptions.RemoveEmptyEntries);
                string top = relParts.Length > 0 ? relParts[0] : "";
                if (top.Equals("blobs", StringComparison.OrdinalIgnoreCase) ||
                    top.Equals("manifests", StringComparison.OrdinalIgnoreCase) ||
                    top.Equals("manifests-v2", StringComparison.OrdinalIgnoreCase) ||
                    top.Equals("metadata", StringComparison.OrdinalIgnoreCase))
                {
                    continue;
                }

                string ext = Path.GetExtension(file);
                if (!ModelExts.Contains(ext)) continue;

                var fi = new FileInfo(file);
                double sizeGb = Math.Round(fi.Length / (1024.0 * 1024.0 * 1024.0), 2);
                int vramEstMb = fi.Length > 0 ? (int)Math.Ceiling((fi.Length / (1024.0 * 1024.0)) * 1.15) : 2048;
                string fmt = ext.TrimStart('.').ToLowerInvariant();
                string engineHint = fmt == "gguf" ? "llama-server" : "python-cuda";
                string stem = Regex.Replace(Path.GetFileNameWithoutExtension(file).ToLowerInvariant(), @"[^a-z0-9_\-\.]", "-").Trim('-');
                string customTag = fmt == "gguf" ? ("custom-" + stem) : stem;

                entries.Add(new Dictionary<string, object>
                {
                    { "id", domain + "/" + rel.Replace('\\', '/') },
                    { "tag", customTag },
                    { "domain", domain },
                    { "module", moduleName },
                    { "format", fmt },
                    { "engine_hint", engineHint },
                    { "ollama_models_dir", fullDir },
                    { "path", file },
                    { "size_bytes", fi.Length },
                    { "size_gb", sizeGb },
                    { "vram_est_mb", vramEstMb }
                });
            }
        }

        private static string MapModuleFolderToDomain(string folderName)
        {
            if (string.Equals(folderName, "Portable_Agentic-dev-kit", StringComparison.OrdinalIgnoreCase) ||
                string.Equals(folderName, "agentic-dev-kit", StringComparison.OrdinalIgnoreCase))
            {
                return "agentic-coding";
            }
            if (string.Equals(folderName, "audio-engine", StringComparison.OrdinalIgnoreCase))
            {
                return "audio-engine";
            }
            return folderName.ToLowerInvariant();
        }

        public static Dictionary<string, object> ScanWorkspace(string jarvisRoot, string coreRoot)
        {
            var entries = new List<Dictionary<string, object>>();
            var domains = new List<string>();
            var moduleModelDirs = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            var scannedDirs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

            // 1. Check if jarvisRoot itself is a standalone module (e.g. core inside Portable-Agentic-Dev-Kit/core or Jarvis-Audio-Engine/core)
            string rootModels = Path.Combine(jarvisRoot, "models");
            if (Directory.Exists(rootModels))
            {
                bool isDirectOllamaModule =
                    Directory.Exists(Path.Combine(rootModels, "manifests")) ||
                    Directory.Exists(Path.Combine(rootModels, "manifests-v2")) ||
                    Directory.Exists(Path.Combine(rootModels, "blobs")) ||
                    Directory.Exists(Path.Combine(rootModels, "imports"));
                bool isDirectAudioModule =
                    Directory.Exists(Path.Combine(rootModels, "vad")) ||
                    Directory.Exists(Path.Combine(rootModels, "asr")) ||
                    Directory.Exists(Path.Combine(rootModels, "tts")) ||
                    File.Exists(Path.Combine(jarvisRoot, "requirements-speech.txt"));

                if (isDirectOllamaModule)
                {
                    string modName = Path.GetFileName(jarvisRoot.TrimEnd('\\', '/'));
                    string full = Path.GetFullPath(rootModels);
                    if (scannedDirs.Add(full))
                    {
                        ScanSingleModelsDir(modName, "agentic-coding", full, entries, domains, moduleModelDirs);
                    }
                }
                else if (isDirectAudioModule)
                {
                    string modName = Path.GetFileName(jarvisRoot.TrimEnd('\\', '/'));
                    string full = Path.GetFullPath(rootModels);
                    if (scannedDirs.Add(full))
                    {
                        ScanSingleModelsDir(modName, "audio-engine", full, entries, domains, moduleModelDirs);
                    }
                }
                else
                {
                    // Legacy subfolder scan if present
                    foreach (var sub in Directory.GetDirectories(rootModels))
                    {
                        string dom = Path.GetFileName(sub);
                        if (string.IsNullOrWhiteSpace(dom) || dom.StartsWith(".")) continue;
                        string full = Path.GetFullPath(sub);
                        if (scannedDirs.Add(full))
                        {
                            ScanSingleModelsDir(dom, dom, full, entries, domains, moduleModelDirs);
                        }
                    }
                }
            }

            // 2. Scan modules/*/models (e.g., modules/audio-engine/models)
            string modulesContainer = Path.Combine(jarvisRoot, "modules");
            if (Directory.Exists(modulesContainer))
            {
                foreach (var modDir in Directory.GetDirectories(modulesContainer))
                {
                    string mName = Path.GetFileName(modDir);
                    if (string.IsNullOrWhiteSpace(mName) || mName.StartsWith(".")) continue;
                    string candidate = Path.Combine(modDir, "models");
                    if (Directory.Exists(candidate))
                    {
                        string full = Path.GetFullPath(candidate);
                        if (scannedDirs.Add(full))
                        {
                            ScanSingleModelsDir(mName, MapModuleFolderToDomain(mName), full, entries, domains, moduleModelDirs);
                        }
                    }
                }
            }

            // 3. Scan top-level module folders inside jarvisRoot having an internal models/ directory (e.g., Portable_Agentic-dev-kit/models)
            if (Directory.Exists(jarvisRoot))
            {
                foreach (var sibDir in Directory.GetDirectories(jarvisRoot))
                {
                    string sName = Path.GetFileName(sibDir);
                    if (string.IsNullOrWhiteSpace(sName) || sName.StartsWith(".") ||
                        sName.Equals("core", StringComparison.OrdinalIgnoreCase) ||
                        sName.Equals("modules", StringComparison.OrdinalIgnoreCase) ||
                        sName.Equals("models", StringComparison.OrdinalIgnoreCase) ||
                        sName.Equals("workspaces", StringComparison.OrdinalIgnoreCase) ||
                        sName.Equals("workspace", StringComparison.OrdinalIgnoreCase) ||
                        sName.Equals("docs", StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }
                    string candidate = Path.Combine(sibDir, "models");
                    if (Directory.Exists(candidate))
                    {
                        string full = Path.GetFullPath(candidate);
                        if (scannedDirs.Add(full))
                        {
                            ScanSingleModelsDir(sName, MapModuleFolderToDomain(sName), full, entries, domains, moduleModelDirs);
                        }
                    }
                }
            }

            // 4. Optional explicit core/modules.json registration
            string regFile = Path.Combine(coreRoot, "modules.json");
            if (File.Exists(regFile))
            {
                try
                {
                    var reg = JsonUtil.TryParseAny(File.ReadAllText(regFile, Encoding.UTF8)) as Dictionary<string, object>;
                    if (reg != null)
                    {
                        foreach (var kv in reg)
                        {
                            string p = Convert.ToString(kv.Value);
                            if (string.IsNullOrWhiteSpace(p)) continue;
                            if (!Path.IsPathRooted(p)) p = Path.GetFullPath(Path.Combine(jarvisRoot, p));
                            if (Directory.Exists(p) && scannedDirs.Add(Path.GetFullPath(p)))
                            {
                                ScanSingleModelsDir(kv.Key, MapModuleFolderToDomain(kv.Key), p, entries, domains, moduleModelDirs);
                            }
                        }
                    }
                }
                catch { }
            }

            return new Dictionary<string, object>
            {
                { "scanned_utc", DateTime.UtcNow.ToString("o") },
                { "jarvis_root", jarvisRoot },
                { "models_mode", "per_module" },
                { "module_model_dirs", moduleModelDirs },
                { "domains", domains },
                { "count", entries.Count },
                { "models", entries }
            };
        }
    }

    internal sealed class LeaseConflictException : Exception
    {
        public int StatusCode { get; private set; }
        public string Code { get; private set; }
        public LeaseConflictException(int statusCode, string code, string message) : base(message)
        {
            StatusCode = statusCode;
            Code = code;
        }
    }

    internal sealed class LeaseRecord
    {
        public string LeaseId;
        public string Module;
        public string Engine;
        public string Model;
        public string BaseModel;
        public string Domain;
        public string ModelsDir;
        public string ModelPath;
        public int Port;
        public string EndpointUrl;
        public int WorkerPid;
        public int NumCtx;
        public string KvCacheType;
        public bool FlashAttention;
        public int NumParallel;
        public int VramEstMb;
        public int RamEstMb;
        public int Priority;
        public bool Exclusive;
        public bool ProtectedP0;
        public DateTime CreatedUtc;
        public DateTime LastHeartbeatUtc;
        public int TtlSec;
        public string Status;

        public Dictionary<string, object> ToDict()
        {
            return new Dictionary<string, object>
            {
                { "lease_id", LeaseId },
                { "module", Module },
                { "engine", Engine },
                { "model", Model },
                { "base_model", BaseModel },
                { "domain", Domain },
                { "models_dir", ModelsDir },
                { "model_path", ModelPath },
                { "port", Port },
                { "endpoint_url", EndpointUrl },
                { "worker_pid", WorkerPid },
                { "num_ctx", NumCtx },
                { "kv_cache_type", KvCacheType },
                { "flash_attention", FlashAttention },
                { "num_parallel", NumParallel },
                { "vram_est_mb", VramEstMb },
                { "ram_est_mb", RamEstMb },
                { "priority", Priority },
                { "exclusive", Exclusive },
                { "protected_p0", ProtectedP0 },
                { "created_utc", CreatedUtc.ToString("o") },
                { "last_heartbeat_utc", LastHeartbeatUtc.ToString("o") },
                { "ttl_sec", TtlSec },
                { "status", Status }
            };
        }
    }

    internal sealed class CoreDaemon
    {
        private readonly string _jarvisRoot;
        private readonly string _coreRoot;
        private readonly string _modelsRoot;
        private readonly string _workspacesRoot;
        private readonly int _port;
        private readonly string _stateDir;
        private readonly string _logsDir;
        private readonly string _logPath;
        private readonly object _lock = new object();
        private readonly object _logLock = new object();
        private readonly List<LeaseRecord> _leases = new List<LeaseRecord>();
        private readonly DateTime _startedUtc = DateTime.UtcNow;
        private Dictionary<string, object> _lastHardware;
        private Dictionary<string, object> _lastModelsIndex;
        private int _leaseSeq = 0;

        public CoreDaemon(string jarvisRoot, string coreRoot, int port)
        {
            _jarvisRoot = jarvisRoot;
            _coreRoot = coreRoot;
            bool isMultiModule = Directory.Exists(Path.Combine(_jarvisRoot, "modules")) ||
                                 Directory.Exists(Path.Combine(_jarvisRoot, "Portable_Agentic-dev-kit"));
            string kitDefaultWs = Path.Combine(_jarvisRoot, "workspace");
            _modelsRoot = Path.Combine(_jarvisRoot, "models");
            _workspacesRoot = isMultiModule ? Path.Combine(_jarvisRoot, "workspaces") : kitDefaultWs;
            _port = port;
            _stateDir = Path.Combine(_coreRoot, "state");
            _logsDir = Path.Combine(_coreRoot, "logs");
            _logPath = Path.Combine(_logsDir, "core.log");
            Directory.CreateDirectory(_stateDir);
            Directory.CreateDirectory(_logsDir);
            Directory.CreateDirectory(_workspacesRoot);
        }

        private void Log(string msg)
        {
            string line = DateTime.Now.ToString("yyyy-MM-dd HH:mm:ss.fff") + " " + msg;
            lock (_logLock)
            {
                try { File.AppendAllText(_logPath, line + Environment.NewLine, new UTF8Encoding(false)); } catch { }
            }
        }

        private void WriteStateJson(string fileName, object obj)
        {
            try
            {
                var path = Path.Combine(_stateDir, fileName);
                File.WriteAllText(path, JsonUtil.Serialize(obj), new UTF8Encoding(false));
            }
            catch { }
        }

        private void PersistLeasesLocked()
        {
            var list = new List<Dictionary<string, object>>();
            foreach (var l in _leases) list.Add(l.ToDict());
            WriteStateJson("leases.json", new Dictionary<string, object>
            {
                { "updated_utc", DateTime.UtcNow.ToString("o") },
                { "count", list.Count },
                { "leases", list }
            });
        }

        public Dictionary<string, object> RefreshHardware()
        {
            var hw = HardwareProbe.Probe(_coreRoot);
            lock (_lock) { _lastHardware = hw; }
            WriteStateJson("hardware.json", hw);
            return hw;
        }

        public Dictionary<string, object> RescanModels()
        {
            var idx = ModelScanner.ScanWorkspace(_jarvisRoot, _coreRoot);
            lock (_lock) { _lastModelsIndex = idx; }
            WriteStateJson("models_index.json", idx);
            return idx;
        }

        private static bool IsProcessAlive(int pid)
        {
            if (pid <= 0) return false;
            try
            {
                using (var p = Process.GetProcessById(pid))
                {
                    return !p.HasExited;
                }
            }
            catch { return false; }
        }

        private static bool IsTcpListening(int port)
        {
            if (port <= 0) return false;
            try
            {
                using (var client = new TcpClient())
                {
                    var res = client.BeginConnect("127.0.0.1", port, null, null);
                    bool ok = res.AsyncWaitHandle.WaitOne(TimeSpan.FromMilliseconds(250));
                    if (!ok) return false;
                    client.EndConnect(res);
                    return true;
                }
            }
            catch { return false; }
        }

        private int AllocateFreePort(HashSet<int> reserved)
        {
            for (int p = 11451; p <= 11489; p++)
            {
                if (reserved.Contains(p)) continue;
                if (!IsTcpListening(p)) return p;
            }
            throw new InvalidOperationException("No free worker ports available in range 11451-11489.");
        }

        private void StopWorkerPid(int pid, string reason)
        {
            if (pid <= 0) return;
            try
            {
                using (var p = Process.GetProcessById(pid))
                {
                    if (p.HasExited) return;
                    Log("Stopping worker PID=" + pid + " (" + reason + ")");
                }
                var psi = new ProcessStartInfo
                {
                    FileName = "taskkill.exe",
                    Arguments = "/F /T /PID " + pid,
                    UseShellExecute = false,
                    CreateNoWindow = true,
                    RedirectStandardOutput = true,
                    RedirectStandardError = true
                };
                using (var tk = Process.Start(psi)) { tk.WaitForExit(4000); }
            }
            catch { }
        }

        private void PruneDeadOrExpiredLocked()
        {
            var now = DateTime.UtcNow;
            var toRemove = new List<LeaseRecord>();
            foreach (var l in _leases)
            {
                if (l.WorkerPid > 0 && !IsProcessAlive(l.WorkerPid))
                {
                    toRemove.Add(l);
                    continue;
                }
                if (l.TtlSec > 0 && (now - l.LastHeartbeatUtc).TotalSeconds > l.TtlSec)
                {
                    toRemove.Add(l);
                }
            }
            foreach (var l in toRemove)
            {
                _leases.Remove(l);
                if (l.WorkerPid > 0 && !AnyOtherLeaseUsesPidLocked(l.WorkerPid, l.LeaseId))
                {
                    StopWorkerPid(l.WorkerPid, "expired_or_dead");
                }
            }
            if (toRemove.Count > 0) PersistLeasesLocked();
        }

        private bool AnyOtherLeaseUsesPidLocked(int pid, string excludeLeaseId)
        {
            foreach (var l in _leases)
            {
                if (l.LeaseId != excludeLeaseId && l.WorkerPid == pid) return true;
            }
            return false;
        }

        private Dictionary<string, object> ResolveModelEntry(string requestedModel, string domainHint, string explicitModelsDir)
        {
            Dictionary<string, object> idx;
            lock (_lock) { idx = _lastModelsIndex; }
            if (idx == null) idx = RescanModels();

            var models = idx["models"] as List<Dictionary<string, object>>;
            if (models == null) models = new List<Dictionary<string, object>>();

            string req = (requestedModel ?? "").Trim();
            string baseReq = Regex.Replace(req, @"-think$", "", RegexOptions.IgnoreCase);

            // Exact id match (e.g. "agentic-coding/qwen3.5:9b")
            foreach (var m in models)
            {
                if (string.Equals(JsonUtil.GetStr(m, "id"), baseReq, StringComparison.OrdinalIgnoreCase))
                    return m;
            }
            // Domain + tag match (with audio <-> audio-engine alias)
            if (!string.IsNullOrWhiteSpace(domainHint))
            {
                string altDomain = string.Equals(domainHint, "audio", StringComparison.OrdinalIgnoreCase)
                    ? "audio-engine"
                    : domainHint;
                foreach (var m in models)
                {
                    string mDom = JsonUtil.GetStr(m, "domain");
                    if ((string.Equals(mDom, domainHint, StringComparison.OrdinalIgnoreCase) ||
                         string.Equals(mDom, altDomain, StringComparison.OrdinalIgnoreCase)) &&
                        string.Equals(JsonUtil.GetStr(m, "tag"), baseReq, StringComparison.OrdinalIgnoreCase))
                        return m;
                }
            }
            // Any domain tag match
            foreach (var m in models)
            {
                if (string.Equals(JsonUtil.GetStr(m, "tag"), baseReq, StringComparison.OrdinalIgnoreCase))
                    return m;
            }
            // Explicit models_dir fallback
            if (!string.IsNullOrWhiteSpace(explicitModelsDir) && Directory.Exists(explicitModelsDir))
            {
                return new Dictionary<string, object>
                {
                    { "id", (domainHint ?? "custom") + "/" + baseReq },
                    { "tag", baseReq },
                    { "domain", domainHint ?? "custom" },
                    { "format", "ollama" },
                    { "engine_hint", "ollama" },
                    { "ollama_models_dir", Path.GetFullPath(explicitModelsDir) },
                    { "path", "" },
                    { "size_bytes", 0L },
                    { "size_gb", 6.0 },
                    { "vram_est_mb", 5500 }
                };
            }
            return null;
        }

        private static string TryHttpGet(string url, int timeoutMs)
        {
            try
            {
                var req = (HttpWebRequest)WebRequest.Create(url);
                req.Method = "GET";
                req.Timeout = timeoutMs;
                req.Proxy = null;
                using (var resp = (HttpWebResponse)req.GetResponse())
                using (var sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
                {
                    return sr.ReadToEnd();
                }
            }
            catch { return null; }
        }

        private Process StartLoggedProcess(string exe, string args, string workDir, Dictionary<string, string> envVars, string logFilePath)
        {
            var psi = new ProcessStartInfo
            {
                FileName = exe,
                Arguments = args,
                WorkingDirectory = workDir,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            if (envVars != null)
            {
                foreach (var kv in envVars) psi.EnvironmentVariables[kv.Key] = kv.Value;
            }

            var proc = new Process { StartInfo = psi };
            object fileLock = new object();
            proc.OutputDataReceived += (s, e) =>
            {
                if (e.Data == null) return;
                lock (fileLock)
                {
                    try { File.AppendAllText(logFilePath, "[OUT] " + e.Data + Environment.NewLine, new UTF8Encoding(false)); } catch { }
                }
            };
            proc.ErrorDataReceived += (s, e) =>
            {
                if (e.Data == null) return;
                lock (fileLock)
                {
                    try { File.AppendAllText(logFilePath, "[ERR] " + e.Data + Environment.NewLine, new UTF8Encoding(false)); } catch { }
                }
            };
            proc.Start();
            proc.BeginOutputReadLine();
            proc.BeginErrorReadLine();
            return proc;
        }

        public Dictionary<string, object> AcquireRuntime(Dictionary<string, object> body)
        {
            string module = JsonUtil.GetStr(body, "module", "unknown");
            string engine = JsonUtil.GetStr(body, "engine", "ollama").ToLowerInvariant();
            string requestedModel = JsonUtil.GetStr(body, "model", "");
            string domain = JsonUtil.GetStr(body, "domain", "");
            string explicitModelsDir = JsonUtil.GetStr(body, "models_dir", "");
            int reqCtx = JsonUtil.GetInt(body, "num_ctx", 0);
            string kvType = JsonUtil.GetStr(body, "kv_cache_type", "q8_0");
            bool flashAttn = !body.ContainsKey("flash_attention") || JsonUtil.GetBool(body, "flash_attention", true);
            int reqParallel = JsonUtil.GetInt(body, "num_parallel", 0);
            bool exclusive = JsonUtil.GetBool(body, "exclusive", false);
            int priority = JsonUtil.GetInt(body, "priority", 50);
            bool protectedP0 = JsonUtil.GetBool(body, "protected_p0", priority >= 90);
            int reqVramEstMb = JsonUtil.GetInt(body, "vram_est_mb", 0);
            int reqRamEstMb = JsonUtil.GetInt(body, "ram_est_mb", 0);
            int minRamMb = JsonUtil.GetInt(body, "min_ram_mb", reqRamEstMb);
            int ttlSec = Math.Max(30, JsonUtil.GetInt(body, "ttl_sec", 600));

            var hw = RefreshHardware();
            double totalRamGb = JsonUtil.GetDouble(hw, "total_ram_gb", 16.0);
            double freeRamGb = JsonUtil.GetDouble(hw, "free_ram_gb", 8.0);
            int freeRamMb = JsonUtil.GetInt(hw, "free_ram_mb", 8192);
            double totalVramGb = JsonUtil.GetDouble(hw, "total_vram_gb", 0.0);
            int freeVramMb = JsonUtil.GetInt(hw, "free_vram_mb", 0);
            bool gpuFound = JsonUtil.GetBool(hw, "nvidia_gpu_found", false);

            var resolved = ResolveModelEntry(requestedModel, domain, explicitModelsDir);
            if (engine != "gpu-slot" && resolved == null)
            {
                // Rescan once in case new models were dropped into models/
                RescanModels();
                resolved = ResolveModelEntry(requestedModel, domain, explicitModelsDir);
                if (resolved == null)
                {
                    throw new InvalidOperationException("Model not found in core models/ index: " + requestedModel +
                        (string.IsNullOrEmpty(domain) ? "" : " (domain=" + domain + ")"));
                }
            }

            string baseModel = resolved != null ? JsonUtil.GetStr(resolved, "tag", requestedModel) : requestedModel;
            string modelsDir = resolved != null ? JsonUtil.GetStr(resolved, "ollama_models_dir", explicitModelsDir) : explicitModelsDir;
            string modelPath = resolved != null ? JsonUtil.GetStr(resolved, "path", "") : "";
            string resolvedDomain = resolved != null ? JsonUtil.GetStr(resolved, "domain", domain) : domain;
            double modelSizeGb = resolved != null ? JsonUtil.GetDouble(resolved, "size_gb", 6.0) : 6.0;
            int vramEstMb = reqVramEstMb > 0 ? reqVramEstMb : (resolved != null ? JsonUtil.GetInt(resolved, "vram_est_mb", 5000) : 5000);

            int numCtx = reqCtx > 0 ? reqCtx : HardwareProbe.ComputeAdaptiveContext(totalRamGb, freeRamGb, totalVramGb, modelSizeGb, requestedModel);
            int numParallel = reqParallel > 0 ? reqParallel : (totalVramGb >= 16.0 ? 2 : 1);

            var evictedIds = new List<string>();

            lock (_lock)
            {
                PruneDeadOrExpiredLocked();

                // 1. Reuse existing warm worker if exact same engine + models_dir + context + kv
                if (engine == "ollama" && !exclusive)
                {
                    foreach (var existing in _leases)
                    {
                        if (existing.Engine == "ollama" &&
                            string.Equals(existing.ModelsDir, modelsDir, StringComparison.OrdinalIgnoreCase) &&
                            existing.NumCtx == numCtx &&
                            string.Equals(existing.KvCacheType, kvType, StringComparison.OrdinalIgnoreCase) &&
                            existing.WorkerPid > 0 && IsProcessAlive(existing.WorkerPid) && IsTcpListening(existing.Port))
                        {
                            string reuseId = "lease-" + (++_leaseSeq).ToString("D4");
                            var reuseRec = new LeaseRecord
                            {
                                LeaseId = reuseId,
                                Module = module,
                                Engine = engine,
                                Model = string.IsNullOrWhiteSpace(requestedModel) ? baseModel : requestedModel,
                                BaseModel = baseModel,
                                Domain = resolvedDomain,
                                ModelsDir = modelsDir,
                                ModelPath = modelPath,
                                Port = existing.Port,
                                EndpointUrl = existing.EndpointUrl,
                                WorkerPid = existing.WorkerPid,
                                NumCtx = numCtx,
                                KvCacheType = kvType,
                                FlashAttention = flashAttn,
                                NumParallel = existing.NumParallel,
                                VramEstMb = vramEstMb,
                                RamEstMb = reqRamEstMb,
                                Priority = priority,
                                Exclusive = exclusive,
                                ProtectedP0 = protectedP0,
                                CreatedUtc = DateTime.UtcNow,
                                LastHeartbeatUtc = DateTime.UtcNow,
                                TtlSec = ttlSec,
                                Status = "active_reused"
                            };
                            _leases.Add(reuseRec);
                            PersistLeasesLocked();
                            Log("Reused warm Ollama worker on port " + existing.Port + " for module=" + module + " model=" + reuseRec.Model);
                            return new Dictionary<string, object>
                            {
                                { "ok", true },
                                { "reused", true },
                                { "lease_id", reuseId },
                                { "module", module },
                                { "engine", engine },
                                { "endpoint_url", reuseRec.EndpointUrl },
                                { "port", reuseRec.Port },
                                { "model", reuseRec.Model },
                                { "base_model", baseModel },
                                { "domain", resolvedDomain },
                                { "models_dir", modelsDir },
                                { "num_ctx", numCtx },
                                { "kv_cache_type", kvType },
                                { "flash_attention", flashAttn },
                                { "num_parallel", reuseRec.NumParallel },
                                { "evicted_leases", evictedIds },
                                { "hardware", hw }
                            };
                        }
                    }
                }

                // 2. Check P0 protection & evict conflicting or lower-priority leases when exclusive or VRAM/RAM is tight
                bool needVramEvict = gpuFound && freeVramMb > 0 && vramEstMb > Math.Max(512, freeVramMb - 512);
                bool needRamEvict = minRamMb > 0 && freeRamMb > 0 && minRamMb > Math.Max(512, freeRamMb - 512);
                bool needEvict = exclusive || needVramEvict || needRamEvict;

                if (needEvict && _leases.Count > 0)
                {
                    foreach (var l in _leases)
                    {
                        if (l.ProtectedP0 && priority < l.Priority)
                        {
                            throw new LeaseConflictException(
                                409,
                                "busy_with_p0",
                                string.Format("Active P0 session '{0}' (lease={1}, priority={2}) cannot be preempted by '{3}' (priority={4}).", l.Module, l.LeaseId, l.Priority, module, priority)
                            );
                        }
                    }

                    var victims = new List<LeaseRecord>();
                    foreach (var l in _leases)
                    {
                        if (!l.ProtectedP0 && (exclusive || l.Priority <= priority))
                        {
                            victims.Add(l);
                        }
                    }
                    foreach (var v in victims)
                    {
                        _leases.Remove(v);
                        evictedIds.Add(v.LeaseId);
                        if (v.WorkerPid > 0 && !AnyOtherLeaseUsesPidLocked(v.WorkerPid, v.LeaseId))
                        {
                            StopWorkerPid(v.WorkerPid, "evicted_for_" + module);
                        }
                    }
                    if (victims.Count > 0)
                    {
                        PersistLeasesLocked();
                        Thread.Sleep(700);
                        hw = RefreshHardware();
                        freeRamMb = JsonUtil.GetInt(hw, "free_ram_mb", freeRamMb);
                        freeVramMb = JsonUtil.GetInt(hw, "free_vram_mb", freeVramMb);
                    }
                }

                // 3. Enforce minimum RAM gate for RAM-heavy / CPU-offloaded workloads
                if (minRamMb > 0 && freeRamMb > 0 && minRamMb > freeRamMb)
                {
                    throw new LeaseConflictException(
                        409,
                        "insufficient_ram",
                        string.Format("Insufficient free system RAM for '{0}': requires {1} MB, available {2} MB.", module, minRamMb, freeRamMb)
                    );
                }

                string leaseId = "lease-" + (++_leaseSeq).ToString("D4");
                var reservedPorts = new HashSet<int>();
                foreach (var l in _leases) if (l.Port > 0) reservedPorts.Add(l.Port);

                if (engine == "gpu-slot")
                {
                    var slotRec = new LeaseRecord
                    {
                        LeaseId = leaseId,
                        Module = module,
                        Engine = "gpu-slot",
                        Model = requestedModel,
                        BaseModel = baseModel,
                        Domain = resolvedDomain,
                        ModelsDir = modelsDir,
                        ModelPath = modelPath,
                        Port = 0,
                        EndpointUrl = "",
                        WorkerPid = 0,
                        NumCtx = 0,
                        KvCacheType = "",
                        FlashAttention = false,
                        NumParallel = 1,
                        VramEstMb = vramEstMb,
                        RamEstMb = reqRamEstMb,
                        Priority = priority,
                        Exclusive = exclusive,
                        ProtectedP0 = protectedP0,
                        CreatedUtc = DateTime.UtcNow,
                        LastHeartbeatUtc = DateTime.UtcNow,
                        TtlSec = ttlSec,
                        Status = "active"
                    };
                    _leases.Add(slotRec);
                    PersistLeasesLocked();
                    return new Dictionary<string, object>
                    {
                        { "ok", true },
                        { "reused", false },
                        { "lease_id", leaseId },
                        { "module", module },
                        { "engine", "gpu-slot" },
                        { "models_dir", modelsDir },
                        { "evicted_leases", evictedIds },
                        {
                            "env",
                            new Dictionary<string, object>
                            {
                                { "CUDA_VISIBLE_DEVICES", "0" },
                                { "JARVIS_MODELS_ROOT", _modelsRoot },
                                { "JARVIS_WORKSPACES_ROOT", _workspacesRoot },
                                { "UV_CACHE_DIR", Path.Combine(_coreRoot, "cache", "uv") },
                                { "UV_PYTHON_INSTALL_DIR", Path.Combine(_coreRoot, "toolchain", "python") },
                                { "HF_HOME", Path.Combine(_coreRoot, "cache", "hf") },
                                { "TORCH_HOME", Path.Combine(_coreRoot, "cache", "torch") }
                            }
                        },
                        { "hardware", RefreshHardware() }
                    };
                }

                int port = AllocateFreePort(reservedPorts);
                string endpointUrl = "http://127.0.0.1:" + port;
                string workerLog = Path.Combine(_logsDir, "worker_" + leaseId + ".log");
                int workerPid = 0;

                if (engine == "ollama")
                {
                    string ollamaExe = Path.Combine(_coreRoot, "runtime", "ollama", "ollama.exe");
                    if (!File.Exists(ollamaExe))
                        throw new FileNotFoundException("Core Ollama runtime not found at: " + ollamaExe);

                    var env = new Dictionary<string, string>
                    {
                        { "OLLAMA_MODELS", modelsDir },
                        { "OLLAMA_HOST", "127.0.0.1:" + port },
                        { "OLLAMA_NO_CLOUD", "1" },
                        { "OLLAMA_CONTEXT_LENGTH", numCtx.ToString() },
                        { "OLLAMA_FLASH_ATTENTION", flashAttn ? "1" : "0" },
                        { "OLLAMA_KV_CACHE_TYPE", kvType },
                        { "OLLAMA_KEEP_ALIVE", "10m" },
                        { "OLLAMA_NUM_PARALLEL", numParallel.ToString() },
                        { "OLLAMA_MAX_LOADED_MODELS", "1" },
                        { "NO_PROXY", "127.0.0.1,localhost" }
                    };

                    var proc = StartLoggedProcess(ollamaExe, "serve", Path.GetDirectoryName(ollamaExe), env, workerLog);
                    workerPid = proc.Id;

                    bool ready = false;
                    for (int i = 0; i < 60; i++)
                    {
                        if (proc.HasExited)
                            throw new InvalidOperationException("Ollama exited early (code " + proc.ExitCode + "). See " + workerLog);
                        string health = TryHttpGet(endpointUrl + "/", 1000);
                        if (!string.IsNullOrEmpty(health) && health.IndexOf("Ollama is running", StringComparison.OrdinalIgnoreCase) >= 0)
                        {
                            ready = true;
                            break;
                        }
                        Thread.Sleep(1000);
                    }
                    if (!ready)
                    {
                        StopWorkerPid(workerPid, "startup_timeout");
                        throw new TimeoutException("Timed out waiting for core Ollama worker on " + endpointUrl);
                    }

                    // If resolved model is a standalone .gguf file, register it into this Ollama store on demand
                    if (resolved != null && string.Equals(JsonUtil.GetStr(resolved, "format"), "gguf", StringComparison.OrdinalIgnoreCase) && !string.IsNullOrEmpty(modelPath))
                    {
                        string modelfilePath = Path.Combine(_logsDir, "Modelfile." + leaseId + ".tmp");
                        File.WriteAllText(modelfilePath, "FROM \"" + modelPath.Replace('\\', '/') + "\"\n", new UTF8Encoding(false));
                        var cpsi = new ProcessStartInfo
                        {
                            FileName = ollamaExe,
                            Arguments = "create \"" + baseModel + "\" -f \"" + modelfilePath + "\"",
                            UseShellExecute = false,
                            CreateNoWindow = true,
                            RedirectStandardOutput = true,
                            RedirectStandardError = true
                        };
                        cpsi.EnvironmentVariables["OLLAMA_HOST"] = "127.0.0.1:" + port;
                        cpsi.EnvironmentVariables["OLLAMA_MODELS"] = modelsDir;
                        using (var cp = Process.Start(cpsi)) { cp.WaitForExit(120000); }
                        try { File.Delete(modelfilePath); } catch { }
                    }
                }
                else if (engine == "llama-server")
                {
                    string llamaExe = Path.Combine(_coreRoot, "runtime", "ollama", "lib", "ollama", "llama-server.exe");
                    if (!File.Exists(llamaExe))
                        throw new FileNotFoundException("Core llama-server.exe not found at: " + llamaExe);
                    if (string.IsNullOrEmpty(modelPath) || !File.Exists(modelPath))
                        throw new InvalidOperationException("llama-server requires a .gguf file path; got: " + modelPath);

                    string args = string.Format("-m \"{0}\" --host 127.0.0.1 --port {1} -c {2} -ngl 99", modelPath, port, numCtx);
                    var proc = StartLoggedProcess(llamaExe, args, Path.GetDirectoryName(llamaExe), null, workerLog);
                    workerPid = proc.Id;

                    bool ready = false;
                    for (int i = 0; i < 60; i++)
                    {
                        if (proc.HasExited)
                            throw new InvalidOperationException("llama-server exited early (code " + proc.ExitCode + "). See " + workerLog);
                        string health = TryHttpGet(endpointUrl + "/health", 1000);
                        if (!string.IsNullOrEmpty(health))
                        {
                            ready = true;
                            break;
                        }
                        Thread.Sleep(1000);
                    }
                    if (!ready)
                    {
                        StopWorkerPid(workerPid, "startup_timeout");
                        throw new TimeoutException("Timed out waiting for llama-server on " + endpointUrl);
                    }
                }
                else
                {
                    throw new ArgumentException("Unsupported engine: " + engine + " (expected ollama, llama-server, or gpu-slot)");
                }

                var rec = new LeaseRecord
                {
                    LeaseId = leaseId,
                    Module = module,
                    Engine = engine,
                    Model = string.IsNullOrWhiteSpace(requestedModel) ? baseModel : requestedModel,
                    BaseModel = baseModel,
                    Domain = resolvedDomain,
                    ModelsDir = modelsDir,
                    ModelPath = modelPath,
                    Port = port,
                    EndpointUrl = endpointUrl,
                    WorkerPid = workerPid,
                    NumCtx = numCtx,
                    KvCacheType = kvType,
                    FlashAttention = flashAttn,
                    NumParallel = numParallel,
                    VramEstMb = vramEstMb,
                    RamEstMb = reqRamEstMb,
                    Priority = priority,
                    Exclusive = exclusive,
                    ProtectedP0 = protectedP0,
                    CreatedUtc = DateTime.UtcNow,
                    LastHeartbeatUtc = DateTime.UtcNow,
                    TtlSec = ttlSec,
                    Status = "active"
                };
                _leases.Add(rec);
                PersistLeasesLocked();
                Log("Provisioned " + engine + " lease=" + leaseId + " module=" + module + " model=" + rec.Model + " port=" + port + " ctx=" + numCtx);

                return new Dictionary<string, object>
                {
                    { "ok", true },
                    { "reused", false },
                    { "lease_id", leaseId },
                    { "module", module },
                    { "engine", engine },
                    { "endpoint_url", endpointUrl },
                    { "port", port },
                    { "worker_pid", workerPid },
                    { "model", rec.Model },
                    { "base_model", baseModel },
                    { "domain", resolvedDomain },
                    { "models_dir", modelsDir },
                    { "num_ctx", numCtx },
                    { "kv_cache_type", kvType },
                    { "flash_attention", flashAttn },
                    { "num_parallel", numParallel },
                    { "evicted_leases", evictedIds },
                    { "hardware", hw }
                };
            }
        }

        public Dictionary<string, object> Heartbeat(Dictionary<string, object> body)
        {
            string leaseId = JsonUtil.GetStr(body, "lease_id");
            lock (_lock)
            {
                foreach (var l in _leases)
                {
                    if (l.LeaseId == leaseId)
                    {
                        l.LastHeartbeatUtc = DateTime.UtcNow;
                        PersistLeasesLocked();
                        return new Dictionary<string, object> { { "ok", true }, { "lease_id", leaseId } };
                    }
                }
            }
            return new Dictionary<string, object> { { "ok", false }, { "error", "Lease not found: " + leaseId } };
        }

        public Dictionary<string, object> ReleaseLease(Dictionary<string, object> body)
        {
            string leaseId = JsonUtil.GetStr(body, "lease_id");
            string module = JsonUtil.GetStr(body, "module");
            bool unload = !body.ContainsKey("unload") || JsonUtil.GetBool(body, "unload", true);
            var released = new List<string>();
            var stoppedPids = new List<int>();

            lock (_lock)
            {
                var matches = new List<LeaseRecord>();
                foreach (var l in _leases)
                {
                    if ((!string.IsNullOrWhiteSpace(leaseId) && l.LeaseId == leaseId) ||
                        (string.IsNullOrWhiteSpace(leaseId) && !string.IsNullOrWhiteSpace(module) && string.Equals(l.Module, module, StringComparison.OrdinalIgnoreCase)))
                    {
                        matches.Add(l);
                    }
                }

                foreach (var m in matches)
                {
                    _leases.Remove(m);
                    released.Add(m.LeaseId);
                    if (unload && m.WorkerPid > 0 && !AnyOtherLeaseUsesPidLocked(m.WorkerPid, m.LeaseId))
                    {
                        StopWorkerPid(m.WorkerPid, "released_by_" + m.Module);
                        stoppedPids.Add(m.WorkerPid);
                    }
                }
                if (matches.Count > 0) PersistLeasesLocked();
            }

            Log("Released leases=[" + string.Join(",", released.ToArray()) + "] unload=" + unload);
            return new Dictionary<string, object>
            {
                { "ok", true },
                { "released_leases", released },
                { "stopped_pids", stoppedPids }
            };
        }

        public Dictionary<string, object> StopAllWorkers()
        {
            var stopped = new List<string>();
            lock (_lock)
            {
                foreach (var l in _leases)
                {
                    stopped.Add(l.LeaseId);
                    if (l.WorkerPid > 0) StopWorkerPid(l.WorkerPid, "stop_all");
                }
                _leases.Clear();
                PersistLeasesLocked();
            }
            return new Dictionary<string, object>
            {
                { "ok", true },
                { "stopped_leases", stopped }
            };
        }

        public Dictionary<string, object> GetStatus()
        {
            var hw = RefreshHardware();
            var idx = RescanModels();
            List<Dictionary<string, object>> leasesOut = new List<Dictionary<string, object>>();
            lock (_lock)
            {
                PruneDeadOrExpiredLocked();
                foreach (var l in _leases) leasesOut.Add(l.ToDict());
            }
            return new Dictionary<string, object>
            {
                { "ok", true },
                { "pid", Process.GetCurrentProcess().Id },
                { "port", _port },
                { "uptime_sec", Math.Round((DateTime.UtcNow - _startedUtc).TotalSeconds, 1) },
                { "jarvis_root", _jarvisRoot },
                { "core_root", _coreRoot },
                { "models_root", _modelsRoot },
                { "workspaces_root", _workspacesRoot },
                { "hardware", hw },
                { "models_count", idx["count"] },
                { "models_domains", idx["domains"] },
                { "active_leases", leasesOut }
            };
        }

        public int Serve()
        {
            ServicePointManager.DefaultConnectionLimit = 64;
            ServicePointManager.Expect100Continue = false;

            RefreshHardware();
            RescanModels();
            PersistLeasesLocked();

            string pidPath = Path.Combine(_stateDir, "core.pid");
            File.WriteAllText(pidPath, Process.GetCurrentProcess().Id.ToString(), new UTF8Encoding(false));

            var listener = new HttpListener();
            listener.Prefixes.Add(string.Format("http://127.0.0.1:{0}/", _port));
            listener.Start();
            Log("Jarvis Core listening on http://127.0.0.1:" + _port + " (jarvis_root=" + _jarvisRoot + ")");
            Console.WriteLine("Jarvis Core ready on http://127.0.0.1:" + _port);

            bool stopping = false;
            Console.CancelKeyPress += (s, e) => { e.Cancel = true; stopping = true; listener.Stop(); };

            while (!stopping)
            {
                try
                {
                    var ctx = listener.GetContext();
                    ThreadPool.QueueUserWorkItem(delegate { HandleHttp(ctx); });
                }
                catch (HttpListenerException) { break; }
                catch (Exception ex) { Log("Accept error: " + ex.Message); }
            }

            StopAllWorkers();
            try { if (File.Exists(pidPath)) File.Delete(pidPath); } catch { }
            return 0;
        }

        private void HandleHttp(HttpListenerContext ctx)
        {
            var req = ctx.Request;
            var resp = ctx.Response;
            int status = 200;
            object resultObj = null;
            try
            {
                string path = (req.Url != null ? req.Url.AbsolutePath : "/").TrimEnd('/').ToLowerInvariant();
                if (string.IsNullOrEmpty(path)) path = "/";
                string method = req.HttpMethod.ToUpperInvariant();
                string bodyText = "";
                if (req.HasEntityBody)
                {
                    using (var sr = new StreamReader(req.InputStream, Encoding.UTF8)) bodyText = sr.ReadToEnd();
                }
                var body = JsonUtil.ParseObject(bodyText);

                if (method == "GET" && path == "/health")
                {
                    resultObj = new Dictionary<string, object>
                    {
                        { "ok", true },
                        { "pid", Process.GetCurrentProcess().Id },
                        { "port", _port },
                        { "uptime_sec", Math.Round((DateTime.UtcNow - _startedUtc).TotalSeconds, 1) },
                        { "jarvis_root", _jarvisRoot },
                        { "core_root", _coreRoot },
                        { "models_root", _modelsRoot },
                        { "workspaces_root", _workspacesRoot }
                    };
                }
                else if (method == "GET" && path == "/v1/status")
                {
                    resultObj = GetStatus();
                }
                else if (method == "GET" && path == "/v1/system/hardware")
                {
                    resultObj = RefreshHardware();
                }
                else if (method == "GET" && path == "/v1/models")
                {
                    lock (_lock) { resultObj = _lastModelsIndex; }
                    if (resultObj == null) resultObj = RescanModels();
                }
                else if (method == "POST" && path == "/v1/models/scan")
                {
                    resultObj = RescanModels();
                }
                else if (method == "GET" && path == "/v1/leases")
                {
                    lock (_lock)
                    {
                        PruneDeadOrExpiredLocked();
                        var list = new List<Dictionary<string, object>>();
                        foreach (var l in _leases) list.Add(l.ToDict());
                        resultObj = new Dictionary<string, object> { { "ok", true }, { "leases", list } };
                    }
                }
                else if (method == "POST" && path == "/v1/runtime/acquire")
                {
                    resultObj = AcquireRuntime(body);
                }
                else if (method == "POST" && path == "/v1/runtime/heartbeat")
                {
                    resultObj = Heartbeat(body);
                }
                else if (method == "POST" && path == "/v1/runtime/release")
                {
                    resultObj = ReleaseLease(body);
                }
                else if (method == "POST" && path == "/v1/runtime/stop-all")
                {
                    resultObj = StopAllWorkers();
                }
                else
                {
                    status = 404;
                    resultObj = new Dictionary<string, object> { { "ok", false }, { "error", "Not found: " + method + " " + path } };
                }
            }
            catch (LeaseConflictException lex)
            {
                status = lex.StatusCode;
                Log("HTTP conflict (" + lex.Code + "): " + lex.Message);
                resultObj = new Dictionary<string, object>
                {
                    { "ok", false },
                    { "code", lex.Code },
                    { "error", lex.Message }
                };
            }
            catch (Exception ex)
            {
                status = 500;
                Log("HTTP error: " + ex);
                resultObj = new Dictionary<string, object> { { "ok", false }, { "error", ex.Message } };
            }

            try
            {
                byte[] bytes = Encoding.UTF8.GetBytes(JsonUtil.Serialize(resultObj));
                resp.StatusCode = status;
                resp.ContentType = "application/json; charset=utf-8";
                resp.ContentLength64 = bytes.Length;
                resp.OutputStream.Write(bytes, 0, bytes.Length);
                resp.Close();
            }
            catch { }
        }
    }

    internal static class Program
    {
        [return: MarshalAs(UnmanagedType.Bool)]
        [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
        private static extern bool CreateProcessW(
            string lpApplicationName,
            string lpCommandLine,
            IntPtr lpProcessAttributes,
            IntPtr lpThreadAttributes,
            bool bInheritHandles,
            uint dwCreationFlags,
            IntPtr lpEnvironment,
            string lpCurrentDirectory,
            ref STARTUPINFO lpStartupInfo,
            out PROCESS_INFORMATION lpProcessInformation);

        [DllImport("kernel32.dll", SetLastError = true)]
        private static extern bool CloseHandle(IntPtr hObject);

        [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
        private struct STARTUPINFO
        {
            public int cb;
            public string lpReserved;
            public string lpDesktop;
            public string lpTitle;
            public int dwX, dwY, dwXSize, dwYSize;
            public int dwXCountChars, dwYCountChars, dwFillAttribute, dwFlags;
            public short wShowWindow, cbReserved2;
            public IntPtr lpReserved2, hStdInput, hStdOutput, hStdError;
        }

        [StructLayout(LayoutKind.Sequential)]
        private struct PROCESS_INFORMATION
        {
            public IntPtr hProcess;
            public IntPtr hThread;
            public int dwProcessId;
            public int dwThreadId;
        }

        private static bool StartDetachedProcess(string exePath, string args, string workDir)
        {
            var si = new STARTUPINFO();
            si.cb = Marshal.SizeOf(typeof(STARTUPINFO));
            PROCESS_INFORMATION pi;
            const uint DETACHED_PROCESS = 0x00000008;
            const uint CREATE_NO_WINDOW = 0x08000000;
            const uint CREATE_NEW_PROCESS_GROUP = 0x00000200;
            string cmdLine = "\"" + exePath + "\" " + args;
            bool ok = CreateProcessW(
                null,
                cmdLine,
                IntPtr.Zero,
                IntPtr.Zero,
                false,
                DETACHED_PROCESS | CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP,
                IntPtr.Zero,
                workDir,
                ref si,
                out pi);
            if (ok)
            {
                if (pi.hThread != IntPtr.Zero) CloseHandle(pi.hThread);
                if (pi.hProcess != IntPtr.Zero) CloseHandle(pi.hProcess);
            }
            return ok;
        }

        private static string DetectCoreRoot()
        {
            string exeDir = AppDomain.CurrentDomain.BaseDirectory;
            var cur = new DirectoryInfo(exeDir);
            for (int i = 0; i < 4 && cur != null; i++)
            {
                if (File.Exists(Path.Combine(cur.FullName, "START_CORE.bat")) ||
                    Directory.Exists(Path.Combine(cur.FullName, "runtime")))
                {
                    return cur.FullName;
                }
                cur = cur.Parent;
            }
            return Path.GetFullPath(Path.Combine(exeDir, ".."));
        }

        private static string HttpCall(string url, string method, string jsonBody, int timeoutMs)
        {
            var req = (HttpWebRequest)WebRequest.Create(url);
            req.Method = method;
            req.Timeout = timeoutMs;
            req.Proxy = null;
            if (!string.IsNullOrEmpty(jsonBody))
            {
                byte[] b = Encoding.UTF8.GetBytes(jsonBody);
                req.ContentType = "application/json; charset=utf-8";
                req.ContentLength = b.Length;
                using (var s = req.GetRequestStream()) s.Write(b, 0, b.Length);
            }
            using (var resp = (HttpWebResponse)req.GetResponse())
            using (var sr = new StreamReader(resp.GetResponseStream(), Encoding.UTF8))
            {
                return sr.ReadToEnd();
            }
        }

        public static int Main(string[] args)
        {
            string cmd = args.Length > 0 ? args[0].ToLowerInvariant() : "status";
            int port = 11440;
            string jarvisRoot = "";
            string coreRoot = DetectCoreRoot();

            for (int i = 1; i < args.Length; i++)
            {
                if (args[i] == "--port" && i + 1 < args.Length) int.TryParse(args[++i], out port);
                else if (args[i] == "--jarvis-root" && i + 1 < args.Length) jarvisRoot = Path.GetFullPath(args[++i]);
                else if (args[i] == "--core-root" && i + 1 < args.Length) coreRoot = Path.GetFullPath(args[++i]);
            }
            if (string.IsNullOrWhiteSpace(jarvisRoot))
            {
                jarvisRoot = Directory.GetParent(coreRoot).FullName;
            }

            if (cmd == "serve")
            {
                var daemon = new CoreDaemon(jarvisRoot, coreRoot, port);
                return daemon.Serve();
            }
            if (cmd == "probe")
            {
                var hw = HardwareProbe.Probe(coreRoot);
                string stateDir = Path.Combine(coreRoot, "state");
                Directory.CreateDirectory(stateDir);
                File.WriteAllText(Path.Combine(stateDir, "hardware.json"), JsonUtil.Serialize(hw), new UTF8Encoding(false));
                Console.WriteLine(JsonUtil.Serialize(hw));
                return 0;
            }
            if (cmd == "scan")
            {
                var idx = ModelScanner.ScanWorkspace(jarvisRoot, coreRoot);
                string stateDir = Path.Combine(coreRoot, "state");
                Directory.CreateDirectory(stateDir);
                File.WriteAllText(Path.Combine(stateDir, "models_index.json"), JsonUtil.Serialize(idx), new UTF8Encoding(false));
                Console.WriteLine(JsonUtil.Serialize(idx));
                return 0;
            }
            if (cmd == "ensure")
            {
                string healthUrl = string.Format("http://127.0.0.1:{0}/health", port);
                try
                {
                    string h = HttpCall(healthUrl, "GET", null, 1500);
                    Console.WriteLine(h);
                    return 0;
                }
                catch { }

                string exeSelf = Process.GetCurrentProcess().MainModule.FileName;
                string serveArgs = string.Format("serve --port {0} --core-root \"{1}\" --jarvis-root \"{2}\"", port, coreRoot, jarvisRoot);
                if (!StartDetachedProcess(exeSelf, serveArgs, coreRoot))
                {
                    var psi = new ProcessStartInfo
                    {
                        FileName = exeSelf,
                        Arguments = serveArgs,
                        WorkingDirectory = coreRoot,
                        UseShellExecute = false,
                        CreateNoWindow = true
                    };
                    Process.Start(psi);
                }

                for (int i = 0; i < 30; i++)
                {
                    try
                    {
                        string h = HttpCall(healthUrl, "GET", null, 1000);
                        Console.WriteLine(h);
                        return 0;
                    }
                    catch { }
                    Thread.Sleep(500);
                }
                Console.Error.WriteLine("{\"ok\":false,\"error\":\"Timed out starting jarvis-core daemon\"}");
                return 1;
            }
            if (cmd == "status")
            {
                try
                {
                    Console.WriteLine(HttpCall(string.Format("http://127.0.0.1:{0}/v1/status", port), "GET", null, 3000));
                    return 0;
                }
                catch
                {
                    var daemon = new CoreDaemon(jarvisRoot, coreRoot, port);
                    var st = daemon.GetStatus();
                    st["daemon_online"] = false;
                    Console.WriteLine(JsonUtil.Serialize(st));
                    return 0;
                }
            }
            if (cmd == "stop")
            {
                try { HttpCall(string.Format("http://127.0.0.1:{0}/v1/runtime/stop-all", port), "POST", "{}", 5000); } catch { }
                string pidPath = Path.Combine(coreRoot, "state", "core.pid");
                if (File.Exists(pidPath))
                {
                    int pid;
                    if (int.TryParse(File.ReadAllText(pidPath).Trim(), out pid))
                    {
                        try
                        {
                            using (var p = Process.GetProcessById(pid))
                            {
                                if (p.MainModule != null && p.MainModule.FileName.StartsWith(coreRoot, StringComparison.OrdinalIgnoreCase))
                                    p.Kill();
                            }
                        }
                        catch { }
                    }
                    try { File.Delete(pidPath); } catch { }
                }
                Console.WriteLine("{\"ok\":true,\"stopped\":true}");
                return 0;
            }

            Console.Error.WriteLine("Usage: jarvis-core.exe <serve|ensure|probe|scan|status|stop> [--port 11440]");
            return 1;
        }
    }
}
