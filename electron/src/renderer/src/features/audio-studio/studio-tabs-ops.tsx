import { useState } from 'react';
import {
  ActivityIcon,
  AudioLinesIcon,
  MessageSquareIcon,
  MusicIcon,
  NetworkIcon,
  ServerIcon,
  SettingsIcon,
  SparklesIcon,
  UploadIcon,
  Volume2Icon,
  WrenchIcon,
} from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import { Textarea } from '@/components/ui/textarea';
import { apiJson, describeError } from '@/lib/api/client';
import { backendWebSocketUrl } from '@/lib/api/websocket';
import {
  cancelStudioJob,
  selectStudioProfile,
  studioArtifactDownloadUrl,
  submitStudioJob,
  swapStudioCapabilityModel,
  uploadStudioAudio,
} from './studio-api';
import type { StudioSharedProps } from './studio-tabs-core';

export interface NodeCapEntry {
  node_id: string;
  name: string;
  status: string;
  gpu_vram_mb?: number;
}

export function WorkspaceTab({
  models,
  onStatus,
  onError,
  onRefresh,
}: StudioSharedProps) {
  const [uploadedUri, setUploadedUri] = useState('');
  const [ttsText, setTtsText] = useState('Namaste from Jarvis Adaptive Local AI Audio Studio.');
  const [ttsModel, setTtsModel] = useState('kokoro_v0_19');
  const [asrLang, setAsrLang] = useState('en');
  const [dspProfile, setDspProfile] = useState('denoise_raw');
  const [musicPrompt, setMusicPrompt] = useState('Warm ambient acoustic melody at 90 BPM');
  const [sfxPrompt, setSfxPrompt] = useState('Soft UI confirmation chime');
  const [bookTitle, setBookTitle] = useState('Studio Sample');
  const [bookText, setBookText] = useState('Chapter 1\nWelcome to the local adaptive studio.\n\nChapter 2\nPortable pipelines run offline.');
  const [convSession, setConvSession] = useState('');
  const [convLog, setConvLog] = useState<string[]>([]);
  const [wsConnected, setWsConnected] = useState(false);

  const handleUpload = async (file?: File) => {
    if (!file) return;
    onError('');
    try {
      const art = await uploadStudioAudio(file);
      setUploadedUri(art.uri);
      onStatus(`Uploaded ${file.name} -> ${art.uri}`);
    } catch (err) {
      onError(describeError(err));
    }
  };

  const runDirectTask = async (
    label: string,
    endpoint: string,
    payload: Record<string, unknown>,
  ) => {
    onError('');
    onStatus(`Running ${label}...`);
    try {
      const res = await apiJson<Record<string, unknown>>(endpoint, {
        method: 'POST',
        body: JSON.stringify(payload),
      });
      onStatus(`${label} finished: ${JSON.stringify(res).slice(0, 160)}`);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    }
  };

  const startConversation = async () => {
    try {
      const res = await apiJson<{ session?: { session_id: string } }>('/api/v1/conversation/start', {
        method: 'POST',
        body: JSON.stringify({ voice: 'jarvis_indian_en' }),
      });
      const sid = res.session?.session_id || '';
      setConvSession(sid);
      setConvLog((prev) => [...prev, `Started session ${sid}`]);
      if (sid) {
        const wsUrl = await backendWebSocketUrl(`/api/v1/ws/conversation/${sid}`);
        const ws = new WebSocket(wsUrl);
        ws.onopen = () => setWsConnected(true);
        ws.onclose = () => setWsConnected(false);
        ws.onmessage = (evt) => setConvLog((prev) => [...prev.slice(-8), String(evt.data).slice(0, 180)]);
      }
    } catch (err) {
      onError(describeError(err));
    }
  };

  const sendConvTurn = async () => {
    if (!convSession || !uploadedUri) {
      onError('Start a session and upload/specify an audio URI first.');
      return;
    }
    await runDirectTask('Conversation Turn', `/api/v1/conversation/${convSession}/turn`, { audio_uri: uploadedUri });
  };

  const bargeInConv = async () => {
    if (!convSession) return;
    await runDirectTask('Barge-in', `/api/v1/conversation/${convSession}/barge-in`, {});
  };

  const ttsModels = models.filter((m) => m.role === 'tts' || (m.capabilities ?? []).includes('tts'));

  return (
    <div className="grid gap-4">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <UploadIcon className="size-4" /> Source Audio / Artifact Input
          </CardTitle>
          <CardDescription>Upload local WAV/MP3/MP4 or paste an existing artifact URI for downstream tools</CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap items-center gap-2">
          <Input
            type="file"
            aria-label="Upload audio or video file"
            accept="audio/*,video/*"
            onChange={(e) => void handleUpload(e.target.files?.[0])}
            className="max-w-72"
          />
          <Input
            aria-label="Active audio URI"
            placeholder="artifact://... or local path"
            value={uploadedUri}
            onChange={(e) => setUploadedUri(e.target.value)}
            className="min-w-64 flex-1"
          />
        </CardContent>
      </Card>

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Volume2Icon className="size-4" /> Speech Synthesis (TTS)
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-2">
            <Textarea value={ttsText} onChange={(e) => setTtsText(e.target.value)} rows={3} />
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="TTS model"
                value={ttsModel}
                onChange={(e) => setTtsModel(e.target.value)}
                className="h-8 rounded-md border border-input bg-background px-2 text-xs"
              >
                {ttsModels.map((m) => (
                  <option key={m.model_id} value={m.model_id}>
                    {m.label} ({m.state})
                  </option>
                ))}
              </select>
              <Button
                size="sm"
                onClick={() =>
                  void runDirectTask('TTS Generation', '/api/v1/tts', {
                    text: ttsText,
                    model_id: ttsModel,
                    voice: 'jarvis_indian_en',
                  })
                }
              >
                Generate Speech
              </Button>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <AudioLinesIcon className="size-4" /> Transcription, Diarization, Enhancement &amp; Stems
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <Input
                aria-label="ASR language"
                value={asrLang}
                onChange={(e) => setAsrLang(e.target.value)}
                className="w-20"
                placeholder="en"
              />
              <Button
                size="sm"
                onClick={() =>
                  void runDirectTask('Transcribe', '/api/v1/transcribe', {
                    audio_uri: uploadedUri,
                    language: asrLang,
                  })
                }
              >
                Transcribe (ASR)
              </Button>
              <Button
                size="sm"
                variant="outline"
                onClick={() =>
                  void runDirectTask('Meeting Diarize', '/api/v1/diarize', {
                    audio_uri: uploadedUri,
                  })
                }
              >
                Diarize Meeting
              </Button>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <select
                aria-label="Enhancement profile"
                value={dspProfile}
                onChange={(e) => setDspProfile(e.target.value)}
                className="h-8 rounded-md border border-input bg-background px-2 text-xs"
              >
                <option value="denoise_raw">Pure Neural Denoise (GTCRN Raw)</option>
                <option value="conversation">Conversation Speech (+HPF/Warmth)</option>
                <option value="narration">Narration / Audiobook Master (-16 LUFS)</option>
                <option value="meeting">Meeting Speech Clarity</option>
                <option value="dubbing">Dubbing Speech Master</option>
                <option value="music">Music Mastering</option>
                <option value="raw">Raw Passthrough / QC</option>
              </select>
              <Button
                size="sm"
                variant="outline"
                onClick={() =>
                  void runDirectTask('Audio Enhance', '/api/v1/enhance', {
                    audio_uri: uploadedUri,
                    profile: dspProfile,
                  })
                }
              >
                Enhance / DSP
              </Button>
              <Button
                size="sm"
                variant="outline"
                onClick={() =>
                  void runDirectTask('Stem Separation', '/api/v1/stems/separate', {
                    audio_uri: uploadedUri,
                  })
                }
              >
                Separate Stems (Demucs)
              </Button>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <MusicIcon className="size-4" /> Music, SFX &amp; Video Dubbing
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-2">
            <div className="flex gap-2">
              <Input value={musicPrompt} onChange={(e) => setMusicPrompt(e.target.value)} placeholder="Music prompt..." />
              <Button
                size="sm"
                onClick={() =>
                  void submitStudioJob('music_generate', { prompt: musicPrompt, duration_s: 8 })
                    .then(() => onRefresh())
                    .catch((e) => onError(describeError(e)))
                }
              >
                Queue Music
              </Button>
            </div>
            <div className="flex gap-2">
              <Input value={sfxPrompt} onChange={(e) => setSfxPrompt(e.target.value)} placeholder="SFX prompt..." />
              <Button
                size="sm"
                variant="outline"
                onClick={() =>
                  void runDirectTask('SFX', '/api/v1/sfx/generate', {
                    prompt: sfxPrompt,
                    duration_s: 1.5,
                  })
                }
              >
                Generate SFX
              </Button>
              <Button
                size="sm"
                variant="outline"
                onClick={() =>
                  void runDirectTask('Video Dubbing', '/api/v1/dub', {
                    video_uri: uploadedUri,
                    target_language: 'en',
                  })
                }
              >
                Dub Video
              </Button>
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <MessageSquareIcon className="size-4" /> Real-Time Voice &amp; Audiobook
            </CardTitle>
          </CardHeader>
          <CardContent className="grid gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <Button size="sm" variant="outline" onClick={() => void startConversation()}>
                Start WS Session
              </Button>
              <Button size="sm" variant="outline" onClick={() => void sendConvTurn()}>
                Send Turn
              </Button>
              <Button size="sm" variant="destructive" onClick={() => void bargeInConv()}>
                Barge-In
              </Button>
              <Badge variant={wsConnected ? 'default' : 'outline'}>
                {wsConnected ? 'WS Live' : convSession ? 'HTTP Ready' : 'Idle'}
              </Badge>
            </div>
            {convLog.length > 0 && (
              <div className="max-h-20 overflow-y-auto rounded border border-border/50 p-1.5 text-[11px] text-muted-foreground">
                {convLog.map((l, i) => (
                  <div key={i}>{l}</div>
                ))}
              </div>
            )}
            <Textarea
              aria-label="Audiobook chapters text"
              value={bookText}
              onChange={(e) => setBookText(e.target.value)}
              rows={2}
            />
            <div className="flex flex-wrap gap-2 pt-1">
              <Input value={bookTitle} onChange={(e) => setBookTitle(e.target.value)} className="w-40" />
              <Button
                size="sm"
                onClick={() =>
                  void runDirectTask('Audiobook Render', '/api/v1/longform/render', {
                    title: bookTitle,
                    text: bookText,
                    format: 'm4b',
                  })
                }
              >
                Render Multi-Chapter M4B
              </Button>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

export function JobManagerTab({ jobs, onError, onRefresh }: StudioSharedProps) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <ActivityIcon className="size-4" /> Jobs &amp; Artifacts ({jobs.length})
        </CardTitle>
        <CardDescription>Live queue progress, cancellation, error diagnostics, and generated audio playback</CardDescription>
      </CardHeader>
      <CardContent className="grid gap-2">
        {jobs.map((j) => (
          <div key={j.job_id} className="grid gap-1.5 rounded-md border border-border/60 p-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <strong>{j.task_type}</strong> · <code>{j.job_id}</code> · Model: {j.selected_model ?? 'auto'}
              </div>
              <div className="flex items-center gap-2">
                <Badge variant={j.status === 'completed' ? 'default' : j.status === 'failed' ? 'destructive' : 'outline'}>
                  {j.status} {typeof j.progress === 'number' ? `(${Math.round(j.progress * 100)}%)` : ''}
                </Badge>
                {(j.status === 'queued' || j.status === 'running') && (
                  <Button
                    size="sm"
                    variant="destructive"
                    onClick={() => void cancelStudioJob(j.job_id).then(onRefresh).catch((e) => onError(describeError(e)))}
                  >
                    Cancel
                  </Button>
                )}
              </div>
            </div>
            {j.error_message && <div className="text-destructive">{j.error_message}</div>}
            {(j.artifact_uris ?? []).map((uri) => (
              <div key={uri} className="flex flex-wrap items-center gap-2">
                {/\.(wav|mp3|ogg|flac|m4a|m4b)$/i.test(uri) || uri.startsWith('artifact://') ? (
                  <audio controls preload="none" className="h-7 w-64" src={studioArtifactDownloadUrl(uri)} />
                ) : null}
                <a href={studioArtifactDownloadUrl(uri)} target="_blank" rel="noreferrer" className="text-[11px] text-primary underline">
                  {uri}
                </a>
              </div>
            ))}
          </div>
        ))}
        {jobs.length === 0 && <p className="text-muted-foreground">No studio jobs recorded yet.</p>}
      </CardContent>
    </Card>
  );
}

export function AudioToolsTab({ inputs, outputs, onStatus, onError, onRefresh }: StudioSharedProps) {
  const [qcUri, setQcUri] = useState('');
  const [voiceName, setVoiceName] = useState('Consented Demo Voice');
  const [consentText, setConsentText] = useState('I consent to clone this test sample for local evaluation.');

  const runBench = async () => {
    try {
      const res = await apiJson<Record<string, unknown>>('/api/v1/benchmark/run', {
        method: 'POST',
        body: JSON.stringify({ text: 'Adaptive local benchmark verification sample.' }),
      });
      onStatus(`Benchmark completed: ${JSON.stringify(res).slice(0, 150)}`);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    }
  };

  const runQc = async () => {
    try {
      const res = await apiJson<Record<string, unknown>>('/api/v1/dsp/qc', {
        method: 'POST',
        body: JSON.stringify({ audio_uri: qcUri }),
      });
      onStatus(`Audio QC: ${JSON.stringify(res).slice(0, 180)}`);
    } catch (err) {
      onError(describeError(err));
    }
  };

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <WrenchIcon className="size-4" /> QC &amp; Benchmark Utilities
          </CardTitle>
        </CardHeader>
        <CardContent className="grid gap-2">
          <div className="flex gap-2">
            <Input value={qcUri} onChange={(e) => setQcUri(e.target.value)} placeholder="Artifact URI or local WAV path" />
            <Button size="sm" variant="outline" onClick={() => void runQc()}>
              Run Audio QC
            </Button>
          </div>
          <Button size="sm" onClick={() => void runBench()}>
            <SparklesIcon className="mr-1 size-3.5" /> Run Live Model Benchmark
          </Button>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Voice Cloning Consent &amp; Device Inventory</CardTitle>
          <CardDescription>
            {inputs.length} inputs · {outputs.length} outputs registered on host
          </CardDescription>
        </CardHeader>
        <CardContent className="grid gap-2">
          <Input value={voiceName} onChange={(e) => setVoiceName(e.target.value)} placeholder="Voice profile name" />
          <Input value={consentText} onChange={(e) => setConsentText(e.target.value)} placeholder="Consent record" />
          <div className="flex gap-2">
            <Button
              size="sm"
              variant="outline"
              onClick={() =>
                void apiJson('/api/v1/voices/clone', {
                  method: 'POST',
                  body: JSON.stringify({
                    name: voiceName,
                    audio_uri: qcUri,
                    consent_acknowledged: true,
                    consent_scope: 'local_studio_only',
                    transcript: consentText,
                  }),
                })
                  .then(() => onStatus('Voice cloning request submitted.'))
                  .catch((e) => onError(describeError(e)))
              }
            >
              Register Consented Voice Profile
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

export function NodeManagerTab({
  nodes,
}: StudioSharedProps & { nodes: NodeCapEntry[] }) {
  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <NetworkIcon className="size-4" /> Node Manager (Distributed Execution)
        </CardTitle>
        <CardDescription>
          Manage local and remote Audio Studio compute nodes for multi-machine DAG stage scheduling
        </CardDescription>
      </CardHeader>
      <CardContent className="grid gap-2">
        {nodes.map((n) => (
          <div key={n.node_id} className="flex items-center justify-between rounded-md border border-border/60 p-2.5">
            <div className="flex items-center gap-2">
              <ServerIcon className="size-4 text-muted-foreground" />
              <span>
                <strong>{n.name}</strong> ({n.node_id})
              </span>
            </div>
            <div className="flex items-center gap-2">
              {typeof n.gpu_vram_mb === 'number' && <Badge variant="outline">{n.gpu_vram_mb} MB VRAM</Badge>}
              <Badge variant={n.status === 'online' ? 'default' : 'outline'}>{n.status}</Badge>
            </div>
          </div>
        ))}
        {nodes.length === 0 && (
          <p className="text-muted-foreground">
            Running in single-node local mode. Register remote worker nodes via <code>POST /api/v1/nodes/register</code> or CLI{' '}
            <code>nodes register</code> when distributed cluster mode is enabled.
          </p>
        )}
      </CardContent>
    </Card>
  );
}

export function SettingsTab({ caps, models, onStatus, onError, onRefresh }: StudioSharedProps) {
  const [selectedProfile, setSelectedProfile] = useState(caps?.configuration_profile ?? 'balanced');
  const [availableProfiles, setAvailableProfiles] = useState<string[]>([
    'low_resource',
    'balanced',
    'high_quality',
    'fastest_response',
    'gpu_intensive',
    'cpu_only',
  ]);
  const [swapCap, setSwapCap] = useState('asr');
  const [swapModel, setSwapModel] = useState(caps?.active_selections?.asr?.model_id ?? '');
  const [swapDevice, setSwapDevice] = useState('auto');

  const applyProfile = async () => {
    try {
      const res = await selectStudioProfile(selectedProfile);
      onStatus(`Configuration profile updated: ${JSON.stringify(res).slice(0, 140)}`);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    }
  };

  const applySwap = async () => {
    if (!swapModel) return;
    try {
      await swapStudioCapabilityModel(swapCap, swapModel, swapDevice);
      onStatus(`Swapped ${swapCap} default -> ${swapModel} (${swapDevice}).`);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    }
  };

  const triggerBackup = async () => {
    try {
      const res = await apiJson<Record<string, unknown>>('/api/v1/admin/backup', { method: 'POST', body: '{}' });
      onStatus(`Database backup saved: ${JSON.stringify(res).slice(0, 140)}`);
    } catch (err) {
      onError(describeError(err));
    }
  };

  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <SettingsIcon className="size-4" /> Model Configuration Profiles
          </CardTitle>
          <CardDescription>Switch global execution &amp; model preference profile without editing files</CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap items-center gap-2">
          <select
            aria-label="Configuration profile"
            value={selectedProfile}
            onChange={(e) => setSelectedProfile(e.target.value)}
            className="h-8 rounded-md border border-input bg-background px-2 text-xs"
          >
            {availableProfiles.map((p) => (
              <option key={p} value={p}>
                {p}
              </option>
            ))}
          </select>
          <Button size="sm" onClick={() => void applyProfile()}>
            Apply Profile
          </Button>
          <Button
            size="sm"
            variant="outline"
            onClick={() =>
              void apiJson<{ available_profiles?: string[] }>('/api/v1/profiles')
                .then((r) => {
                  if (r.available_profiles?.length) setAvailableProfiles(r.available_profiles);
                })
                .catch((e) => onError(describeError(e)))
            }
          >
            Sync Profiles
          </Button>
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Per-Capability Backend &amp; Model Swap</CardTitle>
        </CardHeader>
        <CardContent className="grid gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Target capability"
              value={swapCap}
              onChange={(e) => setSwapCap(e.target.value)}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs"
            >
              {(caps?.capabilities ?? ['asr', 'tts', 'diarization', 'speech_enhancement', 'stem_separation', 'music_generation']).map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>
            <select
              aria-label="Target model"
              value={swapModel}
              onChange={(e) => setSwapModel(e.target.value)}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs"
            >
              <option value="">Select model...</option>
              {models.map((m) => (
                <option key={m.model_id} value={m.model_id}>
                  {m.model_id}
                </option>
              ))}
            </select>
            <select
              aria-label="Target device"
              value={swapDevice}
              onChange={(e) => setSwapDevice(e.target.value)}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs"
            >
              <option value="auto">auto</option>
              <option value="cuda">cuda</option>
              <option value="cpu">cpu</option>
              <option value="onnx_cpu">onnx_cpu</option>
            </select>
            <Button size="sm" onClick={() => void applySwap()}>
              Swap Active Model
            </Button>
          </div>
          <div className="pt-2">
            <Button size="sm" variant="outline" onClick={() => void triggerBackup()}>
              Create SQLite Studio Backup
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}
