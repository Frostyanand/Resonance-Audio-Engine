import { useCallback, useEffect, useState } from 'react';
import { ActivityIcon, CpuIcon, MicIcon, MusicIcon, RefreshCwIcon, Volume2Icon } from 'lucide-react';
import { WorkspaceHeader } from '@/components/app-shell/workspace-header';
import { Button } from '@/components/ui/button';
import { Input } from '@/components/ui/input';
import { apiJson, describeError } from '@/lib/api/client';

interface HardwareInfo {
  ok?: boolean;
  tier?: string;
  tier_policy?: string;
  core_broker_online?: boolean;
  nvidia_gpu_found?: boolean;
  gpu_name?: string;
  total_vram_mb?: number;
  free_vram_mb?: number;
  total_ram_mb?: number;
  free_ram_mb?: number;
  usable_ram_budget_mb?: number;
  disk_free_gb?: number;
}

interface StudioModelItem {
  model_id: string;
  label: string;
  role: string;
  state: string;
  min_tier: string;
  vram_est_mb: number;
  ram_est_mb: number;
  license: string;
}

interface StudioDeviceItem {
  index: number;
  name: string;
  hostapi: string;
  max_input_channels: number;
  max_output_channels: number;
  default_samplerate: number;
}

interface StudioJobItem {
  job_id: string;
  task_type: string;
  status: string;
  stage?: string;
  progress?: number;
  error_message?: string;
}

export function AudioStudioPage() {
  const [hw, setHw] = useState<HardwareInfo | null>(null);
  const [models, setModels] = useState<StudioModelItem[]>([]);
  const [inputs, setInputs] = useState<StudioDeviceItem[]>([]);
  const [outputs, setOutputs] = useState<StudioDeviceItem[]>([]);
  const [jobs, setJobs] = useState<StudioJobItem[]>([]);
  const [leasesCount, setLeasesCount] = useState(0);
  const [loading, setLoading] = useState(true);
  const [statusMsg, setStatusMsg] = useState('');
  const [errMsg, setErrMsg] = useState('');

  const [ttsText, setTtsText] = useState('Namaste from Jarvis Adaptive Audio Studio.');
  const [ttsVoice, setTtsVoice] = useState('jarvis_indian_en');
  const [musicPrompt, setMusicPrompt] = useState('Warm ambient lo-fi study beat with soft piano');
  const [lastOutput, setLastOutput] = useState<string>('');

  const refreshAll = useCallback(async () => {
    setLoading(true);
    setErrMsg('');
    try {
      const [hwRes, modRes, devRes, jobRes, leaseRes] = await Promise.all([
        apiJson<HardwareInfo>('/v1/hardware'),
        apiJson<{ models: StudioModelItem[] }>('/v1/models'),
        apiJson<{ inputs: StudioDeviceItem[]; outputs: StudioDeviceItem[] }>('/v1/devices'),
        apiJson<{ jobs: StudioJobItem[] }>('/v1/jobs?limit=15'),
        apiJson<{ leases?: unknown[] }>('/v1/resources/leases'),
      ]);
      setHw(hwRes);
      setModels(modRes.models ?? []);
      setInputs(devRes.inputs ?? []);
      setOutputs(devRes.outputs ?? []);
      setJobs(jobRes.jobs ?? []);
      setLeasesCount((leaseRes.leases ?? []).length);
    } catch (err) {
      setErrMsg(describeError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const runMicTest = async () => {
    setStatusMsg('Testing physical laptop microphone…');
    setErrMsg('');
    try {
      const res = await apiJson<Record<string, unknown>>('/v1/devices/mic-test', {
        method: 'POST',
        body: JSON.stringify({ duration_s: 0.6 }),
      });
      setLastOutput(JSON.stringify(res, null, 2));
      setStatusMsg('Microphone diagnostic complete (temp recording purged).');
    } catch (err) {
      setErrMsg(describeError(err));
      setStatusMsg('');
    }
  };

  const runQuickTts = async () => {
    setStatusMsg('Synthesizing speech via /api/v1/tts…');
    setErrMsg('');
    try {
      const res = await apiJson<Record<string, unknown>>('/v1/tts', {
        method: 'POST',
        body: JSON.stringify({ text: ttsText, voice_id: ttsVoice }),
      });
      setLastOutput(JSON.stringify(res, null, 2));
      setStatusMsg(`TTS ready (${String(res.duration_s ?? '')}s).`);
      void refreshAll();
    } catch (err) {
      setErrMsg(describeError(err));
      setStatusMsg('');
    }
  };

  const runQuickMusic = async () => {
    setStatusMsg('Submitting exclusive music job via Core allocator…');
    setErrMsg('');
    try {
      const res = await apiJson<Record<string, unknown>>('/v1/jobs', {
        method: 'POST',
        body: JSON.stringify({
          task_type: 'music_generate',
          input: { prompt: musicPrompt },
          parameters: { duration_s: 6.0, style: 'lofi', exclusive: true },
        }),
      });
      setLastOutput(JSON.stringify(res, null, 2));
      setStatusMsg('Music job queued.');
      void refreshAll();
    } catch (err) {
      setErrMsg(describeError(err));
      setStatusMsg('');
    }
  };

  const unloadModel = async (modelId: string) => {
    setStatusMsg(`Unloading ${modelId}…`);
    try {
      await apiJson(`/v1/models/${encodeURIComponent(modelId)}/unload`, { method: 'POST', body: '{}' });
      setStatusMsg(`Unloaded ${modelId}.`);
      void refreshAll();
    } catch (err) {
      setErrMsg(describeError(err));
    }
  };

  return (
    <div className="flex h-full min-h-0 flex-col overflow-auto">
      <WorkspaceHeader>
        <div className="flex items-center gap-2">
          <ActivityIcon className="size-4 text-muted-foreground" />
          <h1 className="text-sm font-medium">Adaptive Audio Studio</h1>
        </div>
        <Button size="sm" variant="outline" onClick={() => void refreshAll()} disabled={loading}>
          <RefreshCwIcon className="mr-1.5 size-3.5" />
          Refresh
        </Button>
      </WorkspaceHeader>

      <div className="mx-auto w-full max-w-6xl space-y-6 p-6">
        {errMsg && (
          <div className="rounded-lg border border-destructive/40 bg-destructive/10 px-4 py-2 text-xs text-destructive">
            {errMsg}
          </div>
        )}
        {statusMsg && (
          <div className="rounded-lg border border-border bg-muted/40 px-4 py-2 text-xs text-muted-foreground">
            {statusMsg}
          </div>
        )}

        <section className="grid gap-4 md:grid-cols-3">
          <div className="rounded-xl border border-border bg-card p-4">
            <div className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
              <CpuIcon className="size-4" /> Jarvis Core & Hardware Tier
            </div>
            <div className="mt-2 text-lg font-semibold">
              {hw?.tier ?? '—'} · {hw?.core_broker_online ? 'Core Online' : 'Standalone'}
            </div>
            <div className="mt-1 text-xs text-muted-foreground">
              {hw?.gpu_name ?? 'CPU'} · VRAM {hw?.free_vram_mb ?? 0}/{hw?.total_vram_mb ?? 0} MB · RAM Budget{' '}
              {hw?.usable_ram_budget_mb ?? 0} MB · Active Leases: {leasesCount}
            </div>
          </div>

          <div className="rounded-xl border border-border bg-card p-4">
            <div className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
              <MicIcon className="size-4" /> Physical Audio Devices
            </div>
            <div className="mt-2 text-sm font-medium">
              {inputs.length} Inputs · {outputs.length} Outputs
            </div>
            <div className="mt-2 flex gap-2">
              <Button size="sm" variant="secondary" onClick={() => void runMicTest()}>
                Test Built-in Mic
              </Button>
            </div>
          </div>

          <div className="rounded-xl border border-border bg-card p-4">
            <div className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
              <Volume2Icon className="size-4" /> Quick Speech Generation
            </div>
            <div className="mt-2 flex gap-2">
              <Input value={ttsText} onChange={(e) => setTtsText(e.target.value)} placeholder="Speech text" />
              <Input
                className="w-36"
                value={ttsVoice}
                onChange={(e) => setTtsVoice(e.target.value)}
                placeholder="Voice ID"
              />
              <Button size="sm" onClick={() => void runQuickTts()}>
                Speak
              </Button>
            </div>
          </div>
        </section>

        <section className="rounded-xl border border-border bg-card p-4">
          <div className="flex items-center gap-2 text-xs font-medium text-muted-foreground">
            <MusicIcon className="size-4" /> Exclusive Neural Music Generation (ACE-Step 1.5 Turbo)
          </div>
          <div className="mt-2 flex gap-2">
            <Input
              value={musicPrompt}
              onChange={(e) => setMusicPrompt(e.target.value)}
              placeholder="Music prompt (instrumentals, mood, BPM)"
            />
            <Button size="sm" onClick={() => void runQuickMusic()}>
              Generate Music
            </Button>
          </div>
        </section>

        <section className="rounded-xl border border-border bg-card p-4">
          <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
            Registered Models ({models.length})
          </h2>
          <div className="mt-3 grid gap-2 md:grid-cols-2">
            {models.slice(0, 16).map((m) => (
              <div
                key={m.model_id}
                className="flex items-center justify-between rounded-lg border border-border/60 px-3 py-2 text-xs"
              >
                <div className="min-w-0 pr-2">
                  <div className="truncate font-medium">{m.model_id}</div>
                  <div className="text-muted-foreground">
                    {m.role.toUpperCase()} · {m.min_tier} · VRAM {m.vram_est_mb} MB · {m.license}
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  <span className="rounded bg-muted px-2 py-0.5 font-mono text-[11px]">{m.state}</span>
                  {(m.state === 'LOADED' || m.state === 'BUSY') && (
                    <Button size="sm" variant="ghost" onClick={() => void unloadModel(m.model_id)}>
                      Unload
                    </Button>
                  )}
                </div>
              </div>
            ))}
          </div>
        </section>

        {jobs.length > 0 && (
          <section className="rounded-xl border border-border bg-card p-4">
            <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Recent Jobs</h2>
            <div className="mt-2 space-y-1 text-xs">
              {jobs.slice(0, 8).map((j) => (
                <div key={j.job_id} className="flex items-center justify-between border-b border-border/40 py-1">
                  <span className="font-mono">{j.job_id}</span>
                  <span>{j.task_type}</span>
                  <span>{j.status}</span>
                </div>
              ))}
            </div>
          </section>
        )}

        {lastOutput && (
          <section className="rounded-xl border border-border bg-card p-4">
            <h2 className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">Last API Output</h2>
            <pre className="mt-2 max-h-64 overflow-auto text-[11px] leading-relaxed">{lastOutput}</pre>
          </section>
        )}
      </div>
    </div>
  );
}
