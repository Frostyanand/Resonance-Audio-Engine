import { useMemo, useState } from 'react';
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  type Edge,
  type Node,
} from '@xyflow/react';
import '@xyflow/react/dist/style.css';
import {
  CheckCircle2Icon,
  CpuIcon,
  DownloadIcon,
  HardDriveIcon,
  LayersIcon,
  MicIcon,
  PlayIcon,
  PlusIcon,
  RefreshCwIcon,
  Trash2Icon,
  Volume2Icon,
} from 'lucide-react';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Input } from '@/components/ui/input';
import {
  type ExecutionPlanInfo,
  type PipelineRunInfo,
  type PipelineSpec,
  type PipelineStageSpec,
  type StudioCapabilitiesInfo,
  type StudioDeviceItem,
  type StudioHardware,
  type StudioJobItem,
  type StudioModelItem,
  executeStudioPipeline,
  fetchStudioRecommendations,
  installStudioModel,
  planStudioPipeline,
  resumePipelineRun,
  saveStudioPipeline,
  studioArtifactDownloadUrl,
  swapStudioCapabilityModel,
  uninstallStudioModel,
  unloadStudioModel,
} from './studio-api';
import { apiJson, describeError } from '@/lib/api/client';

export interface StudioSharedProps {
  hw: StudioHardware | null;
  caps: StudioCapabilitiesInfo | null;
  models: StudioModelItem[];
  jobs: StudioJobItem[];
  pipelines: PipelineSpec[];
  pipelineRuns: PipelineRunInfo[];
  inputs: StudioDeviceItem[];
  outputs: StudioDeviceItem[];
  leasesCount: number;
  leaseMode: string;
  workers: Array<{ worker_id: string; model_id: string; pid: number; device: string }>;
  onStatus: (msg: string) => void;
  onError: (err: string) => void;
  onRefresh: () => Promise<void>;
}

const STATE_BADGE: Record<string, 'default' | 'secondary' | 'destructive' | 'outline'> = {
  LOADED: 'default',
  READY: 'default',
  INSTALLED: 'secondary',
  VERIFIED: 'secondary',
  BUSY: 'outline',
  FAILED: 'destructive',
  UNSUPPORTED_ON_THIS_HARDWARE: 'destructive',
};

export function DashboardTab({
  hw,
  caps,
  models,
  jobs,
  pipelines,
  pipelineRuns,
  leasesCount,
  leaseMode,
  workers,
  onError,
  onRefresh,
}: StudioSharedProps) {
  const activeModels = models.filter((m) => m.state === 'LOADED' || m.state === 'BUSY');
  const installedModels = models.filter((m) =>
    ['INSTALLED', 'VERIFIED', 'READY', 'LOADED', 'BUSY', 'UNLOADED'].includes(m.state),
  );
  const runningJobs = jobs.filter((j) => j.status === 'running' || j.status === 'queued');
  const completedOutputs = jobs
    .filter((j) => j.status === 'completed' && (j.artifact_uris?.length ?? 0) > 0)
    .slice(0, 6);

  const handleQuickUnload = async (modelId: string) => {
    try {
      await unloadStudioModel(modelId);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    }
  };

  return (
    <div className="grid gap-4">
      <div className="grid gap-3 md:grid-cols-4">
        <Card size="sm">
          <CardHeader>
            <CardDescription>Hardware Profile</CardDescription>
            <CardTitle className="flex items-center justify-between">
              <span>{hw?.hardware_profile ?? 'Detecting'}</span>
              <Badge variant={hw?.core_broker_online ? 'default' : 'outline'}>
                {hw?.core_broker_online ? `Core ${hw?.tier_policy ?? hw?.tier ?? 'T1'}` : 'Standalone'}
              </Badge>
            </CardTitle>
          </CardHeader>
          <CardContent className="text-muted-foreground">
            {hw?.gpu_name ?? 'CPU Execution'} · Policy Profile: {caps?.configuration_profile ?? 'Balanced'}
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardDescription>Memory &amp; VRAM</CardDescription>
            <CardTitle>
              {hw?.free_vram_mb ?? 0} / {hw?.total_vram_mb ?? 0} MB VRAM
            </CardTitle>
          </CardHeader>
          <CardContent className="text-muted-foreground">
            RAM Free: {hw?.free_ram_mb ?? 0} / {hw?.total_ram_mb ?? 0} MB ({hw?.memory_pressure ?? 'normal'})
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardDescription>Models &amp; Workers</CardDescription>
            <CardTitle>
              {activeModels.length} loaded · {installedModels.length} installed
            </CardTitle>
          </CardHeader>
          <CardContent className="text-muted-foreground">
            {workers.length} isolated workers · {leasesCount} leases ({leaseMode})
          </CardContent>
        </Card>

        <Card size="sm">
          <CardHeader>
            <CardDescription>Jobs &amp; Pipelines</CardDescription>
            <CardTitle>
              {runningJobs.length} active · {pipelineRuns.length} DAG runs
            </CardTitle>
          </CardHeader>
          <CardContent className="text-muted-foreground">
            {pipelines.length} saved/template pipelines · Disk free {hw?.disk_free_gb ?? 0} GB
          </CardContent>
        </Card>
      </div>

      {hw?.memory_pressure && hw.memory_pressure !== 'normal' && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
          System memory pressure is {hw.memory_pressure} ({hw.free_ram_mb} MB RAM free). Adaptive model fallback is active.
        </div>
      )}

      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <CpuIcon className="size-4" /> Active Capability Defaults
            </CardTitle>
            <CardDescription>Resolved model per audio capability</CardDescription>
          </CardHeader>
          <CardContent className="grid gap-2">
            {Object.entries(caps?.active_selections ?? {}).map(([cap, info]) => (
              <div
                key={cap}
                className="flex items-center justify-between rounded-md border border-border/60 px-2.5 py-1.5"
              >
                <div>
                  <span className="font-medium uppercase">{cap}</span>
                  <span className="ml-2 text-muted-foreground">{info.model_id}</span>
                </div>
                <div className="flex items-center gap-2">
                  <Badge variant="outline">{info.device ?? 'auto'}</Badge>
                  {activeModels.some((m) => m.model_id === info.model_id) && (
                    <Button size="sm" variant="ghost" onClick={() => void handleQuickUnload(info.model_id)}>
                      Unload
                    </Button>
                  )}
                </div>
              </div>
            ))}
            {Object.keys(caps?.active_selections ?? {}).length === 0 && (
              <p className="text-muted-foreground">No capability selections loaded yet.</p>
            )}
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <Volume2Icon className="size-4" /> Recent Generated Outputs
            </CardTitle>
            <CardDescription>Play or inspect recent completed artifacts</CardDescription>
          </CardHeader>
          <CardContent className="grid gap-2.5">
            {completedOutputs.map((job) => (
              <div key={job.job_id} className="rounded-md border border-border/60 p-2">
                <div className="mb-1 flex items-center justify-between">
                  <span className="font-medium">
                    {job.task_type} · {job.selected_model ?? 'auto'}
                  </span>
                  <Badge variant="secondary">{job.status}</Badge>
                </div>
                {(job.artifact_uris ?? []).slice(0, 1).map((uri) => (
                  <div key={uri} className="grid gap-1">
                    {/\.(wav|mp3|ogg|flac|m4a|m4b)$/i.test(uri) || uri.startsWith('artifact://') ? (
                      <audio controls preload="none" className="h-8 w-full" src={studioArtifactDownloadUrl(uri)} />
                    ) : null}
                    <a
                      href={studioArtifactDownloadUrl(uri)}
                      target="_blank"
                      rel="noreferrer"
                      className="text-[11px] text-primary underline"
                    >
                      Download {uri}
                    </a>
                  </div>
                ))}
              </div>
            ))}
            {completedOutputs.length === 0 && (
              <p className="text-muted-foreground">No completed audio artifacts yet.</p>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

export function ModelLibraryTab({
  caps,
  models,
  onStatus,
  onError,
  onRefresh,
}: StudioSharedProps) {
  const [query, setQuery] = useState('');
  const [priority, setPriority] = useState('balanced');
  const [recs, setRecs] = useState<Record<string, unknown> | null>(null);
  const [busyId, setBusyId] = useState('');

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return models;
    return models.filter(
      (m) =>
        m.model_id.toLowerCase().includes(q) ||
        m.label.toLowerCase().includes(q) ||
        m.role.toLowerCase().includes(q) ||
        (m.capabilities ?? []).some((c) => c.toLowerCase().includes(q)),
    );
  }, [models, query]);

  const loadRecs = async () => {
    try {
      const res = await fetchStudioRecommendations(priority);
      setRecs(res);
      onStatus(`Computed ${priority} recommendations for current hardware.`);
    } catch (err) {
      onError(describeError(err));
    }
  };

  const runAction = async (modelId: string, fn: () => Promise<unknown>, verb: string) => {
    setBusyId(modelId);
    onError('');
    try {
      await fn();
      onStatus(`${verb} succeeded for ${modelId}.`);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    } finally {
      setBusyId('');
    }
  };

  const recMap = (recs?.recommendations ?? {}) as Record<
    string,
    { recommended?: string | null; reason?: string; alternatives?: string[] }
  >;

  return (
    <div className="grid gap-4">
      <Card>
        <CardHeader>
          <CardTitle>Hardware-Adaptive Recommendations</CardTitle>
          <CardDescription>Explainable candidate selection across detected CPU, RAM, and GPU backends</CardDescription>
        </CardHeader>
        <CardContent className="grid gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Recommendation priority"
              value={priority}
              onChange={(e) => setPriority(e.target.value)}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs"
            >
              <option value="balanced">Balanced</option>
              <option value="speed">Fastest Response</option>
              <option value="quality">Highest Quality</option>
              <option value="low_memory">Low Memory</option>
            </select>
            <Button size="sm" onClick={() => void loadRecs()}>
              Analyze Hardware &amp; Recommend Models
            </Button>
          </div>
          {Object.keys(recMap).length > 0 && (
            <div className="grid gap-2 md:grid-cols-2">
              {Object.entries(recMap).map(([cap, entry]) => (
                <div key={cap} className="rounded-md border border-border/60 p-2 text-xs">
                  <div className="font-medium uppercase">{cap}</div>
                  <div>Recommended: {entry.recommended ?? 'None on this machine'}</div>
                  <div className="text-muted-foreground">{entry.reason}</div>
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle>Unified Model Catalogue ({filtered.length})</CardTitle>
              <CardDescription>Install, swap active capability default, unload, or remove weights</CardDescription>
            </div>
            <Input
              aria-label="Filter models"
              placeholder="Search models, capabilities, roles..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              className="w-64"
            />
          </div>
        </CardHeader>
        <CardContent className="grid gap-2">
          {filtered.map((m) => {
            const primaryCap = (m.capabilities?.[0] || m.role).toLowerCase();
            const isDefault = caps?.active_selections?.[primaryCap]?.model_id === m.model_id;
            return (
              <div
                key={m.model_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/60 p-2.5"
              >
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="font-medium">{m.label}</span>
                    <Badge variant={STATE_BADGE[m.state] ?? 'outline'}>{m.state}</Badge>
                    {isDefault && <Badge variant="default">Active Default</Badge>}
                    {m.quantization && <Badge variant="outline">{m.quantization}</Badge>}
                  </div>
                  <div className="text-[11px] text-muted-foreground">
                    ID: <code>{m.model_id}</code> · Role: {m.role} · VRAM ~{m.vram_est_mb} MB · RAM ~{m.ram_est_mb} MB ·{' '}
                    {m.license}
                  </div>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    size="sm"
                    variant="outline"
                    disabled={busyId === m.model_id}
                    onClick={() => void runAction(m.model_id, () => installStudioModel(m.model_id), 'Install')}
                  >
                    <DownloadIcon className="mr-1 size-3.5" /> Install
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    disabled={busyId === m.model_id}
                    onClick={() =>
                      void runAction(m.model_id, () => swapStudioCapabilityModel(primaryCap, m.model_id), 'Set active')
                    }
                  >
                    <CheckCircle2Icon className="mr-1 size-3.5" /> Set Default
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={busyId === m.model_id}
                    onClick={() => void runAction(m.model_id, () => unloadStudioModel(m.model_id), 'Unload')}
                  >
                    Unload
                  </Button>
                  <Button
                    size="sm"
                    variant="ghost"
                    disabled={busyId === m.model_id}
                    onClick={() => void runAction(m.model_id, () => uninstallStudioModel(m.model_id), 'Remove')}
                  >
                    <Trash2Icon className="size-3.5 text-destructive" />
                  </Button>
                </div>
              </div>
            );
          })}
        </CardContent>
      </Card>
    </div>
  );
}

export function HardwareRuntimeTab({
  hw,
  caps,
  inputs,
  outputs,
  workers,
  leasesCount,
  leaseMode,
  onStatus,
  onError,
  onRefresh,
}: StudioSharedProps) {
  const [selectedMic, setSelectedMic] = useState<string>('builtin_mic');
  const [selectedOut, setSelectedOut] = useState<string>('builtin_speakers');

  const runDeviceProbe = async (endpoint: string, body: Record<string, unknown>, label: string) => {
    onError('');
    onStatus(`Running ${label}...`);
    try {
      const res = await apiJson<Record<string, unknown>>(endpoint, {
        method: 'POST',
        body: JSON.stringify(body),
      });
      onStatus(`${label}: ${JSON.stringify(res).slice(0, 180)}`);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    }
  };

  return (
    <div className="grid gap-4">
      <div className="grid gap-4 lg:grid-cols-2">
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <CpuIcon className="size-4" /> Compute &amp; Execution Backends
            </CardTitle>
            <CardDescription>{hw?.hardware_profile_reason}</CardDescription>
          </CardHeader>
          <CardContent className="grid gap-2">
            <div>
              <strong>OS / CPU:</strong> {hw?.os} ({hw?.arch}) · {hw?.cpu_name || 'Host CPU'} ({hw?.physical_cores ?? 0}C /{' '}
              {hw?.cpu_count ?? 0}T)
            </div>
            <div>
              <strong>GPU:</strong> {hw?.gpu_name ?? 'None'} · Driver {hw?.driver_version || 'N/A'} · CUDA{' '}
              {hw?.cuda_version || 'N/A'} (SM {hw?.compute_capability || 'N/A'})
            </div>
            <div>
              <strong>VRAM:</strong> {hw?.free_vram_mb ?? 0} MB free / {hw?.total_vram_mb ?? 0} MB total
            </div>
            <div>
              <strong>RAM:</strong> {hw?.free_ram_mb ?? 0} MB free / {hw?.total_ram_mb ?? 0} MB total (budget{' '}
              {hw?.usable_ram_budget_mb ?? 0} MB)
            </div>
            <div>
              <strong>Storage:</strong> {hw?.models_storage_path || 'models'} · {hw?.models_disk_free_gb ?? hw?.disk_free_gb ?? 0} GB free
            </div>
            <div className="flex flex-wrap gap-1.5 pt-1">
              {Object.entries(caps?.runtime_backends ?? hw?.available_backends ?? {}).map(([backend, ok]) => (
                <Badge key={backend} variant={ok ? 'default' : 'outline'}>
                  {backend}: {ok ? 'ready' : 'unavailable'}
                </Badge>
              ))}
            </div>
          </CardContent>
        </Card>

        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <HardDriveIcon className="size-4" /> Resource Broker &amp; Workers
            </CardTitle>
            <CardDescription>
              Mode: {leaseMode} · Active Leases: {leasesCount} · Active Workers: {workers.length}
            </CardDescription>
          </CardHeader>
          <CardContent className="grid gap-2">
            {workers.map((w) => (
              <div key={w.worker_id} className="flex items-center justify-between rounded-md border border-border/60 p-2">
                <span>
                  {w.model_id} (PID {w.pid})
                </span>
                <Badge variant="outline">{w.device}</Badge>
              </div>
            ))}
            {workers.length === 0 && <p className="text-muted-foreground">No resident model worker processes active.</p>}
            {(hw?.compute_processes?.length ?? 0) > 0 && (
              <div className="pt-2">
                <div className="mb-1 font-medium">GPU Compute Processes</div>
                {hw?.compute_processes?.map((p) => (
                  <div key={p.pid} className="text-muted-foreground">
                    PID {p.pid}: {p.process_name} ({p.used_vram_mb} MB VRAM)
                  </div>
                ))}
              </div>
            )}
          </CardContent>
        </Card>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <MicIcon className="size-4" /> Physical Audio Devices &amp; Acoustic Diagnostics
          </CardTitle>
          <CardDescription>
            Test laptop microphone, speakers, WASAPI loopback, or full acoustic speaker-to-mic ASR roundtrip
          </CardDescription>
        </CardHeader>
        <CardContent className="grid gap-3">
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Input audio device"
              value={selectedMic}
              onChange={(e) => setSelectedMic(e.target.value)}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs"
            >
              <option value="builtin_mic">Auto Built-in Microphone</option>
              {inputs.map((d) => (
                <option key={d.index} value={String(d.index)}>
                  [{d.index}] {d.name} ({d.hostapi})
                </option>
              ))}
            </select>
            <select
              aria-label="Output audio device"
              value={selectedOut}
              onChange={(e) => setSelectedOut(e.target.value)}
              className="h-8 rounded-md border border-input bg-background px-2 text-xs"
            >
              <option value="builtin_speakers">Auto Built-in Speakers</option>
              {outputs.map((d) => (
                <option key={d.index} value={String(d.index)}>
                  [{d.index}] {d.name} ({d.hostapi})
                </option>
              ))}
            </select>
          </div>
          <div className="flex flex-wrap gap-2">
            <Button
              size="sm"
              variant="outline"
              onClick={() => void runDeviceProbe('/api/v1/devices/mic-test', { device: selectedMic, duration_s: 1.0 }, 'Mic Capture Test')}
            >
              Mic Capture Test
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => void runDeviceProbe('/api/v1/devices/playback-test', { device: selectedOut, duration_s: 0.4 }, 'Speaker Playback Test')}
            >
              Speaker Tone Test
            </Button>
            <Button
              size="sm"
              variant="outline"
              onClick={() => void runDeviceProbe('/api/v1/devices/loopback-test', {}, 'WASAPI Loopback Test')}
            >
              WASAPI Loopback Test
            </Button>
            <Button
              size="sm"
              onClick={() =>
                void runDeviceProbe(
                  '/api/v1/devices/acoustic-mic-test',
                  { input_device: selectedMic, output_device: selectedOut, gain: 0.5 },
                  'Acoustic Speaker-to-Mic ASR Test',
                )
              }
            >
              Acoustic Speaker-&gt;Mic ASR Test
            </Button>
          </div>
        </CardContent>
      </Card>
    </div>
  );
}

export function PipelineStudioTab({
  models,
  pipelines,
  pipelineRuns,
  onStatus,
  onError,
  onRefresh,
}: StudioSharedProps) {
  const [selectedId, setSelectedId] = useState<string>(pipelines[0]?.pipeline_id ?? '');
  const [draftName, setDraftName] = useState('Custom Audio Pipeline');
  const [stages, setStages] = useState<PipelineStageSpec[]>(
    pipelines[0]?.stages ?? [{ stage_id: 's1', stage_type: 'vad', depends_on: [] }],
  );
  const [plan, setPlan] = useState<ExecutionPlanInfo | null>(null);
  const [inputText, setInputText] = useState('Namaste from Jarvis Adaptive Pipeline Engine.');
  const [inputAudioUri, setInputAudioUri] = useState('');
  const [overrides, setOverrides] = useState<Record<string, string>>({});

  const activeSpec: PipelineSpec = useMemo(() => {
    const base = pipelines.find((p) => p.pipeline_id === selectedId);
    return {
      pipeline_id: selectedId || `custom_${Date.now()}`,
      name: base?.name || draftName,
      description: base?.description || 'Portable capability pipeline',
      version: '1.0',
      stages,
    };
  }, [selectedId, pipelines, draftName, stages]);

  const loadTemplate = (pid: string) => {
    setSelectedId(pid);
    const found = pipelines.find((p) => p.pipeline_id === pid);
    if (found) {
      setDraftName(found.name);
      setStages(found.stages.map((s) => ({ ...s })));
      setPlan(null);
      setOverrides({});
    }
  };

  const addStage = (stageType: string) => {
    const id = `stage_${stages.length + 1}`;
    const prev = stages.length > 0 ? [stages[stages.length - 1].stage_id] : [];
    setStages([...stages, { stage_id: id, stage_type: stageType, depends_on: prev }]);
  };

  const removeStage = (idx: number) => {
    const targetId = stages[idx].stage_id;
    setStages(
      stages
        .filter((_, i) => i !== idx)
        .map((s) => ({ ...s, depends_on: s.depends_on.filter((d) => d !== targetId) })),
    );
  };

  const runDryPlan = async () => {
    try {
      const p = await planStudioPipeline(activeSpec, overrides);
      setPlan(p);
      onStatus(`Execution plan computed: peak VRAM ~${p.peak_estimated_vram_mb} MB, ${p.stages.length} stages.`);
    } catch (err) {
      onError(describeError(err));
    }
  };

  const handleSave = async () => {
    try {
      const saved = await saveStudioPipeline({
        ...activeSpec,
        pipeline_id: selectedId && !pipelines.find((p) => p.pipeline_id === selectedId)?.is_template ? selectedId : `pipe_${Date.now()}`,
        is_template: false,
      });
      setSelectedId(saved.pipeline_id);
      onStatus(`Saved pipeline ${saved.name} (${saved.pipeline_id}).`);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    }
  };

  const handleExecute = async () => {
    try {
      const saved = await saveStudioPipeline({
        ...activeSpec,
        pipeline_id: activeSpec.pipeline_id || `run_pipe_${Date.now()}`,
      });
      const res = await executeStudioPipeline(
        saved.pipeline_id,
        { text: inputText, audio_uri: inputAudioUri || undefined },
        overrides,
      );
      onStatus(`Pipeline run ${res.run_id} finished with status: ${res.status}.`);
      await onRefresh();
    } catch (err) {
      onError(describeError(err));
    }
  };

  const flowNodes: Node[] = useMemo(
    () =>
      stages.map((s, idx) => ({
        id: s.stage_id,
        position: { x: 24 + (idx % 3) * 230, y: 24 + Math.floor(idx / 3) * 105 },
        data: { label: `${s.stage_id}: ${s.stage_type}${overrides[s.stage_id] ? ` (${overrides[s.stage_id]})` : ''}` },
      })),
    [stages, overrides],
  );

  const flowEdges: Edge[] = useMemo(
    () =>
      stages.flatMap((s) =>
        s.depends_on.map((dep) => ({
          id: `${dep}->${s.stage_id}`,
          source: dep,
          target: s.stage_id,
          markerEnd: { type: MarkerType.ArrowClosed },
        })),
      ),
    [stages],
  );

  return (
    <div className="grid gap-4">
      <Card>
        <CardHeader>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <CardTitle className="flex items-center gap-2">
                <LayersIcon className="size-4" /> Portable DAG Pipeline Studio
              </CardTitle>
              <CardDescription>Select prebuilt templates or compose, plan, save, and execute multi-stage pipelines</CardDescription>
            </div>
            <div className="flex flex-wrap gap-1.5">
              <select
                aria-label="Pipeline template selector"
                value={selectedId}
                onChange={(e) => loadTemplate(e.target.value)}
                className="h-8 rounded-md border border-input bg-background px-2 text-xs"
              >
                {pipelines.map((p) => (
                  <option key={p.pipeline_id} value={p.pipeline_id}>
                    {p.is_template ? '[Template] ' : ''}
                    {p.name}
                  </option>
                ))}
              </select>
              <Button size="sm" variant="outline" onClick={() => void runDryPlan()}>
                Inspect Plan
              </Button>
              <Button size="sm" variant="outline" onClick={() => void handleSave()}>
                Save Custom
              </Button>
              <Button size="sm" onClick={() => void handleExecute()}>
                <PlayIcon className="mr-1 size-3.5" /> Execute Pipeline
              </Button>
            </div>
          </div>
        </CardHeader>
        <CardContent className="grid gap-3">
          <div style={{ width: '100%', height: 220 }} className="overflow-hidden rounded-md border border-border/60 bg-background/50">
            <ReactFlow nodes={flowNodes} edges={flowEdges} fitView>
              <Background />
              <Controls />
            </ReactFlow>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Input
              aria-label="Pipeline input text"
              placeholder="Optional text input (for TTS / Audiobook)"
              value={inputText}
              onChange={(e) => setInputText(e.target.value)}
              className="min-w-56 flex-1"
            />
            <Input
              aria-label="Pipeline input audio URI"
              placeholder="Optional audio path or artifact:// URI"
              value={inputAudioUri}
              onChange={(e) => setInputAudioUri(e.target.value)}
              className="min-w-56 flex-1"
            />
            <Button size="sm" variant="outline" onClick={() => addStage('enhance')}>
              <PlusIcon className="mr-1 size-3.5" /> + Enhance
            </Button>
            <Button size="sm" variant="outline" onClick={() => addStage('asr')}>
              <PlusIcon className="mr-1 size-3.5" /> + ASR
            </Button>
            <Button size="sm" variant="outline" onClick={() => addStage('tts')}>
              <PlusIcon className="mr-1 size-3.5" /> + TTS
            </Button>
          </div>

          <div className="grid gap-1.5">
            {stages.map((s, idx) => (
              <div
                key={s.stage_id}
                className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/60 px-2.5 py-1.5"
              >
                <div>
                  <strong>{s.stage_id}</strong> ({s.stage_type}) · depends on: {s.depends_on.join(', ') || 'root'}
                </div>
                <div className="flex items-center gap-2">
                  <select
                    aria-label={`Model override for ${s.stage_id}`}
                    value={overrides[s.stage_id] ?? s.model_id ?? ''}
                    onChange={(e) => setOverrides({ ...overrides, [s.stage_id]: e.target.value })}
                    className="h-7 rounded-md border border-input bg-background px-1.5 text-[11px]"
                  >
                    <option value="">Auto-select by capability</option>
                    {models.map((m) => (
                      <option key={m.model_id} value={m.model_id}>
                        {m.model_id} ({m.state})
                      </option>
                    ))}
                  </select>
                  <Button size="sm" variant="ghost" onClick={() => removeStage(idx)}>
                    <Trash2Icon className="size-3.5" />
                  </Button>
                </div>
              </div>
            ))}
          </div>

          {plan && (
            <div className="rounded-md border border-border/60 bg-muted/30 p-2.5 text-xs">
              <div className="font-medium">
                Planned Profile: {plan.hardware_profile} ({plan.tier}) · Peak VRAM ~{plan.peak_estimated_vram_mb} MB · Peak
                RAM ~{plan.peak_estimated_ram_mb} MB
              </div>
              {plan.substitutions.map((sub) => (
                <div key={sub.stage_id} className="text-amber-300">
                  Substituted {sub.stage_id}: {sub.requested} -&gt; {sub.substituted} ({sub.reason})
                </div>
              ))}
              {plan.warnings.map((w, i) => (
                <div key={i} className="text-muted-foreground">
                  Warning: {w}
                </div>
              ))}
            </div>
          )}
        </CardContent>
      </Card>

      <Card>
        <CardHeader>
          <CardTitle>Pipeline Run History ({pipelineRuns.length})</CardTitle>
        </CardHeader>
        <CardContent className="grid gap-2">
          {pipelineRuns.map((r) => (
            <div key={r.run_id} className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-border/60 p-2">
              <div>
                <div className="font-medium">
                  {r.pipeline_id} · <code>{r.run_id}</code>
                </div>
                <div className="text-[11px] text-muted-foreground">
                  Stage: {r.current_stage ?? 'done'} {r.error_message ? `· Error: ${r.error_message}` : ''}
                </div>
              </div>
              <div className="flex items-center gap-2">
                <Badge variant={r.status === 'completed' ? 'default' : r.status === 'failed' ? 'destructive' : 'outline'}>
                  {r.status}
                </Badge>
                {r.status !== 'completed' && (
                  <Button
                    size="sm"
                    variant="outline"
                    onClick={() => void resumePipelineRun(r.run_id).then(onRefresh).catch((e) => onError(describeError(e)))}
                  >
                    <RefreshCwIcon className="mr-1 size-3.5" /> Resume
                  </Button>
                )}
              </div>
            </div>
          ))}
          {pipelineRuns.length === 0 && <p className="text-muted-foreground">No pipeline runs executed yet.</p>}
        </CardContent>
      </Card>
    </div>
  );
}
