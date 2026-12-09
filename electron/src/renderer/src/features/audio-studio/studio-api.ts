import { apiJson, apiPath } from '@/lib/api/client';

export interface StudioHardware {
  os?: string;
  arch?: string;
  cpu_name?: string;
  physical_cores?: number;
  cpu_count?: number;
  isa_flags?: string[];
  total_ram_mb?: number;
  free_ram_mb?: number;
  usable_ram_budget_mb?: number;
  memory_pressure?: string;
  disk_free_gb?: number;
  models_storage_path?: string;
  models_disk_free_gb?: number;
  models_disk_writable?: boolean;
  nvidia_gpu_found?: boolean;
  gpu_name?: string;
  gpu_vendor?: string;
  driver_version?: string;
  cuda_available?: boolean;
  cuda_version?: string;
  compute_capability?: string;
  total_vram_mb?: number;
  free_vram_mb?: number;
  gpus?: Array<{
    index: number;
    vendor: string;
    name: string;
    driver_version?: string;
    total_vram_mb: number;
    free_vram_mb: number;
  }>;
  available_backends?: Record<string, boolean>;
  audio_devices_count?: number;
  tier?: string;
  tier_policy?: string;
  core_policy_tier?: string;
  core_broker_online?: boolean;
  core_active_leases?: number;
  hardware_profile?: string;
  hardware_profile_reason?: string;
  compute_processes?: Array<{ pid: number; process_name: string; used_vram_mb: number }>;
}

export interface StudioModelItem {
  model_id: string;
  label: string;
  role: string;
  family?: string;
  variant?: string;
  state: string;
  min_tier: string;
  vram_est_mb: number;
  ram_est_mb: number;
  disk_mb?: number;
  quantization?: string;
  license: string;
  capabilities?: string[];
  staged_available?: boolean;
}

export interface StudioDeviceItem {
  index: number;
  name: string;
  hostapi: string;
  max_input_channels: number;
  max_output_channels: number;
  default_samplerate: number;
}

export interface StudioJobItem {
  job_id: string;
  task_type: string;
  status: string;
  stage?: string;
  progress?: number;
  selected_model?: string;
  error_message?: string;
  artifact_uris?: string[];
  created_utc?: string;
}

export interface PipelineStageSpec {
  stage_id: string;
  stage_type: string;
  depends_on: string[];
  model_id?: string;
  device?: string;
  execution_node?: string;
  parameters?: Record<string, unknown>;
}

export interface PipelineSpec {
  pipeline_id: string;
  name: string;
  description?: string;
  version?: string;
  is_template?: boolean;
  stages: PipelineStageSpec[];
}

export interface PlannedStageInfo {
  stage_id: string;
  stage_type: string;
  capability: string;
  selected_model: string;
  substituted: boolean;
  substitution_reason: string;
  selected_backend: string;
  selected_device: string;
  concurrency_policy: string;
  execution_node: string;
  estimated_vram_mb: number;
  estimated_ram_mb: number;
  estimated_duration_ms: number;
}

export interface ExecutionPlanInfo {
  pipeline_id: string;
  pipeline_name: string;
  tier: string;
  hardware_profile: string;
  stages: PlannedStageInfo[];
  peak_estimated_vram_mb: number;
  peak_estimated_ram_mb: number;
  total_estimated_duration_ms: number;
  warnings: string[];
  substitutions: Array<{ stage_id: string; requested: string; substituted: string; reason: string }>;
}

export interface PipelineRunInfo {
  run_id: string;
  pipeline_id: string;
  status: string;
  current_stage?: string;
  stage_states?: Record<string, { status: string; attempts?: number; elapsed_ms?: number; model_id?: string; error?: string }>;
  outputs?: Record<string, unknown>;
  logs?: Array<{ ts: string; stage_id: string; event: string; error?: string }>;
  error_message?: string;
  created_utc?: string;
}

export interface StudioCapabilitiesInfo {
  capabilities: string[];
  supported_backends: string[];
  runtime_backends: Record<string, boolean>;
  active_selections: Record<string, { model_id: string; device?: string; backend?: string; source?: string }>;
  configuration_profile: string;
}

export function studioArtifactDownloadUrl(uriOrId: string): string {
  const id = uriOrId.split('/').pop() || uriOrId;
  return apiPath(`/api/v1/artifacts/${encodeURIComponent(id)}/download`);
}

export async function fetchStudioHardware(): Promise<StudioHardware> {
  const res = await apiJson<{ ok: boolean; hardware: StudioHardware }>('/api/v1/hardware');
  return res.hardware ?? {};
}

export async function fetchStudioCapabilities(): Promise<StudioCapabilitiesInfo> {
  return await apiJson<StudioCapabilitiesInfo>('/api/v1/capabilities');
}

export async function fetchStudioModels(): Promise<StudioModelItem[]> {
  const res = await apiJson<{ models?: StudioModelItem[] }>('/api/v1/models');
  return res.models ?? [];
}

export async function fetchStudioRecommendations(priority = 'balanced'): Promise<Record<string, unknown>> {
  return await apiJson<Record<string, unknown>>(`/api/v1/models/recommend?priority=${encodeURIComponent(priority)}`);
}

export async function fetchStudioProfiles(): Promise<{ profile: string; available_profiles: string[] }> {
  return await apiJson<{ profile: string; available_profiles: string[] }>('/api/v1/profiles');
}

export async function selectStudioProfile(profile: string): Promise<Record<string, unknown>> {
  return await apiJson<Record<string, unknown>>('/api/v1/profiles/select', {
    method: 'POST',
    body: JSON.stringify({ profile }),
  });
}

export async function installStudioModel(modelId: string): Promise<Record<string, unknown>> {
  return await apiJson<Record<string, unknown>>(`/api/v1/models/${encodeURIComponent(modelId)}/install`, {
    method: 'POST',
    body: '{}',
  });
}

export async function unloadStudioModel(modelId: string): Promise<Record<string, unknown>> {
  return await apiJson<Record<string, unknown>>(`/api/v1/models/${encodeURIComponent(modelId)}/unload`, {
    method: 'POST',
    body: '{}',
  });
}

export async function uninstallStudioModel(modelId: string): Promise<Record<string, unknown>> {
  return await apiJson<Record<string, unknown>>(`/api/v1/models/${encodeURIComponent(modelId)}`, {
    method: 'DELETE',
  });
}

export async function swapStudioCapabilityModel(
  capability: string,
  modelId: string,
  device = 'auto',
): Promise<Record<string, unknown>> {
  return await apiJson<Record<string, unknown>>(`/api/v1/capabilities/${encodeURIComponent(capability)}/swap`, {
    method: 'POST',
    body: JSON.stringify({ capability, model_id: modelId, device, test_load: false }),
  });
}

export async function fetchStudioLeasesSafe(): Promise<{ coreOnline: boolean; leases: unknown[]; mode: string }> {
  try {
    const res = await apiJson<{ leases?: unknown[]; standalone_mode?: boolean }>('/api/v1/resources/leases');
    return {
      coreOnline: !res.standalone_mode,
      leases: res.leases ?? [],
      mode: res.standalone_mode ? 'standalone' : 'jarvis_core',
    };
  } catch {
    return { coreOnline: false, leases: [], mode: 'standalone' };
  }
}

export async function fetchStudioWorkersSafe(): Promise<Array<{ worker_id: string; model_id: string; pid: number; device: string }>> {
  try {
    const res = await apiJson<{ workers?: Array<{ worker_id: string; model_id: string; pid: number; device: string }> }>('/api/v1/workers');
    return res.workers ?? [];
  } catch {
    return [];
  }
}

export async function fetchStudioDevices(): Promise<{
  inputs: StudioDeviceItem[];
  outputs: StudioDeviceItem[];
  builtin_mic?: StudioDeviceItem | null;
  builtin_speakers?: StudioDeviceItem | null;
}> {
  return await apiJson('/api/v1/devices');
}

export async function fetchStudioJobs(): Promise<StudioJobItem[]> {
  const res = await apiJson<{ jobs?: StudioJobItem[] }>('/api/v1/jobs?limit=30');
  return res.jobs ?? [];
}

export async function cancelStudioJob(jobId: string): Promise<Record<string, unknown>> {
  return await apiJson(`/api/v1/jobs/${encodeURIComponent(jobId)}/cancel`, { method: 'POST', body: '{}' });
}

export async function submitStudioJob(
  taskType: string,
  input: Record<string, unknown>,
  parameters: Record<string, unknown> = {},
): Promise<Record<string, unknown>> {
  return await apiJson('/api/v1/jobs', {
    method: 'POST',
    body: JSON.stringify({ task_type: taskType, input, parameters }),
  });
}

export async function fetchStudioPipelines(): Promise<PipelineSpec[]> {
  const res = await apiJson<{ pipelines?: PipelineSpec[] }>('/api/v1/pipelines');
  return res.pipelines ?? [];
}

export async function fetchStageContracts(): Promise<Record<string, { required_capability: string; deterministic: boolean }>> {
  const res = await apiJson<{ contracts?: Record<string, { required_capability: string; deterministic: boolean }> }>(
    '/api/v1/pipelines/stages/contracts',
  );
  return res.contracts ?? {};
}

export async function saveStudioPipeline(spec: PipelineSpec): Promise<PipelineSpec> {
  const res = await apiJson<{ pipeline: PipelineSpec }>('/api/v1/pipelines', {
    method: 'POST',
    body: JSON.stringify(spec),
  });
  return res.pipeline;
}

export async function planStudioPipeline(
  pipelineIdOrSpec: string | PipelineSpec,
  modelOverrides: Record<string, string> = {},
): Promise<ExecutionPlanInfo> {
  const body =
    typeof pipelineIdOrSpec === 'string'
      ? { pipeline_id: pipelineIdOrSpec, model_overrides: modelOverrides }
      : { pipeline_spec: pipelineIdOrSpec, model_overrides: modelOverrides };
  const res = await apiJson<{ plan: ExecutionPlanInfo }>('/api/v1/pipelines/plan', {
    method: 'POST',
    body: JSON.stringify(body),
  });
  return res.plan;
}

export async function executeStudioPipeline(
  pipelineId: string,
  inputs: Record<string, unknown>,
  modelOverrides: Record<string, string> = {},
): Promise<PipelineRunInfo> {
  return await apiJson<PipelineRunInfo>(`/api/v1/pipelines/${encodeURIComponent(pipelineId)}/execute`, {
    method: 'POST',
    body: JSON.stringify({ inputs, model_overrides: modelOverrides }),
  });
}

export async function fetchPipelineRuns(): Promise<PipelineRunInfo[]> {
  const res = await apiJson<{ runs?: PipelineRunInfo[] }>('/api/v1/pipelines/runs?limit=20');
  return res.runs ?? [];
}

export async function resumePipelineRun(runId: string): Promise<PipelineRunInfo> {
  return await apiJson<PipelineRunInfo>(`/api/v1/pipelines/runs/${encodeURIComponent(runId)}/resume`, {
    method: 'POST',
    body: '{}',
  });
}

export async function uploadStudioAudio(file: File): Promise<{ artifact_id: string; uri: string }> {
  const form = new FormData();
  form.append('file', file);
  const data = await apiJson<{ artifact: { artifact_id: string; uri: string } }>(
    '/api/v1/artifacts/upload?kind=uploaded_audio',
    { method: 'POST', body: form },
  );
  return data.artifact;
}

export async function fetchDistributedNodesSafe(): Promise<Array<{ node_id: string; name: string; status: string; gpu_vram_mb?: number }>> {
  try {
    const res = await apiJson<{ nodes?: Array<{ node_id: string; name: string; status: string; gpu_vram_mb?: number }> }>(
      '/api/v1/nodes',
    );
    return res.nodes ?? [];
  } catch {
    return [];
  }
}
