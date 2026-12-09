import type { ReactNode } from 'react';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

const apiCalls: Array<{ path: string; init?: RequestInit }> = [];

vi.mock('react-i18next', () => ({
  useTranslation: () => ({ t: (k: string) => k }),
}));

vi.mock('@/components/app-shell/workspace-header', () => ({
  WorkspaceHeader: ({ children }: { children: ReactNode }) => <header data-testid="ws-hdr">{children}</header>,
}));

vi.mock('@xyflow/react', () => ({
  ReactFlow: ({ nodes }: { nodes: Array<{ id: string }> }) => (
    <div data-testid="react-flow-mock">{nodes.length} pipeline nodes</div>
  ),
  Background: () => null,
  Controls: () => null,
  MarkerType: { ArrowClosed: 'arrowclosed' },
}));

vi.mock('@/lib/api/client', () => ({
  API_BASE: '/api',
  CSRF_HEADER_NAME: 'X-CSRF-Token',
  getAdminSession: () => null,
  apiPath: (p: string) => `/api${p}`,
  describeError: (e: unknown) => (e instanceof Error ? e.message : String(e)),
  apiJson: async (path: string, init?: RequestInit) => {
    apiCalls.push({ path, init });
    if (path === '/api/v1/hardware') {
      return {
        ok: true,
        hardware: {
          hardware_profile: 'Mid',
          hardware_profile_reason: '6 GB RTX GPU detected',
          core_broker_online: false,
          gpu_name: 'NVIDIA RTX 4050 Laptop GPU',
          total_vram_mb: 6141,
          free_vram_mb: 5200,
          total_ram_mb: 16000,
          free_ram_mb: 4800,
          memory_pressure: 'normal',
          disk_free_gb: 82,
        },
      };
    }
    if (path === '/api/v1/capabilities') {
      return {
        capabilities: ['asr', 'tts'],
        supported_backends: ['cuda', 'cpu'],
        runtime_backends: { cuda: true, cpu: true, onnx_cpu: true },
        active_selections: { asr: { model_id: 'qwen3_asr_0_6b_int8', device: 'cuda' } },
        configuration_profile: 'balanced',
      };
    }
    if (path === '/api/v1/models') {
      return {
        models: [
          {
            model_id: 'qwen3_asr_0_6b_int8',
            label: 'Qwen3-ASR 0.6B INT8',
            role: 'asr',
            state: 'INSTALLED',
            min_tier: 'T1',
            vram_est_mb: 900,
            ram_est_mb: 1200,
            license: 'Apache-2.0',
            capabilities: ['asr'],
          },
        ],
      };
    }
    if (path === '/api/v1/devices') return { inputs: [], outputs: [] };
    if (path === '/api/v1/jobs?limit=30') return { jobs: [] };
    if (path === '/api/v1/pipelines') {
      return {
        pipelines: [
          {
            pipeline_id: 'tpl_transcribe',
            name: 'Audio Transcription',
            is_template: true,
            stages: [{ stage_id: 'asr', stage_type: 'asr', depends_on: [] }],
          },
        ],
      };
    }
    if (path.startsWith('/api/v1/pipelines/runs')) return { runs: [] };
    if (path === '/api/v1/resources/leases') return { standalone_mode: true, leases: [] };
    if (path === '/api/v1/workers') return { workers: [] };
    if (path === '/api/v1/nodes') return { nodes: [] };
    if (path.startsWith('/api/v1/models/recommend')) {
      return {
        recommendations: {
          asr: { recommended: 'qwen3_asr_0_6b_int8', reason: 'Fits mid-tier hardware' },
        },
      };
    }
    return { ok: true };
  },
}));

import { AudioStudioPage } from './audio-studio-page';

afterEach(() => {
  cleanup();
  apiCalls.length = 0;
});

describe('AudioStudioPage', () => {
  it('renders all 9 product sections and calls /api/v1 endpoints without prefix bugs', async () => {
    render(<AudioStudioPage />);
    await waitFor(() => {
      expect(screen.getByText('Adaptive Local AI Audio Studio')).toBeInTheDocument();
    });
    expect(screen.getByText('Standalone Mode')).toBeInTheDocument();
    expect(screen.getByText('qwen3_asr_0_6b_int8')).toBeInTheDocument();

    for (const label of [
      'Dashboard',
      'Model Library',
      'Hardware & Runtime',
      'Pipeline Studio',
      'Workspace',
      'Job Manager',
      'Audio Tools',
      'Node Manager',
      'Settings',
    ]) {
      expect(screen.getByRole('tab', { name: label })).toBeInTheDocument();
    }

    fireEvent.click(screen.getByRole('tab', { name: 'Model Library' }));
    await waitFor(() => {
      expect(screen.getByText('Qwen3-ASR 0.6B INT8')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('tab', { name: 'Pipeline Studio' }));
    await waitFor(() => {
      expect(screen.getByTestId('react-flow-mock')).toBeInTheDocument();
    });

    expect(apiCalls.some((c) => c.path === '/api/v1/hardware')).toBe(true);
    expect(apiCalls.some((c) => c.path === '/api/v1/capabilities')).toBe(true);
    expect(apiCalls.some((c) => c.path.startsWith('/v1/'))).toBe(false);
  });
});

