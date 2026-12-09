import { useCallback, useEffect, useState } from 'react';
import { RefreshCwIcon } from 'lucide-react';
import { WorkspaceHeader } from '@/components/app-shell/workspace-header';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs';
import { describeError } from '@/lib/api/client';
import {
  type PipelineRunInfo,
  type PipelineSpec,
  type StudioCapabilitiesInfo,
  type StudioDeviceItem,
  type StudioHardware,
  type StudioJobItem,
  type StudioModelItem,
  fetchDistributedNodesSafe,
  fetchPipelineRuns,
  fetchStudioCapabilities,
  fetchStudioDevices,
  fetchStudioHardware,
  fetchStudioJobs,
  fetchStudioLeasesSafe,
  fetchStudioModels,
  fetchStudioPipelines,
  fetchStudioWorkersSafe,
} from './studio-api';
import {
  DashboardTab,
  HardwareRuntimeTab,
  ModelLibraryTab,
  PipelineStudioTab,
  type StudioSharedProps,
} from './studio-tabs-core';
import {
  AudioToolsTab,
  JobManagerTab,
  NodeManagerTab,
  type NodeCapEntry,
  SettingsTab,
  WorkspaceTab,
} from './studio-tabs-ops';

export function AudioStudioPage() {
  const [tab, setTab] = useState('dashboard');
  const [hw, setHw] = useState<StudioHardware | null>(null);
  const [caps, setCaps] = useState<StudioCapabilitiesInfo | null>(null);
  const [models, setModels] = useState<StudioModelItem[]>([]);
  const [inputs, setInputs] = useState<StudioDeviceItem[]>([]);
  const [outputs, setOutputs] = useState<StudioDeviceItem[]>([]);
  const [jobs, setJobs] = useState<StudioJobItem[]>([]);
  const [pipelines, setPipelines] = useState<PipelineSpec[]>([]);
  const [pipelineRuns, setPipelineRuns] = useState<PipelineRunInfo[]>([]);
  const [leasesCount, setLeasesCount] = useState(0);
  const [leaseMode, setLeaseMode] = useState('standalone');
  const [workers, setWorkers] = useState<Array<{ worker_id: string; model_id: string; pid: number; device: string }>>([]);
  const [nodes, setNodes] = useState<NodeCapEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [statusMsg, setStatusMsg] = useState('');
  const [errMsg, setErrMsg] = useState('');

  const refreshAll = useCallback(async () => {
    setLoading(true);
    setErrMsg('');
    try {
      const [hwRes, capRes, modRes, devRes, jobRes, pipeRes, runRes, leaseRes, workRes, nodeRes] = await Promise.all([
        fetchStudioHardware(),
        fetchStudioCapabilities(),
        fetchStudioModels(),
        fetchStudioDevices(),
        fetchStudioJobs(),
        fetchStudioPipelines(),
        fetchPipelineRuns(),
        fetchStudioLeasesSafe(),
        fetchStudioWorkersSafe(),
        fetchDistributedNodesSafe(),
      ]);
      setHw(hwRes);
      setCaps(capRes);
      setModels(modRes);
      setInputs(devRes.inputs ?? []);
      setOutputs(devRes.outputs ?? []);
      setJobs(jobRes);
      setPipelines(pipeRes);
      setPipelineRuns(runRes);
      setLeasesCount(leaseRes.leases.length);
      setLeaseMode(leaseRes.mode);
      setWorkers(workRes);
      setNodes(nodeRes);
    } catch (err) {
      setErrMsg(describeError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  const shared: StudioSharedProps = {
    hw,
    caps,
    models,
    jobs,
    pipelines,
    pipelineRuns,
    inputs,
    outputs,
    leasesCount,
    leaseMode,
    workers,
    onStatus: setStatusMsg,
    onError: setErrMsg,
    onRefresh: refreshAll,
  };

  return (
    <div className="flex h-full min-h-0 flex-col">
      <WorkspaceHeader>
        <h1>Adaptive Local AI Audio Studio</h1>
        <Badge variant="outline">{hw?.hardware_profile ?? 'Detecting'}</Badge>
        <Badge variant={hw?.core_broker_online ? 'default' : 'secondary'}>
          {hw?.core_broker_online ? `Core ${hw?.tier_policy ?? hw?.tier ?? 'T1'}` : 'Standalone Mode'}
        </Badge>
        <Button size="sm" variant="outline" className="ms-auto" onClick={() => void refreshAll()} disabled={loading}>
          <RefreshCwIcon className="mr-1.5 size-3.5" />
          {loading ? 'Refreshing...' : 'Refresh'}
        </Button>
      </WorkspaceHeader>

      <div className="flex-1 overflow-y-auto p-5">
        {errMsg && (
          <div className="mb-3 rounded-lg border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs text-destructive">
            {errMsg}
          </div>
        )}
        {statusMsg && (
          <div className="mb-3 rounded-lg border border-border bg-muted/40 px-3 py-2 text-xs text-foreground">
            {statusMsg}
          </div>
        )}

        <Tabs value={tab} onValueChange={(v) => setTab(String(v))}>
          <TabsList className="mb-4 flex flex-wrap gap-1">
            <TabsTrigger value="dashboard">Dashboard</TabsTrigger>
            <TabsTrigger value="models">Model Library</TabsTrigger>
            <TabsTrigger value="hardware">Hardware &amp; Runtime</TabsTrigger>
            <TabsTrigger value="pipelines">Pipeline Studio</TabsTrigger>
            <TabsTrigger value="workspace">Workspace</TabsTrigger>
            <TabsTrigger value="jobs">Job Manager</TabsTrigger>
            <TabsTrigger value="tools">Audio Tools</TabsTrigger>
            <TabsTrigger value="nodes">Node Manager</TabsTrigger>
            <TabsTrigger value="settings">Settings</TabsTrigger>
          </TabsList>

          <TabsContent value="dashboard">
            <DashboardTab {...shared} />
          </TabsContent>
          <TabsContent value="models">
            <ModelLibraryTab {...shared} />
          </TabsContent>
          <TabsContent value="hardware">
            <HardwareRuntimeTab {...shared} />
          </TabsContent>
          <TabsContent value="pipelines">
            <PipelineStudioTab {...shared} />
          </TabsContent>
          <TabsContent value="workspace">
            <WorkspaceTab {...shared} />
          </TabsContent>
          <TabsContent value="jobs">
            <JobManagerTab {...shared} />
          </TabsContent>
          <TabsContent value="tools">
            <AudioToolsTab {...shared} />
          </TabsContent>
          <TabsContent value="nodes">
            <NodeManagerTab {...shared} nodes={nodes} />
          </TabsContent>
          <TabsContent value="settings">
            <SettingsTab {...shared} />
          </TabsContent>
        </Tabs>
      </div>
    </div>
  );
}
