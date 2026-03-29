'use client';
import React, { useState } from 'react';
import { Card, Button, Skeleton } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';
import { MonteCarloChart } from '@/components/charts/MonteCarloChart';
import { AgentTimeline } from '@/components/charts/AgentTimeline';
import { useMonteCarloSimulation, useAgentSimulation } from '@/hooks/useSimulation';
import { FlaskConical, Users, AlertCircle } from 'lucide-react';
import type { SellingTimelinePoint } from '@/types';

interface Props {
  ipoId: string;
}

export function SimulationPanel({ ipoId }: Props) {
  const [activeTab, setActiveTab] = useState<'montecarlo' | 'agents'>('montecarlo');
  const [numSims, setNumSims] = useState(1000);
  const [numAgents, setNumAgents] = useState(100);
  const [mcResult, setMcResult] = useState<{ percentiles: Record<string, number>; summary: Record<string, unknown> } | null>(null);
  const [agentResult, setAgentResult] = useState<SellingTimelinePoint[] | null>(null);

  const mc = useMonteCarloSimulation();
  const agent = useAgentSimulation();

  const handleRunMC = async () => {
    const res = await mc.mutateAsync({ ipo_id: ipoId, num_simulations: numSims });
    if (res.percentiles && res.summary) {
      setMcResult({ percentiles: res.percentiles as Record<string, number>, summary: res.summary as Record<string, unknown> });
    }
  };

  const handleRunAgents = async () => {
    const res = await agent.mutateAsync({ ipo_id: ipoId, num_agents: numAgents });
    if (res.selling_timeline) {
      setAgentResult(res.selling_timeline as SellingTimelinePoint[]);
    }
  };

  const tabs = [
    { id: 'montecarlo' as const, label: 'Monte Carlo', icon: FlaskConical },
    { id: 'agents' as const, label: 'Agent Sim', icon: Users },
  ];

  return (
    <Card>
      <SectionHeader
        title="Simulation Engine"
        subtitle="Run probabilistic models to estimate supply shock scenarios"
      />

      {/* Tabs */}
      <div className="mb-6 flex gap-1 rounded-lg bg-surface-0 p-1">
        {tabs.map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            onClick={() => setActiveTab(id)}
            className={`flex flex-1 items-center justify-center gap-2 rounded-md py-2 text-sm font-medium transition-all ${
              activeTab === id
                ? 'bg-surface-2 text-ink shadow-sm'
                : 'text-ink-dim hover:text-ink'
            }`}
          >
            <Icon size={14} />
            {label}
          </button>
        ))}
      </div>

      {/* Monte Carlo controls */}
      {activeTab === 'montecarlo' && (
        <div className="space-y-4">
          <div className="flex items-center gap-4">
            <div className="flex-1">
              <label className="mb-1.5 block text-xs uppercase tracking-widest text-ink-dim">Simulations</label>
              <select
                value={numSims}
                onChange={(e) => setNumSims(Number(e.target.value))}
                className="w-full rounded border border-border bg-surface-2 px-3 py-2 text-sm text-ink focus:border-azure focus:outline-none"
              >
                <option value={100}>100 (Fast)</option>
                <option value={1000}>1,000 (Standard)</option>
                <option value={5000}>5,000 (Detailed)</option>
                <option value={10000}>10,000 (High precision)</option>
              </select>
            </div>
            <div className="pt-5">
              <Button variant="primary" onClick={handleRunMC} loading={mc.isPending}>
                <FlaskConical size={14} />
                Run Simulation
              </Button>
            </div>
          </div>

          {mc.isPending && (
            <div className="space-y-2">
              <Skeleton className="h-6 w-full" />
              <Skeleton className="h-48 w-full" />
            </div>
          )}
          {mc.isError && (
            <div className="flex items-center gap-2 rounded-lg border border-risk-high/20 bg-red-950/20 p-4 text-sm text-risk-high">
              <AlertCircle size={14} />
              {mc.error?.message || 'Simulation failed'}
            </div>
          )}
          {mcResult && !mc.isPending && (
            <MonteCarloChart percentiles={mcResult.percentiles} summary={mcResult.summary} />
          )}
          {!mcResult && !mc.isPending && (
            <div className="flex h-48 items-center justify-center rounded-lg border border-dashed border-border text-sm text-ink-dim">
              Configure and run simulation to see results
            </div>
          )}
        </div>
      )}

      {/* Agent Sim controls */}
      {activeTab === 'agents' && (
        <div className="space-y-4">
          <div className="flex items-center gap-4">
            <div className="flex-1">
              <label className="mb-1.5 block text-xs uppercase tracking-widest text-ink-dim">Agent Count</label>
              <select
                value={numAgents}
                onChange={(e) => setNumAgents(Number(e.target.value))}
                className="w-full rounded border border-border bg-surface-2 px-3 py-2 text-sm text-ink focus:border-azure focus:outline-none"
              >
                <option value={50}>50 agents</option>
                <option value={100}>100 agents</option>
                <option value={500}>500 agents</option>
                <option value={1000}>1,000 agents</option>
              </select>
            </div>
            <div className="pt-5">
              <Button variant="primary" onClick={handleRunAgents} loading={agent.isPending}>
                <Users size={14} />
                Run Agents
              </Button>
            </div>
          </div>

          {agent.isPending && <Skeleton className="h-48 w-full" />}
          {agent.isError && (
            <div className="flex items-center gap-2 rounded-lg border border-risk-high/20 bg-red-950/20 p-4 text-sm text-risk-high">
              <AlertCircle size={14} />
              {agent.error?.message || 'Simulation failed'}
            </div>
          )}
          {agentResult && !agent.isPending && <AgentTimeline data={agentResult} />}
          {!agentResult && !agent.isPending && (
            <div className="flex h-48 items-center justify-center rounded-lg border border-dashed border-border text-sm text-ink-dim">
              Configure and run agent simulation to see timeline
            </div>
          )}
        </div>
      )}
    </Card>
  );
}
