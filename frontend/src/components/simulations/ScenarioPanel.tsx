'use client';
import React, { useState } from 'react';
import { Card, Button } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';
import { useRunScenario } from '@/hooks/useSimulation';
import { GitBranch, AlertCircle, TrendingUp, TrendingDown } from 'lucide-react';

interface Props {
  ipoId: string;
  baseHpi?: number;
  baseFragility?: number;
  baseContagion?: number;
}

export function ScenarioPanel({ ipoId, baseHpi = 71.2, baseFragility = 63.4, baseContagion = 44.1 }: Props) {
  const [scenarioType, setScenarioType] = useState('holder_exit');
  const [exitPct, setExitPct] = useState(50);
  const [holderName, setHolderName] = useState('');
  const runScenario = useRunScenario();

  const handleRun = () => {
    runScenario.mutate({
      ipo_id: ipoId,
      name: `${scenarioType} scenario`,
      scenario_type: scenarioType,
      parameters: {
        exit_pct: exitPct,
        holder_name: holderName || undefined,
      },
    });
  };

  const result = runScenario.data?.result_metrics;

  const DeltaRow = ({ label, base, updated, delta }: { label: string; base: number; updated: number; delta: number }) => (
    <div className="flex items-center justify-between rounded border border-border bg-surface-2 px-4 py-3">
      <span className="text-sm text-ink-dim">{label}</span>
      <div className="flex items-center gap-3">
        <span className="font-mono text-sm text-ink-dim">{base.toFixed(1)}</span>
        <span className="text-ink-muted">→</span>
        <span className="font-mono text-sm font-semibold text-ink">{updated.toFixed(1)}</span>
        <span className={`flex items-center gap-1 font-mono text-xs ${delta > 0 ? 'text-risk-high' : 'text-risk-low'}`}>
          {delta > 0 ? <TrendingUp size={12} /> : <TrendingDown size={12} />}
          {delta > 0 ? '+' : ''}{delta.toFixed(1)}
        </span>
      </div>
    </div>
  );

  return (
    <Card>
      <SectionHeader
        title="Scenario Explorer"
        subtitle="Model what-if situations and see updated risk metrics"
      />

      <div className="space-y-4">
        {/* Scenario type */}
        <div>
          <label className="mb-1.5 block text-xs uppercase tracking-widest text-ink-dim">Scenario Type</label>
          <div className="grid grid-cols-2 gap-2">
            {[
              { value: 'holder_exit', label: 'Holder Exit', desc: 'Simulate major holder selling' },
              { value: 'lockup_expiry', label: 'Lock-up Expiry', desc: 'Simulate lock-up expiration pressure' },
            ].map((s) => (
              <button
                key={s.value}
                onClick={() => setScenarioType(s.value)}
                className={`rounded-lg border p-3 text-left transition-all ${
                  scenarioType === s.value
                    ? 'border-azure bg-azure-subtle text-azure'
                    : 'border-border bg-surface-2 text-ink-dim hover:border-border-bright'
                }`}
              >
                <div className="text-sm font-medium">{s.label}</div>
                <div className="text-xs opacity-70">{s.desc}</div>
              </button>
            ))}
          </div>
        </div>

        {/* Parameters */}
        {scenarioType === 'holder_exit' && (
          <div className="grid grid-cols-2 gap-4">
            <div>
              <label className="mb-1.5 block text-xs uppercase tracking-widest text-ink-dim">
                Exit % of Position
              </label>
              <div className="flex items-center gap-3">
                <input
                  type="range"
                  min={10}
                  max={100}
                  step={5}
                  value={exitPct}
                  onChange={(e) => setExitPct(Number(e.target.value))}
                  className="flex-1 accent-azure"
                />
                <span className="w-12 text-right font-mono text-sm text-azure">{exitPct}%</span>
              </div>
            </div>
            <div>
              <label className="mb-1.5 block text-xs uppercase tracking-widest text-ink-dim">
                Holder (optional)
              </label>
              <input
                type="text"
                placeholder="e.g. Tiger Global"
                value={holderName}
                onChange={(e) => setHolderName(e.target.value)}
                className="w-full rounded border border-border bg-surface-2 px-3 py-2 text-sm text-ink placeholder-ink-muted focus:border-azure focus:outline-none"
              />
            </div>
          </div>
        )}

        <Button variant="primary" onClick={handleRun} loading={runScenario.isPending} className="w-full justify-center">
          <GitBranch size={14} />
          Run Scenario
        </Button>

        {/* Results */}
        {runScenario.isError && (
          <div className="flex items-center gap-2 rounded-lg border border-risk-high/20 bg-red-950/20 p-3 text-sm text-risk-high">
            <AlertCircle size={14} />
            {runScenario.error?.message || 'Scenario failed'}
          </div>
        )}

        {result && (
          <div className="space-y-3">
            <p className="text-xs uppercase tracking-widest text-ink-dim">Impact vs Baseline</p>
            <DeltaRow
              label="Holder Pressure Index"
              base={baseHpi}
              updated={result.hpi}
              delta={result.delta_metrics?.hpi_delta ?? result.hpi - baseHpi}
            />
            <DeltaRow
              label="Fragility Index"
              base={baseFragility}
              updated={result.fragility_index}
              delta={result.delta_metrics?.fragility_delta ?? result.fragility_index - baseFragility}
            />
            <DeltaRow
              label="Contagion Risk"
              base={baseContagion}
              updated={result.contagion_risk}
              delta={result.delta_metrics?.contagion_delta ?? result.contagion_risk - baseContagion}
            />
            {result.narrative && (
              <div className="rounded-lg border border-border bg-surface-0 p-4">
                <p className="text-xs leading-relaxed text-ink-dim italic">{result.narrative}</p>
              </div>
            )}
          </div>
        )}
      </div>
    </Card>
  );
}
