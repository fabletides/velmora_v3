'use client';
import React, { useState } from 'react';
import { Topbar } from '@/components/layout/Topbar';
import { SimulationPanel } from '@/components/simulations/SimulationPanel';
import { ScenarioPanel } from '@/components/simulations/ScenarioPanel';
import { Card } from '@/components/ui';
import { useIPOs } from '@/hooks/useAnalytics';
import { ChevronDown, FlaskConical } from 'lucide-react';

export default function SimulationsPage() {
  const { data: ipos = [] } = useIPOs();
  const [selectedId, setSelectedId] = useState('');
  const activeId = selectedId || ipos[0]?.id || '';

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Topbar
        title="Simulation Engine"
        subtitle="Monte Carlo and agent-based supply shock modeling"
      />

      <div className="flex-1 overflow-y-auto p-6 space-y-6">

        {/* Selector */}
        <Card className="flex items-center gap-4 py-3">
          <FlaskConical size={16} className="text-azure" />
          <span className="text-xs uppercase tracking-widest text-ink-dim">Simulate:</span>
          <div className="relative max-w-xs flex-1">
            <select
              value={activeId}
              onChange={(e) => setSelectedId(e.target.value)}
              className="w-full appearance-none rounded border border-border bg-surface-2 px-3 py-2 pr-8 text-sm text-ink focus:border-azure focus:outline-none"
            >
              {ipos.map((ipo) => (
                <option key={ipo.id} value={ipo.id}>
                  {ipo.ticker} — {ipo.company_name}
                </option>
              ))}
              {ipos.length === 0 && <option value="">No IPOs available</option>}
            </select>
            <ChevronDown size={14} className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-ink-dim" />
          </div>
        </Card>

        {/* Info cards */}
        <div className="grid grid-cols-3 gap-4">
          {[
            { title: 'Monte Carlo', desc: 'Runs N probabilistic simulations to estimate the distribution of price impact under selling pressure. Outputs percentile bands and tail risk.', color: 'text-azure' },
            { title: 'Agent Simulation', desc: 'Models each institutional holder as an autonomous agent with sell decision rules. Returns a day-by-day selling timeline.', color: 'text-accent' },
            { title: 'Scenario Explorer', desc: 'What-if analysis: model specific holder exits or lock-up expirations and see the updated HPI, fragility, and contagion impact.', color: 'text-risk-mid' },
          ].map(({ title, desc, color }) => (
            <Card key={title} className="py-4">
              <p className={`mb-2 text-sm font-semibold ${color}`}>{title}</p>
              <p className="text-xs leading-relaxed text-ink-dim">{desc}</p>
            </Card>
          ))}
        </div>

        {activeId ? (
          <div className="grid grid-cols-2 gap-6">
            <SimulationPanel ipoId={activeId} />
            <ScenarioPanel ipoId={activeId} />
          </div>
        ) : (
          <div className="flex h-64 items-center justify-center rounded-lg border border-dashed border-border text-sm text-ink-dim">
            Add an IPO to begin simulations
          </div>
        )}
      </div>
    </div>
  );
}
