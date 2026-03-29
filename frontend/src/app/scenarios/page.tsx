'use client';
import React, { useState } from 'react';
import { Topbar } from '@/components/layout/Topbar';
import { ScenarioPanel } from '@/components/simulations/ScenarioPanel';
import { Card, Badge } from '@/components/ui';
import { useIPOs } from '@/hooks/useAnalytics';
import { ChevronDown, GitBranch, Clock, TrendingUp } from 'lucide-react';

const SCENARIO_TYPES = [
  {
    id: 'holder_exit',
    label: 'Holder Exit',
    description: 'Simulate a major institutional holder partially or fully exiting their position.',
    impact: 'High',
    color: 'text-risk-high',
    badgeVariant: 'danger' as const,
  },
  {
    id: 'lockup_expiry',
    label: 'Lock-up Expiry',
    description: 'Model the selling pressure wave when lock-up periods expire for insiders and early investors.',
    impact: 'Critical',
    color: 'text-risk-critical',
    badgeVariant: 'danger' as const,
  },
];

const RECENT_SCENARIOS = [
  { name: 'Tiger Global Full Exit', type: 'holder_exit', hpiDelta: '+7.3', status: 'completed', date: '2 hours ago' },
  { name: 'Sept Lock-up Expiry', type: 'lockup_expiry', hpiDelta: '+12.1', status: 'completed', date: '1 day ago' },
  { name: 'Top 3 Holders Exit', type: 'holder_exit', hpiDelta: '+18.4', status: 'completed', date: '3 days ago' },
];

export default function ScenariosPage() {
  const { data: ipos = [] } = useIPOs();
  const [selectedId, setSelectedId] = useState('');
  const activeId = selectedId || ipos[0]?.id || '';

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Topbar
        title="Scenario Explorer"
        subtitle="What-if analysis for supply shock events"
      />

      <div className="flex-1 overflow-y-auto p-6 space-y-6">

        {/* IPO selector */}
        <Card className="flex items-center gap-4 py-3">
          <GitBranch size={15} className="text-azure flex-shrink-0" />
          <span className="text-xs uppercase tracking-widest text-ink-dim whitespace-nowrap">Scenario for:</span>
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

        {/* Scenario type cards */}
        <div className="grid grid-cols-2 gap-4">
          {SCENARIO_TYPES.map((s) => (
            <Card key={s.id} className="relative overflow-hidden">
              <div className="absolute top-0 left-0 right-0 h-px bg-gradient-to-r from-transparent via-risk-high/40 to-transparent" />
              <div className="flex items-start justify-between">
                <div>
                  <p className={`text-sm font-semibold ${s.color}`}>{s.label}</p>
                  <p className="mt-1.5 text-xs leading-relaxed text-ink-dim">{s.description}</p>
                </div>
                <Badge variant={s.badgeVariant}>{s.impact}</Badge>
              </div>
            </Card>
          ))}
        </div>

        <div className="grid grid-cols-3 gap-6">
          {/* Scenario runner */}
          <div className="col-span-2">
            {activeId ? (
              <ScenarioPanel ipoId={activeId} />
            ) : (
              <Card className="flex h-64 items-center justify-center">
                <p className="text-sm text-ink-dim">Select an IPO to run scenarios</p>
              </Card>
            )}
          </div>

          {/* Recent scenarios */}
          <Card>
            <div className="mb-4 flex items-center gap-2">
              <Clock size={14} className="text-ink-dim" />
              <span className="text-sm font-semibold text-ink">Recent Scenarios</span>
            </div>
            <div className="space-y-3">
              {RECENT_SCENARIOS.map((s, i) => (
                <div key={i} className="rounded-lg border border-border bg-surface-0 p-3">
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-xs font-medium text-ink leading-tight">{s.name}</p>
                    <span className="flex items-center gap-1 font-mono text-xs text-risk-high whitespace-nowrap">
                      <TrendingUp size={10} />
                      {s.hpiDelta}
                    </span>
                  </div>
                  <div className="mt-1.5 flex items-center gap-2">
                    <Badge variant="neutral">{s.type.replace('_', ' ')}</Badge>
                    <span className="text-[10px] text-ink-muted">{s.date}</span>
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-4 rounded-lg border border-border bg-surface-0 p-3">
              <p className="text-[10px] uppercase tracking-widest text-ink-muted mb-2">Interpretation Guide</p>
              <div className="space-y-1.5 text-xs text-ink-dim">
                <p>• <span className="text-ink">HPI delta &gt; +10</span> signals significant supply shock</p>
                <p>• <span className="text-ink">Fragility &gt; 70</span> suggests cascade risk</p>
                <p>• <span className="text-ink">Contagion &gt; 60</span> warns of peer spillover</p>
              </div>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}
