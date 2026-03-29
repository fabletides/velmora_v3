'use client';
import React, { useState } from 'react';
import { Topbar } from '@/components/layout/Topbar';
import { MetricCard } from '@/components/metrics/MetricCard';
import { SellingPressureChart } from '@/components/charts/SellingPressureChart';
import { Button, Card, Skeleton } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';
import { useIPOs, useRunAnalysis, useLatestAnalysis } from '@/hooks/useAnalytics';
import { Activity, ChevronDown } from 'lucide-react';
import type { ForecastPoint } from '@/types';

const DEMO_FORECAST: ForecastPoint[] = Array.from({ length: 13 }, (_, i) => ({
  day: (i + 1) * 7,
  predicted_pressure: Math.max(20, 72 - i * 3.2),
  ci_low: Math.max(10, 64 - i * 3.2),
  ci_high: Math.min(100, 80 - i * 3.2),
}));

export default function AnalysisPage() {
  const { data: ipos = [] } = useIPOs();
  const [selectedId, setSelectedId] = useState('');
  const activeId = selectedId || ipos[0]?.id || '';

  const { data: analysis, isLoading } = useLatestAnalysis(activeId);
  const runAnalysis = useRunAnalysis();

  const hpi = analysis?.hpi ?? null;
  const fragility = analysis?.fragility_index ?? null;
  const contagion = analysis?.contagion_risk ?? null;
  const supply = analysis?.supply_shock_index ?? null;
  const forecast = analysis?.temporal_forecast ?? DEMO_FORECAST;

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Topbar
        title="Analysis Engine"
        subtitle="Run ML-powered analysis on IPO ownership data"
        actions={
          <Button
            variant="primary"
            onClick={() => activeId && runAnalysis.mutate({ ipo_id: activeId })}
            loading={runAnalysis.isPending}
            disabled={!activeId}
          >
            <Activity size={13} />
            Run Analysis
          </Button>
        }
      />

      <div className="flex-1 overflow-y-auto p-6 space-y-6">

        {/* IPO picker */}
        <Card className="flex items-center gap-4 py-3">
          <span className="text-xs uppercase tracking-widest text-ink-dim whitespace-nowrap">Analyzing:</span>
          <div className="relative flex-1 max-w-xs">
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
            </select>
            <ChevronDown size={14} className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-ink-dim" />
          </div>
          {analysis?.created_at && (
            <span className="text-xs text-ink-dim">
              Last run: {new Date(analysis.created_at).toLocaleString()}
            </span>
          )}
          <div className={`flex items-center gap-1.5 text-xs ${
            analysis ? 'text-risk-low' : 'text-ink-dim'
          }`}>
            <span className={`h-1.5 w-1.5 rounded-full ${analysis ? 'bg-risk-low' : 'bg-ink-muted'}`} />
            {analysis ? 'Results ready' : 'Awaiting run'}
          </div>
        </Card>

        {/* Metrics */}
        <div>
          <p className="mb-3 text-[10px] uppercase tracking-widest text-ink-muted">ML Engine Output</p>
          <div className="grid grid-cols-4 gap-4">
            <MetricCard label="Holder Pressure Index" value={hpi} description="Composite selling pressure signal" inverse loading={isLoading || runAnalysis.isPending} />
            <MetricCard label="Fragility Index" value={fragility} description="Institutional exit probability" inverse loading={isLoading || runAnalysis.isPending} />
            <MetricCard label="Contagion Risk" value={contagion} description="Cross-asset spillover" inverse loading={isLoading || runAnalysis.isPending} />
            <MetricCard label="Supply Shock Index" value={supply} description="Supply pressure estimate" inverse loading={isLoading || runAnalysis.isPending} />
          </div>
        </div>

        {/* Forecast chart */}
        <SellingPressureChart data={forecast} lockupDay={90} />

        {/* Raw session info */}
        {analysis && (
          <Card>
            <SectionHeader title="Session Details" />
            <div className="grid grid-cols-3 gap-4 font-mono text-sm">
              <div>
                <p className="text-[10px] uppercase tracking-widest text-ink-muted">Session ID</p>
                <p className="mt-1 truncate text-ink-dim">{analysis.session_id}</p>
              </div>
              <div>
                <p className="text-[10px] uppercase tracking-widest text-ink-muted">Status</p>
                <p className="mt-1 text-risk-low">{analysis.status}</p>
              </div>
              <div>
                <p className="text-[10px] uppercase tracking-widest text-ink-muted">Forecast Points</p>
                <p className="mt-1 text-ink">{forecast.length}</p>
              </div>
            </div>
          </Card>
        )}

        {!analysis && !isLoading && (
          <div className="flex flex-col items-center gap-4 py-20 text-center">
            <div className="flex h-16 w-16 items-center justify-center rounded-full bg-surface-2">
              <Activity size={24} className="text-ink-dim" />
            </div>
            <div>
              <p className="text-sm font-medium text-ink">No analysis results yet</p>
              <p className="mt-1 text-xs text-ink-dim">Select an IPO and click Run Analysis to generate ML metrics</p>
            </div>
            <Button variant="primary" onClick={() => activeId && runAnalysis.mutate({ ipo_id: activeId })} disabled={!activeId}>
              <Activity size={13} />
              Run Analysis Now
            </Button>
          </div>
        )}
      </div>
    </div>
  );
}
