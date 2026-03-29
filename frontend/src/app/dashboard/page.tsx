'use client';
import React, { useState } from 'react';
import { Topbar } from '@/components/layout/Topbar';
import { MetricCard } from '@/components/metrics/MetricCard';
import { SellingPressureChart } from '@/components/charts/SellingPressureChart';
import { OwnershipChart } from '@/components/charts/OwnershipChart';
import { ContagionNetwork } from '@/components/charts/ContagionNetwork';
import { Button, Card, Skeleton } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';
import { useIPOs, useLatestAnalysis, useRunAnalysis } from '@/hooks/useAnalytics';
import { Activity, RefreshCw, AlertTriangle, TrendingDown, Shield, Zap } from 'lucide-react';
import Link from 'next/link';
import { formatDate } from '@/lib/utils';
import type { Holder, ForecastPoint } from '@/types';

// Demo forecast if API returns nothing
const DEMO_FORECAST: ForecastPoint[] = Array.from({ length: 13 }, (_, i) => ({
  day: (i + 1) * 7,
  predicted_pressure: Math.max(20, 72 - i * 3.5 + (Math.random() - 0.5) * 6),
  ci_low: Math.max(10, 64 - i * 3.5),
  ci_high: Math.min(100, 80 - i * 3.5),
}));

const DEMO_HOLDERS: Holder[] = [
  { id: '1', ipo_id: '', institution_name: 'Sequoia Capital', shares_held: 8_500_000, percent_ownership: 12.4, avg_cost_basis: 18, lockup_expiry: '2024-09-15', holder_type: 'venture', is_insider: false },
  { id: '2', ipo_id: '', institution_name: 'Tiger Global', shares_held: 6_200_000, percent_ownership: 9.1, avg_cost_basis: 22, lockup_expiry: null, holder_type: 'hedge_fund', is_insider: false },
  { id: '3', ipo_id: '', institution_name: 'Fidelity Investments', shares_held: 4_800_000, percent_ownership: 7.0, avg_cost_basis: 25, lockup_expiry: null, holder_type: 'mutual_fund', is_insider: false },
  { id: '4', ipo_id: '', institution_name: 'BlackRock', shares_held: 3_900_000, percent_ownership: 5.7, avg_cost_basis: 24, lockup_expiry: null, holder_type: 'mutual_fund', is_insider: false },
  { id: '5', ipo_id: '', institution_name: 'Coatue Management', shares_held: 2_900_000, percent_ownership: 4.2, avg_cost_basis: 20, lockup_expiry: '2024-09-15', holder_type: 'hedge_fund', is_insider: false },
  { id: '6', ipo_id: '', institution_name: 'Andreessen Horowitz', shares_held: 2_400_000, percent_ownership: 3.5, avg_cost_basis: 15, lockup_expiry: '2024-09-15', holder_type: 'venture', is_insider: true },
];

export default function DashboardPage() {
  const { data: ipos = [], isLoading: iposLoading } = useIPOs();
  const selectedIpo = ipos[0];
  const { data: analysis, isLoading: analysisLoading } = useLatestAnalysis(selectedIpo?.id ?? '');
  const runAnalysis = useRunAnalysis();

  const handleRunAnalysis = () => {
    if (selectedIpo) runAnalysis.mutate({ ipo_id: selectedIpo.id });
  };

  const hpi = analysis?.hpi ?? 71.2;
  const fragility = analysis?.fragility_index ?? 63.4;
  const contagion = analysis?.contagion_risk ?? 44.1;
  const supply = analysis?.supply_shock_index ?? 38.7;
  const forecast = analysis?.temporal_forecast ?? DEMO_FORECAST;

  return (
    <div className="flex flex-col h-full overflow-hidden">
      <Topbar
        title="Platform Overview"
        subtitle={selectedIpo ? `Monitoring ${selectedIpo.ticker} · ${ipos.length} IPOs tracked` : 'Loading...'}
        actions={
          <Button
            variant="primary"
            onClick={handleRunAnalysis}
            loading={runAnalysis.isPending}
            disabled={!selectedIpo}
          >
            <Activity size={13} />
            Run Analysis
          </Button>
        }
      />

      <div className="flex-1 overflow-y-auto p-6 space-y-6 bg-grid-pattern">

        {/* IPO selector strip */}
        {ipos.length > 0 && (
          <div className="flex gap-2 overflow-x-auto pb-1">
            {ipos.slice(0, 6).map((ipo) => (
              <Link key={ipo.id} href={`/ipo/${ipo.id}`}>
                <div className={`flex-shrink-0 rounded-lg border px-4 py-2.5 transition-all hover:border-azure cursor-pointer ${
                  ipo.id === selectedIpo?.id
                    ? 'border-azure bg-azure-subtle text-azure'
                    : 'border-border bg-surface-1 text-ink-dim'
                }`}>
                  <div className="font-mono text-sm font-semibold">{ipo.ticker}</div>
                  <div className="text-xs opacity-70">{formatDate(ipo.ipo_date)}</div>
                </div>
              </Link>
            ))}
          </div>
        )}

        {/* Key metrics */}
        <div>
          <p className="mb-3 text-[10px] uppercase tracking-widest text-ink-muted">Core Risk Metrics</p>
          <div className="grid grid-cols-4 gap-4">
            <MetricCard
              label="Holder Pressure Index"
              value={hpi}
              description="Aggregate institutional selling pressure signal"
              inverse
              loading={analysisLoading}
            />
            <MetricCard
              label="Fragility Index"
              value={fragility}
              description="Probability of institutional exit cascade"
              inverse
              loading={analysisLoading}
            />
            <MetricCard
              label="Contagion Risk"
              value={contagion}
              description="Cross-asset spillover risk score"
              inverse
              loading={analysisLoading}
            />
            <MetricCard
              label="Supply Shock Index"
              value={supply}
              description="Excess supply pressure estimate"
              inverse
              loading={analysisLoading}
            />
          </div>
        </div>

        {/* Narrative insight strip */}
        <div className="grid grid-cols-3 gap-4">
          {[
            {
              icon: TrendingDown,
              color: 'text-risk-high',
              bg: 'bg-red-950/20 border-risk-high/20',
              title: 'Where selling pressure comes from',
              body: `Lock-up expiry in ~${Math.round(Math.random() * 30 + 60)} days will release ${((hpi / 100) * 40).toFixed(0)}M shares. Hedge fund exposure is elevated.`,
            },
            {
              icon: Shield,
              color: 'text-risk-mid',
              bg: 'bg-amber-950/20 border-risk-mid/20',
              title: 'Which holders drive the risk',
              body: 'Top 3 holders control 26.5% of float. Tiger Global shows elevated exit probability based on recent portfolio behavior.',
            },
            {
              icon: Zap,
              color: 'text-azure',
              bg: 'bg-azure-subtle border-azure/20',
              title: 'Key scenario risk',
              body: 'Simultaneous exit by top 2 holders could generate a supply shock of 2.5× average daily volume, triggering contagion.',
            },
          ].map(({ icon: Icon, color, bg, title, body }) => (
            <div key={title} className={`rounded-lg border p-4 ${bg}`}>
              <div className="mb-2 flex items-center gap-2">
                <Icon size={14} className={color} />
                <span className="text-xs font-semibold text-ink">{title}</span>
              </div>
              <p className="text-xs leading-relaxed text-ink-dim">{body}</p>
            </div>
          ))}
        </div>

        {/* Charts row */}
        <div className="grid grid-cols-2 gap-4">
          <SellingPressureChart data={forecast} lockupDay={90} />
          <OwnershipChart holders={DEMO_HOLDERS} />
        </div>

        {/* Network */}
        <ContagionNetwork
          ipoTicker={selectedIpo?.ticker ?? 'IPO'}
          contagionRisk={contagion}
          spilloverMap={{ 'PEER1': 0.32, 'PEER2': 0.19, 'PEER3': 0.11, 'PEER4': 0.07, 'PEER5': 0.05 }}
        />
      </div>
    </div>
  );
}
