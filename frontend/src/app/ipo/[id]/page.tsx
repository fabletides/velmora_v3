'use client';
import React from 'react';
import { useParams } from 'next/navigation';
import { Topbar } from '@/components/layout/Topbar';
import { MetricCard } from '@/components/metrics/MetricCard';
import { OwnershipChart } from '@/components/charts/OwnershipChart';
import { ContagionNetwork } from '@/components/charts/ContagionNetwork';
import { SellingPressureChart } from '@/components/charts/SellingPressureChart';
import { HoldersTable } from '@/components/tables/HoldersTable';
import { SimulationPanel } from '@/components/simulations/SimulationPanel';
import { ScenarioPanel } from '@/components/simulations/ScenarioPanel';
import { Button, Badge, Skeleton, Card } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';
import { useIPO, useLatestAnalysis, useRunAnalysis } from '@/hooks/useAnalytics';
import { Activity, ArrowLeft, Calendar, DollarSign, Building2 } from 'lucide-react';
import Link from 'next/link';
import { formatCurrency, formatDate } from '@/lib/utils';
import type { ForecastPoint } from '@/types';

const DEMO_FORECAST: ForecastPoint[] = Array.from({ length: 13 }, (_, i) => ({
  day: (i + 1) * 7,
  predicted_pressure: Math.max(20, 72 - i * 3.2 + (Math.random() - 0.5) * 5),
  ci_low: Math.max(10, 64 - i * 3.2),
  ci_high: Math.min(100, 80 - i * 3.2),
}));

export default function IPODetailPage() {
  const { id } = useParams<{ id: string }>();
  const { data: ipo, isLoading: ipoLoading } = useIPO(id);
  const { data: analysis, isLoading: analysisLoading } = useLatestAnalysis(id);
  const runAnalysis = useRunAnalysis();

  const hpi = analysis?.hpi ?? 71.2;
  const fragility = analysis?.fragility_index ?? 63.4;
  const contagion = analysis?.contagion_risk ?? 44.1;
  const supply = analysis?.supply_shock_index ?? 38.7;
  const forecast = analysis?.temporal_forecast ?? DEMO_FORECAST;
  const holders = ipo?.holders ?? [];

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Topbar
        title={ipo ? `${ipo.ticker} — ${ipo.company_name}` : 'Loading IPO...'}
        subtitle={ipo ? `${ipo.exchange ?? ''} · ${ipo.sector ?? 'Unknown sector'}` : ''}
        actions={
          <div className="flex items-center gap-2">
            <Link href="/ipo">
              <Button variant="ghost">
                <ArrowLeft size={13} />
                Back
              </Button>
            </Link>
            <Button
              variant="primary"
              onClick={() => runAnalysis.mutate({ ipo_id: id })}
              loading={runAnalysis.isPending}
            >
              <Activity size={13} />
              Re-analyze
            </Button>
          </div>
        }
      />

      <div className="flex-1 overflow-y-auto p-6 space-y-6">

        {/* IPO summary strip */}
        {ipoLoading ? (
          <Skeleton className="h-20 w-full" />
        ) : ipo ? (
          <Card className="flex items-center gap-8 py-4">
            <div className="flex items-center gap-3">
              <div className="flex h-12 w-12 items-center justify-center rounded-lg bg-azure-subtle">
                <span className="font-mono text-base font-bold text-azure">{ipo.ticker.slice(0, 3)}</span>
              </div>
              <div>
                <p className="font-semibold text-ink">{ipo.company_name}</p>
                <Badge variant={ipo.status === 'active' ? 'success' : 'neutral'}>{ipo.status}</Badge>
              </div>
            </div>
            {[
              { icon: DollarSign, label: 'Offer Price', value: formatCurrency(ipo.offer_price) },
              { icon: Calendar, label: 'IPO Date', value: formatDate(ipo.ipo_date) },
              { icon: Building2, label: 'Exchange', value: ipo.exchange ?? '—' },
              { icon: Building2, label: 'Sector', value: ipo.sector ?? '—' },
            ].map(({ icon: Icon, label, value }) => (
              <div key={label} className="border-l border-border pl-6">
                <p className="text-[10px] uppercase tracking-widest text-ink-muted">{label}</p>
                <p className="mt-0.5 font-mono text-sm font-medium text-ink">{value}</p>
              </div>
            ))}
          </Card>
        ) : null}

        {/* Metrics */}
        <div className="grid grid-cols-4 gap-4">
          <MetricCard label="HPI" value={hpi} description="Holder Pressure Index" inverse loading={analysisLoading} />
          <MetricCard label="Fragility" value={fragility} description="Exit Probability Index" inverse loading={analysisLoading} />
          <MetricCard label="Contagion Risk" value={contagion} description="Peer spillover score" inverse loading={analysisLoading} />
          <MetricCard label="Supply Shock" value={supply} description="Supply pressure estimate" inverse loading={analysisLoading} />
        </div>

        {/* Charts row */}
        <div className="grid grid-cols-2 gap-4">
          <SellingPressureChart data={forecast} lockupDay={90} />
          {holders.length > 0
            ? <OwnershipChart holders={holders} />
            : <ContagionNetwork ipoTicker={ipo?.ticker} contagionRisk={contagion} />
          }
        </div>

        {/* Holders table */}
        {holders.length > 0 && (
          <HoldersTable holders={holders} />
        )}

        {/* Simulations + Scenarios */}
        <div className="grid grid-cols-2 gap-4">
          <SimulationPanel ipoId={id} />
          <ScenarioPanel ipoId={id} baseHpi={hpi} baseFragility={fragility} baseContagion={contagion} />
        </div>
      </div>
    </div>
  );
}
