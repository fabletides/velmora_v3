'use client';
import React from 'react';
import {
  ComposedChart, Bar, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine, Area,
} from 'recharts';
import { Card } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';

interface Props {
  percentiles: Record<string, number>;
  summary: Record<string, unknown>;
}

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-border bg-surface-2 p-3 text-xs font-mono shadow-xl">
      <p className="mb-1 text-ink-dim">{label}</p>
      {payload.map((p: any) => (
        <p key={p.name} style={{ color: p.color }}>
          {p.name}: <span className="font-semibold">{typeof p.value === 'number' ? p.value.toFixed(1) + '%' : p.value}</span>
        </p>
      ))}
    </div>
  );
};

export function MonteCarloChart({ percentiles, summary }: Props) {
  // Build distribution curve from percentiles
  const pcts = [
    { label: 'P5', value: percentiles['p5'] ?? -22 },
    { label: 'P25', value: percentiles['p25'] ?? -10 },
    { label: 'P50', value: percentiles['p50'] ?? -4 },
    { label: 'P75', value: percentiles['p75'] ?? 2 },
    { label: 'P95', value: percentiles['p95'] ?? 15 },
  ];

  // Synthetic distribution bars
  const distData = [
    { range: '<-20', freq: 5, zone: 'tail' },
    { range: '-20 to -15', freq: 8, zone: 'high' },
    { range: '-15 to -10', freq: 15, zone: 'high' },
    { range: '-10 to -5', freq: 24, zone: 'mid' },
    { range: '-5 to 0', freq: 22, zone: 'mid' },
    { range: '0 to 5', freq: 14, zone: 'low' },
    { range: '5 to 10', freq: 8, zone: 'low' },
    { range: '>10', freq: 4, zone: 'low' },
  ];

  const zoneColor = (zone: string) =>
    zone === 'tail' ? '#dc2626' : zone === 'high' ? '#ef4444' : zone === 'mid' ? '#f59e0b' : '#10b981';

  return (
    <Card className="h-full">
      <SectionHeader
        title="Monte Carlo Distribution"
        subtitle="Price impact distribution across simulation scenarios"
      />

      {/* Percentile chips */}
      <div className="mb-4 flex gap-2 flex-wrap">
        {pcts.map((p) => (
          <div key={p.label} className="flex items-center gap-1.5 rounded border border-border bg-surface-2 px-2.5 py-1">
            <span className="text-xs text-ink-dim font-mono">{p.label}</span>
            <span className={`text-xs font-mono font-semibold ${p.value < 0 ? 'text-risk-high' : 'text-risk-low'}`}>
              {p.value > 0 ? '+' : ''}{p.value.toFixed(1)}%
            </span>
          </div>
        ))}
      </div>

      <ResponsiveContainer width="100%" height={220}>
        <ComposedChart data={distData} margin={{ top: 4, right: 12, left: -16, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2638" />
          <XAxis
            dataKey="range"
            tick={{ fill: '#4a5568', fontSize: 10, fontFamily: 'var(--font-mono)' }}
            axisLine={{ stroke: '#1e2638' }}
            tickLine={false}
            angle={-20}
            textAnchor="end"
            height={40}
          />
          <YAxis
            tick={{ fill: '#4a5568', fontSize: 11, fontFamily: 'var(--font-mono)' }}
            axisLine={false}
            tickLine={false}
            tickFormatter={(v) => `${v}%`}
          />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(59,130,246,0.05)' }} />
          <ReferenceLine x="-5 to 0" stroke="#f59e0b" strokeDasharray="4 4" />
          <Bar dataKey="freq" name="Frequency" radius={[3, 3, 0, 0]} maxBarSize={32}>
            {distData.map((entry, i) => (
              <rect key={i} fill={zoneColor(entry.zone)} />
            ))}
          </Bar>
        </ComposedChart>
      </ResponsiveContainer>

      {/* Summary row */}
      {summary && (
        <div className="mt-4 grid grid-cols-3 gap-3 border-t border-border pt-4">
          {Object.entries(summary).slice(0, 3).map(([k, v]) => (
            <div key={k}>
              <p className="text-[10px] uppercase tracking-widest text-ink-muted">{k.replace(/_/g, ' ')}</p>
              <p className="mt-0.5 font-mono text-sm font-semibold text-ink">
                {typeof v === 'number' ? v.toFixed(1) : String(v)}
              </p>
            </div>
          ))}
        </div>
      )}
    </Card>
  );
}
