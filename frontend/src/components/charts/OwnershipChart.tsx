'use client';
import React from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Cell, ResponsiveContainer,
} from 'recharts';
import type { Holder } from '@/types';
import { Card } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';
import { interpolateColor } from '@/lib/utils';

interface Props {
  holders: Holder[];
}

const CustomTooltip = ({ active, payload }: any) => {
  if (!active || !payload?.length) return null;
  const d = payload[0].payload;
  return (
    <div className="rounded-lg border border-border bg-surface-2 p-3 text-xs shadow-xl">
      <p className="mb-1 font-semibold text-ink">{d.name}</p>
      <p className="font-mono text-ink-dim">Stake: <span className="text-azure">{d.ownership.toFixed(2)}%</span></p>
      <p className="font-mono text-ink-dim">Shares: <span className="text-ink">{(d.shares / 1_000_000).toFixed(2)}M</span></p>
      {d.lockup && <p className="font-mono text-risk-mid">Lock-up: {d.lockup}</p>}
    </div>
  );
};

export function OwnershipChart({ holders }: Props) {
  const data = holders
    .sort((a, b) => b.percent_ownership - a.percent_ownership)
    .slice(0, 12)
    .map((h) => ({
      name: h.institution_name.length > 18 ? h.institution_name.slice(0, 16) + '…' : h.institution_name,
      ownership: h.percent_ownership,
      shares: h.shares_held,
      lockup: h.lockup_expiry ? new Date(h.lockup_expiry).toLocaleDateString() : null,
    }));

  return (
    <Card className="h-full">
      <SectionHeader
        title="Ownership Concentration"
        subtitle="Institutional stake distribution — sorted by size"
      />
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={data} layout="vertical" margin={{ top: 0, right: 16, left: 0, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2638" horizontal={false} />
          <XAxis
            type="number"
            tick={{ fill: '#4a5568', fontSize: 11, fontFamily: 'var(--font-mono)' }}
            axisLine={false}
            tickLine={false}
            tickFormatter={(v) => `${v}%`}
          />
          <YAxis
            dataKey="name"
            type="category"
            tick={{ fill: '#8892a4', fontSize: 11, fontFamily: 'var(--font-body)' }}
            axisLine={false}
            tickLine={false}
            width={130}
          />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(59,130,246,0.05)' }} />
          <Bar dataKey="ownership" radius={[0, 3, 3, 0]} maxBarSize={14}>
            {data.map((entry, i) => (
              <Cell
                key={i}
                fill={interpolateColor(entry.ownership, 0, 25)}
                fillOpacity={0.85}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </Card>
  );
}
