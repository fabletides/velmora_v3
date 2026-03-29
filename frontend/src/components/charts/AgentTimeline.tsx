'use client';
import React from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Line, ComposedChart, Area,
} from 'recharts';
import type { SellingTimelinePoint } from '@/types';
import { Card } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';
import { formatNumber } from '@/lib/utils';

interface Props {
  data: SellingTimelinePoint[];
}

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-border bg-surface-2 p-3 text-xs font-mono shadow-xl">
      <p className="mb-2 text-ink-dim">Day {label}</p>
      {payload.map((p: any) => (
        <p key={p.name} style={{ color: p.color }}>
          {p.name}: <span className="font-semibold">{typeof p.value === 'number' ? p.value : p.value}</span>
        </p>
      ))}
    </div>
  );
};

export function AgentTimeline({ data }: Props) {
  const chartData = data.map((d) => ({
    day: d.day,
    agents: d.agents_selling,
    volume: d.volume_sold / 1_000_000,
  }));

  return (
    <Card className="h-full">
      <SectionHeader
        title="Agent Simulation Timeline"
        subtitle="Simulated institutional agent exit behaviour over time"
      />
      <ResponsiveContainer width="100%" height={280}>
        <ComposedChart data={chartData} margin={{ top: 4, right: 12, left: -12, bottom: 0 }}>
          <defs>
            <linearGradient id="volumeGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#7c3aed" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#7c3aed" stopOpacity={0} />
            </linearGradient>
          </defs>
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2638" />
          <XAxis
            dataKey="day"
            tick={{ fill: '#4a5568', fontSize: 11, fontFamily: 'var(--font-mono)' }}
            tickFormatter={(v) => `D${v}`}
            axisLine={{ stroke: '#1e2638' }}
            tickLine={false}
          />
          <YAxis
            yAxisId="left"
            tick={{ fill: '#4a5568', fontSize: 11, fontFamily: 'var(--font-mono)' }}
            axisLine={false}
            tickLine={false}
            label={{ value: 'Agents', angle: -90, position: 'insideLeft', fill: '#4a5568', fontSize: 10, dy: 30 }}
          />
          <YAxis
            yAxisId="right"
            orientation="right"
            tick={{ fill: '#4a5568', fontSize: 11, fontFamily: 'var(--font-mono)' }}
            axisLine={false}
            tickLine={false}
            tickFormatter={(v) => `${v}M`}
          />
          <Tooltip content={<CustomTooltip />} cursor={{ fill: 'rgba(124,58,237,0.05)' }} />
          <Bar yAxisId="left" dataKey="agents" name="Agents Selling" fill="#ef4444" fillOpacity={0.7} radius={[2, 2, 0, 0]} maxBarSize={20} />
          <Area
            yAxisId="right"
            type="monotone"
            dataKey="volume"
            name="Volume (M)"
            stroke="#7c3aed"
            strokeWidth={2}
            fill="url(#volumeGrad)"
            dot={false}
          />
        </ComposedChart>
      </ResponsiveContainer>
    </Card>
  );
}
