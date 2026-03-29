'use client';
import React, { useMemo } from 'react';
import {
  AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ReferenceLine,
  ResponsiveContainer, Legend,
} from 'recharts';
import type { ForecastPoint } from '@/types';
import { Card } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';

interface Props {
  data: ForecastPoint[];
  lockupDay?: number;
}

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-lg border border-border bg-surface-2 p-3 text-xs font-mono shadow-xl">
      <p className="mb-2 text-ink-dim">Day {label}</p>
      {payload.map((p: any) => (
        <p key={p.dataKey} style={{ color: p.color }}>
          {p.name}: <span className="font-semibold">{p.value?.toFixed(1)}</span>
        </p>
      ))}
    </div>
  );
};

export function SellingPressureChart({ data, lockupDay = 90 }: Props) {
  const chartData = useMemo(() =>
    data.map((d) => ({
      day: d.day,
      pressure: d.predicted_pressure,
      ci_low: d.ci_low ?? d.predicted_pressure - 8,
      ci_high: d.ci_high ?? d.predicted_pressure + 8,
    })),
    [data]
  );

  return (
    <Card className="h-full">
      <SectionHeader
        title="Selling Pressure Timeline"
        subtitle="Predicted institutional selling pressure with confidence intervals"
      />
      <ResponsiveContainer width="100%" height={280}>
        <AreaChart data={chartData} margin={{ top: 4, right: 12, left: -16, bottom: 0 }}>
          <defs>
            <linearGradient id="pressureGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.3} />
              <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
            </linearGradient>
            <linearGradient id="ciGrad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.08} />
              <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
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
            tick={{ fill: '#4a5568', fontSize: 11, fontFamily: 'var(--font-mono)' }}
            axisLine={false}
            tickLine={false}
            domain={[0, 100]}
          />
          <Tooltip content={<CustomTooltip />} />
          <ReferenceLine
            x={lockupDay}
            stroke="#f59e0b"
            strokeDasharray="4 4"
            label={{ value: 'Lock-up', position: 'top', fill: '#f59e0b', fontSize: 10, fontFamily: 'var(--font-mono)' }}
          />
          <Area
            type="monotone"
            dataKey="ci_high"
            stroke="none"
            fill="url(#ciGrad)"
            name="CI High"
            dot={false}
          />
          <Area
            type="monotone"
            dataKey="ci_low"
            stroke="none"
            fill="white"
            name="CI Low"
            dot={false}
            fillOpacity={0}
          />
          <Area
            type="monotone"
            dataKey="pressure"
            stroke="#3b82f6"
            strokeWidth={2}
            fill="url(#pressureGrad)"
            name="Pressure"
            dot={false}
            activeDot={{ r: 4, fill: '#3b82f6', stroke: '#080a0f', strokeWidth: 2 }}
          />
        </AreaChart>
      </ResponsiveContainer>
    </Card>
  );
}
