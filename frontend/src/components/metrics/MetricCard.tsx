'use client';
import React from 'react';
import { cn, interpolateColor } from '@/lib/utils';
import { TrendingUp, TrendingDown, Minus } from 'lucide-react';

interface MetricCardProps {
  label: string;
  value: number | null;
  unit?: string;
  description?: string;
  trend?: number; // positive = up, negative = down
  inverse?: boolean; // if true, low is good (risk metrics)
  className?: string;
  loading?: boolean;
}

export function MetricCard({
  label, value, unit = '', description, trend, inverse = false, className, loading,
}: MetricCardProps) {
  const color = value !== null ? interpolateColor(inverse ? value : 100 - value) : '#4a5568';
  const displayValue = value !== null ? value.toFixed(1) : '—';

  return (
    <div
      className={cn(
        'relative overflow-hidden rounded-lg border border-border bg-surface-1 p-5 scan-lines',
        'transition-all duration-300 hover:border-border-bright hover:bg-surface-2',
        className
      )}
      style={{ '--accent-color': color } as React.CSSProperties}
    >
      {/* Top accent bar */}
      <div
        className="absolute top-0 left-0 right-0 h-px"
        style={{ background: `linear-gradient(90deg, transparent, ${color}80, transparent)` }}
      />

      {/* Background glow */}
      <div
        className="absolute -top-8 -right-8 h-24 w-24 rounded-full opacity-5 blur-2xl"
        style={{ backgroundColor: color }}
      />

      <div className="relative">
        <div className="mb-3 flex items-center justify-between">
          <span className="text-xs font-medium uppercase tracking-widest text-ink-dim">{label}</span>
          {trend !== undefined && (
            <div className={cn(
              'flex items-center gap-1 text-xs font-mono',
              trend > 0 ? (inverse ? 'text-risk-high' : 'text-risk-low') : (inverse ? 'text-risk-low' : 'text-risk-high')
            )}>
              {trend > 0 ? <TrendingUp size={12} /> : trend < 0 ? <TrendingDown size={12} /> : <Minus size={12} />}
              {Math.abs(trend).toFixed(1)}
            </div>
          )}
        </div>

        {loading ? (
          <div className="h-10 w-24 animate-pulse rounded bg-surface-3" />
        ) : (
          <div className="flex items-baseline gap-1">
            <span
              className="font-display text-4xl font-semibold tabular-nums"
              style={{ color }}
            >
              {displayValue}
            </span>
            {unit && <span className="text-sm text-ink-dim">{unit}</span>}
          </div>
        )}

        {description && (
          <p className="mt-2 text-xs leading-relaxed text-ink-dim">{description}</p>
        )}

        {/* Gauge bar */}
        {value !== null && (
          <div className="mt-4 h-1 w-full overflow-hidden rounded-full bg-surface-3">
            <div
              className="h-full rounded-full transition-all duration-700"
              style={{ width: `${Math.min(value, 100)}%`, backgroundColor: color }}
            />
          </div>
        )}
      </div>
    </div>
  );
}
