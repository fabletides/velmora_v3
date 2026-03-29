'use client';
import React, { useState } from 'react';
import type { Holder } from '@/types';
import { Card } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';
import { formatNumber, formatDate, interpolateColor } from '@/lib/utils';
import { ArrowUpDown, Shield, AlertTriangle } from 'lucide-react';
import { cn } from '@/lib/utils';

interface Props {
  holders: Holder[];
}

type SortKey = 'percent_ownership' | 'shares_held' | 'institution_name';

function influenceScore(h: Holder): number {
  let score = h.percent_ownership * 2;
  if (h.is_insider) score += 20;
  if (h.lockup_expiry && new Date(h.lockup_expiry) > new Date()) score += 10;
  return Math.min(score, 100);
}

function exitProbability(h: Holder): number {
  let prob = 30 + h.percent_ownership;
  if (h.holder_type === 'hedge_fund') prob += 20;
  if (h.is_insider) prob -= 15;
  return Math.min(Math.max(prob, 5), 95);
}

export function HoldersTable({ holders }: Props) {
  const [sortKey, setSortKey] = useState<SortKey>('percent_ownership');
  const [sortDir, setSortDir] = useState<'asc' | 'desc'>('desc');

  const sorted = [...holders].sort((a, b) => {
    const av = a[sortKey];
    const bv = b[sortKey];
    const cmp = typeof av === 'string' ? av.localeCompare(bv as string) : (av as number) - (bv as number);
    return sortDir === 'asc' ? cmp : -cmp;
  });

  const handleSort = (key: SortKey) => {
    if (sortKey === key) setSortDir((d) => (d === 'asc' ? 'desc' : 'asc'));
    else { setSortKey(key); setSortDir('desc'); }
  };

  const Th = ({ label, sortable, sKey }: { label: string; sortable?: boolean; sKey?: SortKey }) => (
    <th
      className={cn(
        'border-b border-border px-4 py-3 text-left text-[10px] uppercase tracking-widest text-ink-muted',
        sortable && 'cursor-pointer hover:text-ink-dim'
      )}
      onClick={sortable && sKey ? () => handleSort(sKey) : undefined}
    >
      <span className="flex items-center gap-1">
        {label}
        {sortable && <ArrowUpDown size={10} />}
      </span>
    </th>
  );

  return (
    <Card className="overflow-hidden p-0">
      <div className="px-6 pt-6 pb-4">
        <SectionHeader
          title="Institutional Holders"
          subtitle={`${holders.length} registered institutions`}
        />
      </div>
      <div className="overflow-x-auto">
        <table className="w-full">
          <thead>
            <tr className="bg-surface-0">
              <Th label="Institution" sortable sKey="institution_name" />
              <Th label="Stake %" sortable sKey="percent_ownership" />
              <Th label="Shares" sortable sKey="shares_held" />
              <Th label="Exit Prob." />
              <Th label="Influence" />
              <Th label="Lock-up" />
              <Th label="Type" />
            </tr>
          </thead>
          <tbody>
            {sorted.map((h, i) => {
              const exitProb = exitProbability(h);
              const influence = influenceScore(h);
              const exitColor = interpolateColor(exitProb);
              return (
                <tr
                  key={h.id}
                  className={cn(
                    'border-b border-border transition-colors hover:bg-surface-2',
                    i % 2 === 0 ? 'bg-surface-1' : 'bg-surface-0'
                  )}
                >
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      {h.is_insider && <Shield size={12} className="text-azure flex-shrink-0" />}
                      <span className="font-medium text-ink text-sm">{h.institution_name}</span>
                    </div>
                  </td>
                  <td className="px-4 py-3 font-mono text-sm text-azure">
                    {h.percent_ownership.toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 font-mono text-sm text-ink-dim">
                    {formatNumber(h.shares_held)}
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex items-center gap-2">
                      <div className="h-1 w-16 overflow-hidden rounded-full bg-surface-3">
                        <div
                          className="h-full rounded-full"
                          style={{ width: `${exitProb}%`, backgroundColor: exitColor }}
                        />
                      </div>
                      <span className="font-mono text-xs" style={{ color: exitColor }}>
                        {exitProb.toFixed(0)}%
                      </span>
                    </div>
                  </td>
                  <td className="px-4 py-3">
                    <span className="font-mono text-sm text-ink">
                      {influence.toFixed(0)}
                    </span>
                  </td>
                  <td className="px-4 py-3 font-mono text-xs text-ink-dim">
                    {h.lockup_expiry ? (
                      <span className="flex items-center gap-1 text-risk-mid">
                        <AlertTriangle size={10} />
                        {formatDate(h.lockup_expiry)}
                      </span>
                    ) : '—'}
                  </td>
                  <td className="px-4 py-3">
                    {h.holder_type && (
                      <span className="rounded bg-surface-3 px-2 py-0.5 text-xs text-ink-dim capitalize">
                        {h.holder_type.replace('_', ' ')}
                      </span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        {holders.length === 0 && (
          <div className="py-12 text-center text-sm text-ink-dim">No holder data available</div>
        )}
      </div>
    </Card>
  );
}
