'use client';
import React from 'react';
import Link from 'next/link';
import type { IPO } from '@/types';
import { Badge } from '@/components/ui';
import { formatCurrency, formatDate } from '@/lib/utils';
import { ArrowRight, TrendingUp } from 'lucide-react';

interface Props {
  ipos: IPO[];
}

const statusVariant = (status: string) => {
  if (status === 'active') return 'success';
  if (status === 'pending') return 'warning';
  if (status === 'cancelled') return 'danger';
  return 'neutral';
};

export function IPOTable({ ipos }: Props) {
  return (
    <div className="overflow-hidden rounded-lg border border-border bg-surface-1">
      <table className="w-full">
        <thead>
          <tr className="bg-surface-0">
            {['Ticker', 'Company', 'IPO Date', 'Offer Price', 'Exchange', 'Sector', 'Status', ''].map((h) => (
              <th key={h} className="border-b border-border px-4 py-3 text-left text-[10px] uppercase tracking-widest text-ink-muted">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ipos.map((ipo, i) => (
            <tr
              key={ipo.id}
              className={`border-b border-border transition-colors hover:bg-surface-2 ${i % 2 === 0 ? 'bg-surface-1' : 'bg-surface-0'}`}
            >
              <td className="px-4 py-3">
                <div className="flex items-center gap-2">
                  <div className="flex h-7 w-7 items-center justify-center rounded bg-azure-subtle">
                    <TrendingUp size={12} className="text-azure" />
                  </div>
                  <span className="font-mono font-semibold text-azure">{ipo.ticker}</span>
                </div>
              </td>
              <td className="px-4 py-3 text-sm font-medium text-ink">{ipo.company_name}</td>
              <td className="px-4 py-3 font-mono text-sm text-ink-dim">{formatDate(ipo.ipo_date)}</td>
              <td className="px-4 py-3 font-mono text-sm text-ink">{formatCurrency(ipo.offer_price)}</td>
              <td className="px-4 py-3 text-sm text-ink-dim">{ipo.exchange ?? '—'}</td>
              <td className="px-4 py-3 text-sm text-ink-dim">{ipo.sector ?? '—'}</td>
              <td className="px-4 py-3">
                <Badge variant={statusVariant(ipo.status)}>{ipo.status}</Badge>
              </td>
              <td className="px-4 py-3">
                <Link href={`/ipo/${ipo.id}`}>
                  <span className="flex items-center gap-1 text-xs text-ink-dim hover:text-azure transition-colors">
                    Analyze <ArrowRight size={12} />
                  </span>
                </Link>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {ipos.length === 0 && (
        <div className="py-12 text-center text-sm text-ink-dim">No IPOs found</div>
      )}
    </div>
  );
}
