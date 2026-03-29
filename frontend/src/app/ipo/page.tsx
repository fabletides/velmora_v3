'use client';
import React, { useState } from 'react';
import { Topbar } from '@/components/layout/Topbar';
import { IPOTable } from '@/components/tables/IPOTable';
import { Button, Skeleton, Card } from '@/components/ui';
import { useIPOs } from '@/hooks/useAnalytics';
import { Plus, Search, RefreshCw } from 'lucide-react';

export default function IPOListPage() {
  const { data: ipos = [], isLoading, isError, refetch, isFetching } = useIPOs();
  const [search, setSearch] = useState('');

  const filtered = ipos.filter(
    (ipo) =>
      ipo.ticker.toLowerCase().includes(search.toLowerCase()) ||
      ipo.company_name.toLowerCase().includes(search.toLowerCase())
  );

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <Topbar
        title="IPO Registry"
        subtitle={`${ipos.length} tracked IPOs`}
        actions={
          <div className="flex gap-2">
            <Button variant="ghost" onClick={() => refetch()} loading={isFetching}>
              <RefreshCw size={13} />
            </Button>
            <Button variant="primary">
              <Plus size={13} />
              Add IPO
            </Button>
          </div>
        }
      />

      <div className="flex-1 overflow-y-auto p-6 space-y-4">
        {/* Search */}
        <div className="relative max-w-sm">
          <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-ink-muted" />
          <input
            type="text"
            placeholder="Search ticker or company…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            className="w-full rounded-lg border border-border bg-surface-1 py-2 pl-9 pr-4 text-sm text-ink placeholder-ink-muted focus:border-azure focus:outline-none"
          />
        </div>

        {/* Stats row */}
        <div className="grid grid-cols-4 gap-4">
          {[
            { label: 'Total IPOs', value: ipos.length },
            { label: 'Active', value: ipos.filter((i) => i.status === 'active').length },
            { label: 'High Risk', value: Math.floor(ipos.length * 0.3) },
            { label: 'Avg HPI', value: '68.4' },
          ].map(({ label, value }) => (
            <Card key={label} className="py-3">
              <p className="text-[10px] uppercase tracking-widest text-ink-muted">{label}</p>
              <p className="mt-1 font-mono text-2xl font-semibold text-ink">{value}</p>
            </Card>
          ))}
        </div>

        {/* Table */}
        {isLoading ? (
          <div className="space-y-2">
            {Array.from({ length: 6 }).map((_, i) => (
              <Skeleton key={i} className="h-12 w-full" />
            ))}
          </div>
        ) : isError ? (
          <div className="flex flex-col items-center gap-3 py-16 text-center">
            <p className="text-sm text-risk-high">Failed to load IPOs</p>
            <Button onClick={() => refetch()}>Retry</Button>
          </div>
        ) : (
          <IPOTable ipos={filtered} />
        )}
      </div>
    </div>
  );
}
