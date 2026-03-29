'use client';
import React from 'react';
import { Bell, RefreshCw, Settings } from 'lucide-react';

interface TopbarProps {
  title: string;
  subtitle?: string;
  actions?: React.ReactNode;
}

export function Topbar({ title, subtitle, actions }: TopbarProps) {
  return (
    <header className="flex h-14 items-center justify-between border-b border-border bg-surface-0/80 px-6 backdrop-blur-sm">
      <div>
        <h1 className="text-sm font-semibold text-ink">{title}</h1>
        {subtitle && <p className="text-xs text-ink-dim">{subtitle}</p>}
      </div>
      <div className="flex items-center gap-2">
        {actions}
        <button className="rounded-md p-1.5 text-ink-dim hover:bg-surface-2 hover:text-ink transition-colors">
          <RefreshCw size={14} />
        </button>
        <button className="rounded-md p-1.5 text-ink-dim hover:bg-surface-2 hover:text-ink transition-colors">
          <Bell size={14} />
        </button>
        <button className="rounded-md p-1.5 text-ink-dim hover:bg-surface-2 hover:text-ink transition-colors">
          <Settings size={14} />
        </button>
        <div className="ml-2 flex h-7 w-7 items-center justify-center rounded-full bg-azure text-xs font-bold text-white">
          A
        </div>
      </div>
    </header>
  );
}
