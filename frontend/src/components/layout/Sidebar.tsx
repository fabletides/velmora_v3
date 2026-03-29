'use client';
import React from 'react';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { cn } from '@/lib/utils';
import {
  LayoutDashboard, TrendingUp, FlaskConical, GitBranch, ChevronRight, Activity,
} from 'lucide-react';

const navItems = [
  { href: '/dashboard', label: 'Overview', icon: LayoutDashboard },
  { href: '/ipo', label: 'IPO Registry', icon: TrendingUp },
  { href: '/analysis', label: 'Analysis', icon: Activity },
  { href: '/simulations', label: 'Simulations', icon: FlaskConical },
  { href: '/scenarios', label: 'Scenarios', icon: GitBranch },
];

export function Sidebar() {
  const pathname = usePathname();

  return (
    <aside className="flex h-screen w-[220px] flex-col border-r border-border bg-surface-0 py-6">
      {/* Logo */}
      <div className="mb-8 px-5">
        <div className="flex items-center gap-2.5">
          <div className="relative h-7 w-7">
            <div className="absolute inset-0 rounded-sm bg-azure opacity-20" />
            <div className="absolute inset-1 rounded-sm bg-azure" />
          </div>
          <span className="font-display text-lg font-semibold tracking-tight text-ink">
            Velmora
          </span>
        </div>
        <p className="mt-1 pl-9 text-[10px] uppercase tracking-widest text-ink-muted">
          Institutional Analytics
        </p>
      </div>

      {/* Nav */}
      <nav className="flex-1 space-y-0.5 px-3">
        <p className="mb-2 px-2 text-[10px] uppercase tracking-widest text-ink-muted">Platform</p>
        {navItems.map(({ href, label, icon: Icon }) => {
          const active = pathname === href || pathname.startsWith(href + '/');
          return (
            <Link key={href} href={href}>
              <div className={cn(
                'group flex items-center gap-3 rounded-md px-3 py-2.5 text-sm transition-all duration-150',
                active
                  ? 'bg-azure-subtle text-azure'
                  : 'text-ink-dim hover:bg-surface-2 hover:text-ink'
              )}>
                <Icon size={15} className={cn(active ? 'text-azure' : 'text-ink-muted group-hover:text-ink-dim')} />
                <span className="flex-1 font-medium">{label}</span>
                {active && <ChevronRight size={12} className="text-azure" />}
              </div>
            </Link>
          );
        })}
      </nav>

      {/* Footer */}
      <div className="px-5">
        <div className="rounded-md border border-border bg-surface-1 p-3">
          <div className="flex items-center gap-2">
            <div className="h-1.5 w-1.5 rounded-full bg-risk-low animate-pulse" />
            <span className="text-xs text-ink-dim">ML Engine</span>
            <span className="ml-auto font-mono text-xs text-risk-low">Live</span>
          </div>
        </div>
      </div>
    </aside>
  );
}
