import React from 'react';
import { cn } from '@/lib/utils';

// ── Badge ─────────────────────────────────────────────────────
type BadgeVariant = 'default' | 'success' | 'warning' | 'danger' | 'neutral';

const badgeStyles: Record<BadgeVariant, string> = {
  default: 'bg-azure-subtle text-azure border-azure/20',
  success: 'bg-emerald-950/50 text-risk-low border-risk-low/20',
  warning: 'bg-amber-950/50 text-risk-mid border-risk-mid/20',
  danger: 'bg-red-950/50 text-risk-high border-risk-high/20',
  neutral: 'bg-surface-3 text-ink-dim border-border',
};

export function Badge({ children, variant = 'default', className }: {
  children: React.ReactNode;
  variant?: BadgeVariant;
  className?: string;
}) {
  return (
    <span className={cn(
      'inline-flex items-center rounded-sm border px-2 py-0.5 text-xs font-mono uppercase tracking-wider',
      badgeStyles[variant], className
    )}>
      {children}
    </span>
  );
}

// ── Button ────────────────────────────────────────────────────
type ButtonVariant = 'primary' | 'secondary' | 'ghost' | 'danger';

const btnStyles: Record<ButtonVariant, string> = {
  primary: 'bg-azure hover:bg-azure-dim text-white border-azure/50 shadow-[0_0_12px_rgba(59,130,246,0.3)]',
  secondary: 'bg-surface-3 hover:bg-surface-4 text-ink border-border',
  ghost: 'bg-transparent hover:bg-surface-2 text-ink-dim hover:text-ink border-transparent',
  danger: 'bg-red-950 hover:bg-red-900 text-risk-high border-risk-high/30',
};

export function Button({
  children, variant = 'secondary', className, disabled, loading, onClick, type = 'button',
}: {
  children: React.ReactNode;
  variant?: ButtonVariant;
  className?: string;
  disabled?: boolean;
  loading?: boolean;
  onClick?: () => void;
  type?: 'button' | 'submit' | 'reset';
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled || loading}
      className={cn(
        'inline-flex items-center gap-2 rounded border px-4 py-2 text-sm font-medium transition-all duration-200',
        'disabled:cursor-not-allowed disabled:opacity-50',
        btnStyles[variant], className
      )}
    >
      {loading && (
        <svg className="h-3.5 w-3.5 animate-spin" viewBox="0 0 24 24" fill="none">
          <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
          <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v8H4z" />
        </svg>
      )}
      {children}
    </button>
  );
}

// ── Card ──────────────────────────────────────────────────────
export function Card({ children, className }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={cn('rounded-lg border border-border bg-surface-1 p-6', className)}>
      {children}
    </div>
  );
}

// ── Skeleton ──────────────────────────────────────────────────
export function Skeleton({ className }: { className?: string }) {
  return (
    <div className={cn('animate-pulse rounded bg-surface-3', className)} />
  );
}

// ── Divider ───────────────────────────────────────────────────
export function Divider({ className }: { className?: string }) {
  return <div className={cn('h-px w-full bg-border', className)} />;
}
