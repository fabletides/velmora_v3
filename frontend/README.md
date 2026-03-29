# Velmora Frontend

Institutional analytics dashboard built with Next.js 14, TypeScript, TailwindCSS, Recharts, and D3.

---

## Design System

### Aesthetic Direction
**Refined Dark Intelligence** — Inspired by Bloomberg Terminal, Palantir Gotham, and high-frequency trading dashboards.

- **Fonts**: Playfair Display (display headings) + JetBrains Mono (data/numbers) + DM Sans (body)
- **Background**: `#080a0f` void black with `#0c0f17` surface hierarchy
- **Data color**: Calm azure `#3b82f6` for primary signals
- **Risk encoding**: `#10b981` low → `#f59e0b` medium → `#ef4444` high → `#dc2626` critical
- **Grid texture**: Subtle SVG grid pattern for analytical depth

### Color Tokens (tailwind.config.ts)
| Token | Value | Use |
|---|---|---|
| `void` | `#080a0f` | Page background |
| `surface-{0-4}` | Dark grays | Card/panel hierarchy |
| `azure` | `#3b82f6` | Primary data, active states |
| `risk-low` | `#10b981` | Good signals |
| `risk-mid` | `#f59e0b` | Warning signals |
| `risk-high` | `#ef4444` | Risk alerts |
| `ink` | `#e2e8f4` | Primary text |
| `ink-dim` | `#8892a4` | Secondary text |

---

## Component Architecture

```
src/
├── app/                          # Next.js App Router pages
│   ├── layout.tsx                # Root HTML shell + font imports
│   ├── providers.tsx             # React Query provider
│   ├── page.tsx                  # Redirect → /dashboard
│   ├── dashboard/page.tsx        # Platform overview + all key charts
│   ├── ipo/
│   │   ├── page.tsx              # IPO registry with search + stats
│   │   └── [id]/page.tsx         # Deep IPO analysis page
│   ├── analysis/page.tsx         # ML analysis runner interface
│   ├── simulations/page.tsx      # Monte Carlo + Agent sim hub
│   └── scenarios/page.tsx        # What-if scenario explorer
│
├── components/
│   ├── layout/
│   │   ├── Sidebar.tsx           # Fixed left nav with active state
│   │   └── Topbar.tsx            # Page header with actions
│   ├── metrics/
│   │   └── MetricCard.tsx        # KPI card with gauge bar + glow effect
│   ├── charts/
│   │   ├── SellingPressureChart.tsx  # Recharts AreaChart with CI bands
│   │   ├── OwnershipChart.tsx        # Horizontal BarChart by holder size
│   │   ├── MonteCarloChart.tsx       # Distribution bar chart + percentile chips
│   │   ├── AgentTimeline.tsx         # ComposedChart: agents sold + volume
│   │   └── ContagionNetwork.tsx      # D3 force-directed network graph
│   ├── tables/
│   │   ├── HoldersTable.tsx      # Sortable institutional holders table
│   │   └── IPOTable.tsx          # IPO registry table with badges + links
│   ├── simulations/
│   │   ├── SimulationPanel.tsx   # Tabbed MC/Agent runner with live results
│   │   └── ScenarioPanel.tsx     # Scenario type selector + delta output
│   └── ui/
│       ├── index.tsx             # Badge, Button, Card, Skeleton, Divider
│       └── SectionHeader.tsx     # Consistent section titles
│
├── hooks/
│   ├── useAnalytics.ts           # useIPOs, useIPO, useLatestAnalysis, useRunAnalysis
│   └── useSimulation.ts          # useMonteCarlo, useAgentSim, useRunScenario
│
├── services/
│   └── api_client.ts             # Axios client + typed API functions
│
├── types/
│   └── index.ts                  # IPO, Holder, AnalysisResult, SimulationResult types
│
├── lib/
│   └── utils.ts                  # cn(), formatNumber, formatCurrency, interpolateColor
│
└── styles/
    └── globals.css               # Tailwind base + custom scrollbar + scan-line effect
```

---

## Visualization Strategy

| Chart | Library | Purpose |
|---|---|---|
| Selling Pressure Timeline | Recharts AreaChart | Shows pressure trajectory with confidence intervals and lock-up reference line |
| Ownership Concentration | Recharts BarChart (horizontal) | Ranks institutional holders by stake; color-encodes concentration risk |
| Monte Carlo Distribution | Recharts ComposedChart | Shows outcome distribution with percentile chips (P5–P95) |
| Agent Timeline | Recharts ComposedChart | Dual-axis: agents selling (bars) + volume (area line) |
| Contagion Network | D3 force-directed | Interactive graph showing IPO → peer spillover relationships; draggable nodes |

### Chart Design Principles
1. **Recharts** for all time-series and statistical charts — responsive, composable, tooltip-native
2. **D3** for the network graph only — force simulation requires D3's layout engine
3. **Color encoding** is consistent across all charts: azure = neutral data, risk colors = risk levels
4. **Tooltips** use `font-mono` and dark surface backgrounds to match the terminal aesthetic
5. **No decorative charts** — every visual maps directly to an analytical question

---

## Data Flow

```
Backend API (FastAPI :8000)
    ↓  next.config.js rewrites /api/* → backend
React Query (cache layer)
    ↓  hooks/useAnalytics.ts, hooks/useSimulation.ts
Service functions
    ↓  services/api_client.ts (Axios)
Components
    ↓  props typed with types/index.ts
UI
```

React Query handles:
- Caching with 30s stale time
- Background refetch on window focus (disabled for analytics stability)
- Optimistic updates after mutation (analysis results cached on run)

---

## Quick Start

```bash
cd frontend
npm install
npm run dev
# → http://localhost:3000
```

Requires backend running at `http://localhost:8000` (or set `NEXT_PUBLIC_API_URL`).

### With Docker (full stack)
```bash
# From project root
docker-compose up --build
# Frontend: http://localhost:3000
# Backend API: http://localhost:8000
# API Docs: http://localhost:8000/docs
```

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `NEXT_PUBLIC_API_URL` | `http://localhost:8000` | Backend API base URL |

---

## Performance Notes

- Heavy D3 network component uses `useEffect` cleanup to stop force simulation on unmount
- `useMemo` used in chart data transforms to avoid recomputing on every render
- Charts are client components (`'use client'`) — server renders layout shell only
- React Query deduplicates concurrent requests for the same IPO analysis
