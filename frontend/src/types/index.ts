export interface IPO {
  id: string;
  ticker: string;
  company_name: string;
  ipo_date: string;
  offer_price: number;
  shares_offered: number;
  exchange: string | null;
  sector: string | null;
  status: 'pending' | 'active' | 'completed' | 'cancelled';
  created_at: string;
  holders?: Holder[];
}

export interface Holder {
  id: string;
  ipo_id: string;
  institution_name: string;
  shares_held: number;
  percent_ownership: number;
  avg_cost_basis: number | null;
  lockup_expiry: string | null;
  holder_type: string | null;
  is_insider: boolean;
}

export interface AnalysisResult {
  session_id: string;
  ipo_id: string;
  status: string;
  hpi: number | null;
  fragility_index: number | null;
  contagion_risk: number | null;
  supply_shock_index: number | null;
  temporal_forecast: ForecastPoint[] | null;
  created_at: string | null;
}

export interface ForecastPoint {
  day: number;
  predicted_pressure: number;
  ci_low?: number;
  ci_high?: number;
}

export interface SimulationResult {
  simulation_id: string;
  ipo_id: string;
  simulation_type: 'monte_carlo' | 'agent';
  status: 'pending' | 'running' | 'completed' | 'failed';
  celery_task_id: string | null;
  parameters: Record<string, unknown>;
  summary: Record<string, unknown> | null;
  percentiles: Record<string, number> | null;
  selling_timeline: SellingTimelinePoint[] | null;
  created_at: string;
  completed_at: string | null;
}

export interface SellingTimelinePoint {
  day: number;
  agents_selling: number;
  volume_sold: number;
}

export interface ScenarioResult {
  scenario_id: string;
  ipo_id: string;
  scenario_type: string;
  status: string;
  result_metrics: {
    hpi: number;
    fragility_index: number;
    contagion_risk: number;
    delta_metrics: Record<string, number>;
    narrative: string;
  } | null;
  created_at: string;
}

export type RiskLevel = 'low' | 'medium' | 'high' | 'critical';

export function getRiskLevel(value: number): RiskLevel {
  if (value < 30) return 'low';
  if (value < 55) return 'medium';
  if (value < 75) return 'high';
  return 'critical';
}

export function getRiskColor(level: RiskLevel): string {
  const map: Record<RiskLevel, string> = {
    low: '#10b981',
    medium: '#f59e0b',
    high: '#ef4444',
    critical: '#dc2626',
  };
  return map[level];
}
