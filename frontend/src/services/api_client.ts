import axios from 'axios';
import type { IPO, AnalysisResult, SimulationResult, ScenarioResult } from '@/types';

const api = axios.create({
  baseURL: process.env.NEXT_PUBLIC_API_URL || 'http://localhost:8000',
  timeout: 30_000,
  headers: { 'Content-Type': 'application/json' },
});

api.interceptors.response.use(
  (res) => res,
  (err) => {
    const message = err.response?.data?.detail || err.response?.data?.message || err.message;
    return Promise.reject(new Error(message));
  }
);

// ── IPOs ──────────────────────────────────────────────────────
export const ipoApi = {
  list: (skip = 0, limit = 50) =>
    api.get<IPO[]>('/api/ipos', { params: { skip, limit } }).then((r) => r.data),

  get: (id: string) =>
    api.get<IPO>(`/api/ipos/${id}`).then((r) => r.data),

  create: (payload: Partial<IPO>) =>
    api.post<IPO>('/api/ipos', payload).then((r) => r.data),
};

// ── Analysis ──────────────────────────────────────────────────
export const analysisApi = {
  run: (ipo_id: string, include_forecast = true, forecast_horizon_days = 90) =>
    api.post<AnalysisResult>('/api/analysis/run', { ipo_id, include_forecast, forecast_horizon_days }).then((r) => r.data),

  latestForIpo: (ipo_id: string) =>
    api.get<AnalysisResult>(`/api/analysis/ipos/${ipo_id}/latest`).then((r) => r.data),
};

// ── Simulations ───────────────────────────────────────────────
export const simulationApi = {
  monteCarlo: (ipo_id: string, num_simulations = 1000, horizon_days = 90) =>
    api
      .post<{ simulation_id: string; status: string; summary?: Record<string, unknown>; percentiles?: Record<string, number> }>(
        '/api/simulation/montecarlo',
        { ipo_id, num_simulations, horizon_days, run_async: false }
      )
      .then((r) => r.data),

  agents: (ipo_id: string, num_agents = 100) =>
    api
      .post<{ simulation_id: string; status: string; selling_timeline?: unknown[] }>(
        '/api/simulation/agents',
        { ipo_id, num_agents, run_async: false }
      )
      .then((r) => r.data),

  get: (sim_id: string) =>
    api.get<SimulationResult>(`/api/simulation/${sim_id}`).then((r) => r.data),

  listForIpo: (ipo_id: string) =>
    api.get<SimulationResult[]>(`/api/simulation/ipo/${ipo_id}`).then((r) => r.data),
};

// ── Scenarios ─────────────────────────────────────────────────
export const scenarioApi = {
  run: (payload: {
    ipo_id: string;
    name: string;
    description?: string;
    scenario_type: string;
    parameters: Record<string, unknown>;
  }) => api.post<ScenarioResult>('/api/scenario/run', payload).then((r) => r.data),

  get: (scenario_id: string) =>
    api.get<ScenarioResult>(`/api/scenario/${scenario_id}`).then((r) => r.data),
};

export default api;
