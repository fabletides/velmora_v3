import { useMutation, useQuery } from '@tanstack/react-query';
import { simulationApi, scenarioApi } from '@/services/api_client';

export function useMonteCarloSimulation() {
  return useMutation({
    mutationFn: ({ ipo_id, num_simulations = 1000, horizon_days = 90 }: {
      ipo_id: string;
      num_simulations?: number;
      horizon_days?: number;
    }) => simulationApi.monteCarlo(ipo_id, num_simulations, horizon_days),
  });
}

export function useAgentSimulation() {
  return useMutation({
    mutationFn: ({ ipo_id, num_agents = 100 }: { ipo_id: string; num_agents?: number }) =>
      simulationApi.agents(ipo_id, num_agents),
  });
}

export function useSimulationsForIpo(ipo_id: string) {
  return useQuery({
    queryKey: ['simulations', ipo_id],
    queryFn: () => simulationApi.listForIpo(ipo_id),
    enabled: !!ipo_id,
    staleTime: 30_000,
  });
}

export function useRunScenario() {
  return useMutation({
    mutationFn: scenarioApi.run,
  });
}
