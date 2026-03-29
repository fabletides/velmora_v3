import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { ipoApi, analysisApi } from '@/services/api_client';

export function useIPOs() {
  return useQuery({
    queryKey: ['ipos'],
    queryFn: () => ipoApi.list(),
    staleTime: 30_000,
  });
}

export function useIPO(id: string) {
  return useQuery({
    queryKey: ['ipo', id],
    queryFn: () => ipoApi.get(id),
    enabled: !!id,
    staleTime: 30_000,
  });
}

export function useLatestAnalysis(ipo_id: string) {
  return useQuery({
    queryKey: ['analysis', 'latest', ipo_id],
    queryFn: () => analysisApi.latestForIpo(ipo_id),
    enabled: !!ipo_id,
    staleTime: 60_000,
    retry: false,
  });
}

export function useRunAnalysis() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: ({ ipo_id }: { ipo_id: string }) => analysisApi.run(ipo_id),
    onSuccess: (data) => {
      qc.setQueryData(['analysis', 'latest', data.ipo_id], data);
    },
  });
}
