'use client';
import React, { useEffect, useRef } from 'react';
import * as d3 from 'd3';
import { Card } from '@/components/ui';
import { SectionHeader } from '@/components/ui/SectionHeader';

interface Node {
  id: string;
  label: string;
  risk: number; // 0-100
  size: number;
}

interface Link {
  source: string;
  target: string;
  strength: number;
}

interface Props {
  spilloverMap?: Record<string, number>;
  ipoTicker?: string;
  contagionRisk?: number;
}

function buildGraphData(spilloverMap: Record<string, number>, ipoTicker: string, contagionRisk: number) {
  const nodes: Node[] = [
    { id: 'ipo', label: ipoTicker, risk: contagionRisk, size: 20 },
    ...Object.entries(spilloverMap).map(([ticker, risk]) => ({
      id: ticker,
      label: ticker,
      risk: risk * 100,
      size: 12 + risk * 8,
    })),
  ];
  const links: Link[] = Object.entries(spilloverMap).map(([ticker, strength]) => ({
    source: 'ipo',
    target: ticker,
    strength,
  }));
  return { nodes, links };
}

export function ContagionNetwork({ spilloverMap = {}, ipoTicker = 'IPO', contagionRisk = 44 }: Props) {
  const svgRef = useRef<SVGSVGElement>(null);

  // Ensure there's always some data
  const map = Object.keys(spilloverMap).length > 0
    ? spilloverMap
    : { 'PEER1': 0.32, 'PEER2': 0.19, 'PEER3': 0.11, 'PEER4': 0.08 };

  useEffect(() => {
    if (!svgRef.current) return;
    const { nodes, links } = buildGraphData(map, ipoTicker, contagionRisk);

    const W = svgRef.current.clientWidth || 400;
    const H = 260;

    const svg = d3.select(svgRef.current)
      .attr('width', W)
      .attr('height', H);

    svg.selectAll('*').remove();

    const riskColor = (r: number) =>
      r > 70 ? '#ef4444' : r > 40 ? '#f59e0b' : '#10b981';

    const sim = d3.forceSimulation(nodes as any)
      .force('link', d3.forceLink(links as any).id((d: any) => d.id).distance(90).strength(0.6))
      .force('charge', d3.forceManyBody().strength(-200))
      .force('center', d3.forceCenter(W / 2, H / 2))
      .force('collision', d3.forceCollide().radius((d: any) => d.size + 10));

    // Glow filter
    const defs = svg.append('defs');
    const filter = defs.append('filter').attr('id', 'glow');
    filter.append('feGaussianBlur').attr('stdDeviation', '3').attr('result', 'coloredBlur');
    const feMerge = filter.append('feMerge');
    feMerge.append('feMergeNode').attr('in', 'coloredBlur');
    feMerge.append('feMergeNode').attr('in', 'SourceGraphic');

    const link = svg.append('g')
      .selectAll('line')
      .data(links)
      .join('line')
      .attr('stroke', '#1e2638')
      .attr('stroke-width', (d) => d.strength * 4)
      .attr('stroke-opacity', 0.8);

    const node = svg.append('g')
      .selectAll('g')
      .data(nodes)
      .join('g')
      .call(d3.drag<any, any>()
        .on('start', (event, d: any) => { if (!event.active) sim.alphaTarget(0.3).restart(); d.fx = d.x; d.fy = d.y; })
        .on('drag', (event, d: any) => { d.fx = event.x; d.fy = event.y; })
        .on('end', (event, d: any) => { if (!event.active) sim.alphaTarget(0); d.fx = null; d.fy = null; })
      );

    node.append('circle')
      .attr('r', (d) => d.size)
      .attr('fill', (d) => riskColor(d.risk) + '22')
      .attr('stroke', (d) => riskColor(d.risk))
      .attr('stroke-width', (d) => d.id === 'ipo' ? 2 : 1)
      .attr('filter', (d) => d.id === 'ipo' ? 'url(#glow)' : '');

    node.append('text')
      .text((d) => d.label)
      .attr('text-anchor', 'middle')
      .attr('dominant-baseline', 'middle')
      .attr('fill', (d) => d.id === 'ipo' ? '#e2e8f4' : '#8892a4')
      .attr('font-size', (d) => d.id === 'ipo' ? 11 : 10)
      .attr('font-family', 'var(--font-mono)')
      .attr('font-weight', (d) => d.id === 'ipo' ? '600' : '400');

    node.append('title').text((d) => `${d.label}\nRisk: ${d.risk.toFixed(1)}`);

    sim.on('tick', () => {
      link
        .attr('x1', (d: any) => d.source.x)
        .attr('y1', (d: any) => d.source.y)
        .attr('x2', (d: any) => d.target.x)
        .attr('y2', (d: any) => d.target.y);
      node.attr('transform', (d: any) => `translate(${d.x},${d.y})`);
    });

    return () => { sim.stop(); };
  }, [map, ipoTicker, contagionRisk]);

  return (
    <Card className="h-full">
      <SectionHeader
        title="Contagion Network"
        subtitle="Institutional spillover relationships — drag nodes to explore"
      />
      <div className="overflow-hidden rounded-md bg-surface-0">
        <svg ref={svgRef} className="w-full" style={{ height: 260 }} />
      </div>
      <div className="mt-3 flex gap-4 text-xs text-ink-dim">
        <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-risk-low" />Low risk</span>
        <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-risk-mid" />Medium</span>
        <span className="flex items-center gap-1.5"><span className="h-2 w-2 rounded-full bg-risk-high" />High risk</span>
      </div>
    </Card>
  );
}
