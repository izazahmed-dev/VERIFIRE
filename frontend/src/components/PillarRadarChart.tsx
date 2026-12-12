import { useState } from 'react';
import type { PillarScore, Verdict } from '../types/api';
import { SEVERITY_META, VERDICT_META } from './RiskGauge';

interface PillarRadarChartProps {
  pillars: PillarScore[];
  verdict: Verdict;
}

const SHORT_LABELS: Record<string, string> = {
  'Fee & Financial Trap': 'Fee Trap',
  'Recruiter Identity': 'Identity',
  'Compensation Realism': 'Compensation',
  'Off-Platform & Urgency': 'Off-Platform',
  'Linguistic Patterns': 'Linguistic',
};

export function PillarRadarChart({ pillars, verdict }: PillarRadarChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  if (pillars.length !== 5) return null;

  const cx = 150;
  const cy = 128;
  const maxR = 78;
  const levels = [25, 50, 75, 100];
  const verdictMeta = VERDICT_META[verdict];

  const pointAt = (idx: number, pct: number) => {
    const angle = (-Math.PI / 2) + (idx * 2 * Math.PI) / 5;
    const r = (Math.max(0, Math.min(100, pct)) / 100) * maxR;
    return {
      x: cx + r * Math.cos(angle),
      y: cy + r * Math.sin(angle),
    };
  };

  const polygonPoints = pillars
    .map((p, idx) => {
      const pt = pointAt(idx, Math.max(6, p.score));
      return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
    })
    .join(' ');

  const activePillar = hoveredIdx !== null ? pillars[hoveredIdx] : null;

  return (
    <div className="flex flex-col items-center rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3">
      <div className="mb-1 flex w-full items-center justify-between font-mono text-[10px] uppercase tracking-wider text-slate-400">
        <span>5-Axis Risk Fingerprint</span>
        <span style={{ color: verdictMeta.hex }}>{verdictMeta.label}</span>
      </div>

      <svg
        viewBox="0 0 300 250"
        className="h-52 w-full max-w-[290px]"
        role="img"
        aria-label="5-Axis Forensic Risk Radar"
      >
        {/* Concentric pentagon grid rings */}
        {levels.map((lvl) => {
          const pts = pillars
            .map((_, idx) => {
              const pt = pointAt(idx, lvl);
              return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`;
            })
            .join(' ');
          return (
            <polygon
              key={lvl}
              points={pts}
              fill="none"
              stroke="#1F2937"
              strokeWidth={lvl === 100 ? '1.3' : '1'}
              strokeDasharray={lvl === 50 ? '3 3' : undefined}
            />
          );
        })}

        {/* Axis spokes + labels */}
        {pillars.map((pillar, idx) => {
          const outer = pointAt(idx, 100);
          const labelPt = pointAt(idx, 124);
          const textAnchor =
            Math.abs(labelPt.x - cx) < 12
              ? 'middle'
              : labelPt.x > cx
                ? 'start'
                : 'end';
          return (
            <g key={pillar.name}>
              <line
                x1={cx}
                y1={cy}
                x2={outer.x}
                y2={outer.y}
                stroke="#1F2937"
                strokeWidth="1"
              />
              <text
                x={labelPt.x}
                y={labelPt.y}
                textAnchor={textAnchor}
                dominantBaseline="middle"
                className="fill-slate-400 font-mono text-[10px]"
              >
                {SHORT_LABELS[pillar.name] ?? pillar.name}
              </text>
            </g>
          );
        })}

        {/* Risk polygon */}
        <polygon
          points={polygonPoints}
          fill={verdictMeta.hex}
          fillOpacity="0.2"
          stroke={verdictMeta.hex}
          strokeWidth="2"
          strokeLinejoin="round"
        />

        {/* Interactive vertices */}
        {pillars.map((pillar, idx) => {
          const pt = pointAt(idx, Math.max(6, pillar.score));
          const sev = SEVERITY_META[pillar.severity];
          const isHovered = hoveredIdx === idx;
          return (
            <g
              key={pillar.name}
              className="cursor-pointer"
              onMouseEnter={() => setHoveredIdx(idx)}
              onMouseLeave={() => setHoveredIdx(null)}
            >
              <circle cx={pt.x} cy={pt.y} r="10" fill="transparent" />
              <circle
                cx={pt.x}
                cy={pt.y}
                r={isHovered ? '5' : '3.6'}
                fill={sev.hex}
                stroke="#0B0F17"
                strokeWidth="1.5"
              />
            </g>
          );
        })}
      </svg>

      <div className="mt-1 min-h-[20px] w-full text-center font-mono text-[11px] text-slate-400">
        {activePillar ? (
          <span>
            <strong className="text-slate-100">{activePillar.name}:</strong>{' '}
            <span className={SEVERITY_META[activePillar.severity].textClass}>
              {activePillar.score.toFixed(1)}/100
            </span>
          </span>
        ) : (
          <span>Hover radar vertices to inspect pillar intensity</span>
        )}
      </div>
    </div>
  );
}
