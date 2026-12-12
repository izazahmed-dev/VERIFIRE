import { useState } from 'react';
import type { ThresholdSensitivityRow } from '../types/api';

interface ThresholdCurveChartProps {
  rows: ThresholdSensitivityRow[];
  optimalThreshold: number;
}

export function ThresholdCurveChart({
  rows,
  optimalThreshold,
}: ThresholdCurveChartProps) {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  if (rows.length === 0) return null;

  const width = 460;
  const height = 190;
  const padL = 36;
  const padR = 16;
  const padT = 14;
  const padB = 26;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const xFor = (idx: number) =>
    padL + (idx / Math.max(1, rows.length - 1)) * plotW;
  const yFor = (val: number) =>
    padT + (1 - Math.max(0, Math.min(1, val))) * plotH;

  const buildPath = (getter: (r: ThresholdSensitivityRow) => number) =>
    rows
      .map(
        (r, i) =>
          `${i === 0 ? 'M' : 'L'} ${xFor(i).toFixed(1)} ${yFor(getter(r)).toFixed(1)}`,
      )
      .join(' ');

  const optIdx = rows.findIndex(
    (r) => Math.abs(r.threshold - optimalThreshold) < 0.055,
  );
  const activeRow =
    hoveredIdx !== null
      ? rows[hoveredIdx]
      : optIdx >= 0
        ? rows[optIdx]
        : rows[0];

  return (
    <div className="mb-3 rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2 font-mono text-[10px]">
        <div className="flex items-center gap-3">
          <span className="inline-flex items-center gap-1 text-emerald-400">
            <span className="h-1.5 w-3 rounded bg-emerald-400" />
            F1
          </span>
          <span className="inline-flex items-center gap-1 text-sky-400">
            <span className="h-1.5 w-3 rounded bg-sky-400" />
            Precision
          </span>
          <span className="inline-flex items-center gap-1 text-amber-400">
            <span className="h-1.5 w-3 rounded bg-amber-400" />
            Recall
          </span>
          <span className="inline-flex items-center gap-1 text-red-400">
            <span className="h-1.5 w-3 rounded bg-red-400" />
            FPR
          </span>
        </div>
        <span className="text-slate-300">
          t={activeRow.threshold.toFixed(1)} • F1={activeRow.f1.toFixed(3)} •
          FPR={(activeRow.fpr * 100).toFixed(1)}%
        </span>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="w-full"
        role="img"
        aria-label="Threshold Sensitivity Curve"
      >
        {[0, 0.25, 0.5, 0.75, 1.0].map((tick) => {
          const y = yFor(tick);
          return (
            <g key={tick}>
              <line
                x1={padL}
                y1={y}
                x2={width - padR}
                y2={y}
                stroke="#1F2937"
                strokeWidth="1"
              />
              <text
                x={padL - 5}
                y={y + 3}
                textAnchor="end"
                className="fill-slate-500 font-mono text-[9px]"
              >
                {Math.round(tick * 100)}%
              </text>
            </g>
          );
        })}

        {optIdx >= 0 && (
          <line
            x1={xFor(optIdx)}
            y1={padT}
            x2={xFor(optIdx)}
            y2={height - padB}
            stroke="#10B981"
            strokeOpacity="0.45"
            strokeDasharray="3 3"
          />
        )}

        <path
          d={buildPath((r) => r.precision)}
          fill="none"
          stroke="#38BDF8"
          strokeWidth="1.8"
        />
        <path
          d={buildPath((r) => r.recall)}
          fill="none"
          stroke="#F59E0B"
          strokeWidth="1.8"
        />
        <path
          d={buildPath((r) => r.f1)}
          fill="none"
          stroke="#10B981"
          strokeWidth="2.2"
        />
        <path
          d={buildPath((r) => r.fpr)}
          fill="none"
          stroke="#EF4444"
          strokeWidth="1.5"
          strokeDasharray="4 2"
        />

        {rows.map((r, idx) => (
          <g
            key={r.threshold}
            onMouseEnter={() => setHoveredIdx(idx)}
            onMouseLeave={() => setHoveredIdx(null)}
            className="cursor-pointer"
          >
            <rect
              x={xFor(idx) - plotW / (rows.length * 2)}
              y={padT}
              width={plotW / rows.length}
              height={plotH}
              fill="transparent"
            />
            <circle cx={xFor(idx)} cy={yFor(r.f1)} r="3" fill="#10B981" />
            <text
              x={xFor(idx)}
              y={height - 8}
              textAnchor="middle"
              className="fill-slate-500 font-mono text-[9px]"
            >
              {r.threshold.toFixed(1)}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}
