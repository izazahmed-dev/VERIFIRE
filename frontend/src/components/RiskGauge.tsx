import { useEffect, useState } from 'react';
import type { Severity, Verdict } from '../types/api';

export const VERDICT_META: Record<
  Verdict,
  {
    label: string;
    hex: string;
    textClass: string;
    bgClass: string;
    borderClass: string;
    barClass: string;
    dotClass: string;
    description: string;
  }
> = {
  LOW_RISK: {
    label: 'LOW RISK',
    hex: '#10B981',
    textClass: 'text-emerald-400',
    bgClass: 'bg-emerald-500/10',
    borderClass: 'border-emerald-500/35',
    barClass: 'bg-emerald-500',
    dotClass: 'bg-emerald-400',
    description: 'Consistent with legitimate hiring patterns; standard verification advised.',
  },
  MODERATE_CAUTION: {
    label: 'MODERATE CAUTION',
    hex: '#F59E0B',
    textClass: 'text-amber-400',
    bgClass: 'bg-amber-500/10',
    borderClass: 'border-amber-500/35',
    barClass: 'bg-amber-500',
    dotClass: 'bg-amber-400',
    description: 'Mixed signals or missing recruiter provenance; verify independently.',
  },
  HIGH_RISK: {
    label: 'HIGH RISK',
    hex: '#F97316',
    textClass: 'text-orange-400',
    bgClass: 'bg-orange-500/10',
    borderClass: 'border-orange-500/35',
    barClass: 'bg-orange-500',
    dotClass: 'bg-orange-400',
    description: 'Multiple strong fraud indicators detected; do not share sensitive data or pay fees.',
  },
  CRITICAL_SCAM: {
    label: 'CRITICAL SCAM',
    hex: '#EF4444',
    textClass: 'text-red-400',
    bgClass: 'bg-red-500/10',
    borderClass: 'border-red-500/40',
    barClass: 'bg-red-500',
    dotClass: 'bg-red-500',
    description: 'High-confidence fraudulent pattern (fee trap, off-platform funnel, or impersonation).',
  },
};

export const SEVERITY_META: Record<
  Severity,
  {
    label: string;
    hex: string;
    textClass: string;
    bgClass: string;
    borderClass: string;
    barClass: string;
    highlightClass: string;
  }
> = {
  low: {
    label: 'LOW',
    hex: '#10B981',
    textClass: 'text-emerald-400',
    bgClass: 'bg-emerald-500/10',
    borderClass: 'border-emerald-500/30',
    barClass: 'bg-emerald-500',
    highlightClass:
      'bg-emerald-500/15 border-b-2 border-emerald-400/70 text-emerald-200 hover:bg-emerald-500/25',
  },
  medium: {
    label: 'MEDIUM',
    hex: '#F59E0B',
    textClass: 'text-amber-400',
    bgClass: 'bg-amber-500/10',
    borderClass: 'border-amber-500/35',
    barClass: 'bg-amber-500',
    highlightClass:
      'bg-amber-500/20 border-b-2 border-amber-400 text-amber-100 hover:bg-amber-500/30',
  },
  high: {
    label: 'HIGH',
    hex: '#F97316',
    textClass: 'text-orange-400',
    bgClass: 'bg-orange-500/15',
    borderClass: 'border-orange-500/40',
    barClass: 'bg-orange-500',
    highlightClass:
      'bg-orange-500/20 border-b-2 border-orange-400 text-orange-100 hover:bg-orange-500/35',
  },
  critical: {
    label: 'CRITICAL',
    hex: '#EF4444',
    textClass: 'text-red-400',
    bgClass: 'bg-red-500/15',
    borderClass: 'border-red-500/45',
    barClass: 'bg-red-500',
    highlightClass:
      'bg-red-500/25 border-b-2 border-red-400 text-red-100 hover:bg-red-500/40',
  },
};

interface RiskGaugeProps {
  score: number;
  verdict: Verdict;
  confidence: number;
  inferenceMs: number;
  engine: string;
}

export function RiskGauge({
  score,
  verdict,
  confidence,
  inferenceMs,
  engine,
}: RiskGaugeProps) {
  const clampedScore = Math.max(0, Math.min(100, score));
  const [animatedScore, setAnimatedScore] = useState(clampedScore);

  useEffect(() => {
    const startVal = animatedScore;
    const targetVal = clampedScore;
    if (Math.abs(targetVal - startVal) < 0.05) {
      setAnimatedScore(targetVal);
      return;
    }

    let rafId = 0;
    const duration = 520;
    const startTime = performance.now();

    const tick = (now: number) => {
      const elapsed = now - startTime;
      const t = Math.min(1, elapsed / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      setAnimatedScore(startVal + (targetVal - startVal) * eased);
      if (t < 1) {
        rafId = requestAnimationFrame(tick);
      }
    };

    rafId = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(rafId);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [clampedScore]);

  const meta = VERDICT_META[verdict];

  // 240-degree arc geometry (from 150deg to 390deg)
  const cx = 110;
  const cy = 104;
  const radius = 82;
  const circumference = 2 * Math.PI * radius;
  const arcFraction = 240 / 360;
  const arcLength = circumference * arcFraction;
  const filledLength = arcLength * (animatedScore / 100);

  const thresholds = [0, 25, 55, 80, 100];

  return (
    <div className="flex flex-col items-center">
      <div className="relative flex h-[196px] w-[220px] items-center justify-center">
        <svg viewBox="0 0 220 196" className="h-full w-full overflow-visible">
          <defs>
            <filter id="verifire-glow" x="-20%" y="-20%" width="140%" height="140%">
              <feGaussianBlur stdDeviation="3" result="blur" />
              <feMerge>
                <feMergeNode in="blur" />
                <feMergeNode in="SourceGraphic" />
              </feMerge>
            </filter>
          </defs>

          {/* Threshold ticks */}
          {thresholds.map((val) => {
            const angleDeg = 150 + (val / 100) * 240;
            const rad = (angleDeg * Math.PI) / 180;
            const rInner = radius - 12;
            const rOuter = radius + 10;
            const rLabel = radius + 21;
            const x1 = cx + rInner * Math.cos(rad);
            const y1 = cy + rInner * Math.sin(rad);
            const x2 = cx + rOuter * Math.cos(rad);
            const y2 = cy + rOuter * Math.sin(rad);
            const lx = cx + rLabel * Math.cos(rad);
            const ly = cy + rLabel * Math.sin(rad);

            return (
              <g key={val}>
                <line
                  x1={x1}
                  y1={y1}
                  x2={x2}
                  y2={y2}
                  stroke="#374151"
                  strokeWidth="1.5"
                />
                <text
                  x={lx}
                  y={ly}
                  textAnchor="middle"
                  dominantBaseline="middle"
                  className="fill-slate-500 font-mono text-[9px]"
                >
                  {val}
                </text>
              </g>
            );
          })}

          {/* Track arc */}
          <circle
            cx={cx}
            cy={cy}
            r={radius}
            fill="none"
            stroke="#1F2937"
            strokeWidth="12"
            strokeLinecap="round"
            strokeDasharray={`${arcLength} ${circumference}`}
            transform={`rotate(150 ${cx} ${cy})`}
          />

          {/* Active risk arc */}
          <circle
            cx={cx}
            cy={cy}
            r={radius}
            fill="none"
            stroke={meta.hex}
            strokeWidth="12"
            strokeLinecap="round"
            strokeDasharray={`${filledLength} ${circumference}`}
            transform={`rotate(150 ${cx} ${cy})`}
            filter="url(#verifire-glow)"
          />
        </svg>

        {/* Center numerical readout */}
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center pt-3">
          <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-400">
            RISK INDEX
          </span>
          <div className="mt-0.5 flex items-baseline gap-1 font-mono">
            <span className={`text-4xl font-bold tracking-tight ${meta.textClass}`}>
              {animatedScore.toFixed(1)}
            </span>
            <span className="text-xs text-slate-500">/100</span>
          </div>
          <span
            className={`mt-2 rounded border px-2.5 py-0.5 font-mono text-[11px] font-semibold tracking-wider ${meta.bgClass} ${meta.borderClass} ${meta.textClass}`}
          >
            {verdict}
          </span>
        </div>
      </div>

      <p className="mt-1 max-w-xs text-center text-xs text-slate-400">
        {meta.description}
      </p>

      {/* Monospace Telemetry Pills */}
      <div className="mt-4 grid w-full grid-cols-3 gap-2">
        <div className="rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-2 text-center">
          <div className="font-mono text-[10px] uppercase text-slate-500">
            Confidence
          </div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-slate-100">
            {(confidence * 100).toFixed(1)}%
          </div>
        </div>
        <div className="rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-2 text-center">
          <div className="font-mono text-[10px] uppercase text-slate-500">
            Latency
          </div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-emerald-400">
            {inferenceMs.toFixed(2)} ms
          </div>
        </div>
        <div className="rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-2 text-center">
          <div className="font-mono text-[10px] uppercase text-slate-500">
            Engine
          </div>
          <div
            className="mt-0.5 truncate font-mono text-xs font-semibold text-slate-200"
            title={engine}
          >
            {engine.replace('Classifier', '')}
          </div>
        </div>
      </div>
    </div>
  );
}
