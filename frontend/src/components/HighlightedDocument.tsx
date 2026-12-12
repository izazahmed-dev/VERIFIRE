import { useEffect, useMemo, useState } from 'react';
import { AlertTriangle, Crosshair, Eye } from 'lucide-react';
import type { HighlightSpan } from '../types/api';
import { SEVERITY_META } from './RiskGauge';

interface HighlightedDocumentProps {
  description: string;
  highlights: HighlightSpan[];
  isStale?: boolean;
}

interface TextSegment {
  key: string;
  text: string;
  span: HighlightSpan | null;
  spanIndex: number;
}

export function HighlightedDocument({
  description,
  highlights,
  isStale = false,
}: HighlightedDocumentProps) {
  const [pinnedIndex, setPinnedIndex] = useState<number | null>(null);
  const [hoveredIndex, setHoveredIndex] = useState<number | null>(null);

  // Reset pinned highlight when new highlights arrive
  useEffect(() => {
    setPinnedIndex(highlights.length > 0 ? 0 : null);
    setHoveredIndex(null);
  }, [description, highlights]);

  const validSpans = useMemo(() => {
    const clean = highlights
      .filter(
        (h) =>
          Number.isInteger(h.start) &&
          Number.isInteger(h.end) &&
          h.start >= 0 &&
          h.end > h.start &&
          h.end <= description.length &&
          description.slice(h.start, h.end) === h.phrase,
      )
      .sort((a, b) => a.start - b.start);

    // Ensure strictly non-overlapping spans for safe rendering
    const nonOverlapping: HighlightSpan[] = [];
    let cursor = 0;
    for (const h of clean) {
      if (h.start >= cursor) {
        nonOverlapping.push(h);
        cursor = h.end;
      }
    }
    return nonOverlapping;
  }, [description, highlights]);

  const segments = useMemo<TextSegment[]>(() => {
    if (!description) return [];
    if (validSpans.length === 0) {
      return [{ key: 'plain-0', text: description, span: null, spanIndex: -1 }];
    }

    const out: TextSegment[] = [];
    let cursor = 0;

    validSpans.forEach((span, idx) => {
      if (span.start > cursor) {
        out.push({
          key: `plain-${cursor}`,
          text: description.slice(cursor, span.start),
          span: null,
          spanIndex: -1,
        });
      }
      out.push({
        key: `span-${span.start}-${span.end}`,
        text: description.slice(span.start, span.end),
        span,
        spanIndex: idx,
      });
      cursor = span.end;
    });

    if (cursor < description.length) {
      out.push({
        key: `plain-tail-${cursor}`,
        text: description.slice(cursor),
        span: null,
        spanIndex: -1,
      });
    }

    return out;
  }, [description, validSpans]);

  const activeIndex = hoveredIndex !== null ? hoveredIndex : pinnedIndex;
  const activeSpan =
    activeIndex !== null && validSpans[activeIndex]
      ? validSpans[activeIndex]
      : null;

  return (
    <div className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Crosshair className="h-4 w-4 text-emerald-400" />
          <h3 className="text-sm font-semibold tracking-tight text-slate-100">
            Interactive Forensic Evidence Document
          </h3>
        </div>
        <div className="flex items-center gap-2 font-mono text-xs">
          <span className="rounded border border-[#1F2937] bg-[#0B0F17] px-2 py-0.5 text-slate-300">
            {validSpans.length} span{validSpans.length === 1 ? '' : 's'} flagged
          </span>
          <span className="text-slate-500">Click or hover a highlight</span>
        </div>
      </div>

      {isStale && (
        <div className="mb-3 flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-300">
          <AlertTriangle className="h-4 w-4 shrink-0 text-amber-400" />
          <span>
            Description was edited after the last scan. Showing the exact analyzed
            text snapshot — click <strong>Run Forensic Audit</strong> to refresh.
          </span>
        </div>
      )}

      {/* Document body with exact slice highlighting */}
      <div className="max-h-72 overflow-y-auto whitespace-pre-wrap rounded-lg border border-[#1F2937] bg-[#0B0F17] p-4 font-mono text-xs leading-relaxed text-slate-300 sm:text-[13px]">
        {segments.length === 0 ? (
          <span className="text-slate-500">No description text provided.</span>
        ) : (
          segments.map((seg) => {
            if (!seg.span) {
              return <span key={seg.key}>{seg.text}</span>;
            }
            const sev = SEVERITY_META[seg.span.severity];
            const isSelected = activeIndex === seg.spanIndex;
            return (
              <button
                key={seg.key}
                type="button"
                onMouseEnter={() => setHoveredIndex(seg.spanIndex)}
                onMouseLeave={() => setHoveredIndex(null)}
                onClick={() => setPinnedIndex(seg.spanIndex)}
                className={`inline rounded px-1 py-0.5 text-left font-mono transition ${sev.highlightClass} ${
                  isSelected ? 'ring-1 ring-slate-200/80 ring-offset-1 ring-offset-[#0B0F17]' : ''
                }`}
                title={`${seg.span.pillar} (${seg.span.severity.toUpperCase()}): ${seg.span.reason}`}
              >
                {seg.text}
              </button>
            );
          })
        )}
      </div>

      {/* Selected Span Inspector Popover / Panel */}
      {activeSpan ? (
        <div className="mt-3 rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`rounded border px-2 py-0.5 font-mono text-[10px] font-semibold uppercase ${SEVERITY_META[activeSpan.severity].bgClass} ${SEVERITY_META[activeSpan.severity].borderClass} ${SEVERITY_META[activeSpan.severity].textClass}`}
              >
                {SEVERITY_META[activeSpan.severity].label}
              </span>
              <span className="rounded border border-[#1F2937] bg-[#111827] px-2 py-0.5 font-mono text-[11px] text-slate-200">
                {activeSpan.pillar}
              </span>
            </div>
            <span className="font-mono text-[11px] text-slate-500">
              offset [{activeSpan.start}:{activeSpan.end}]
            </span>
          </div>
          <div className="mt-2 flex flex-col gap-1">
            <div className="font-mono text-xs text-slate-100">
              <span className="text-slate-500">Matched phrase: </span>
              <span className="rounded bg-slate-800 px-1.5 py-0.5 text-slate-100">
                &ldquo;{activeSpan.phrase}&rdquo;
              </span>
            </div>
            <p className="text-xs text-slate-300">{activeSpan.reason}</p>
          </div>
        </div>
      ) : (
        <div className="mt-3 flex items-center gap-2 rounded-lg border border-[#1F2937] bg-[#0B0F17] px-3 py-2 text-xs text-slate-400">
          <Eye className="h-3.5 w-3.5 text-emerald-400" />
          <span>No suspicious textual phrases matched deterministic forensic patterns.</span>
        </div>
      )}

      {/* Quick jump chips for all flagged spans */}
      {validSpans.length > 1 && (
        <div className="mt-3 flex flex-wrap gap-1.5">
          {validSpans.map((span, idx) => {
            const sev = SEVERITY_META[span.severity];
            const isSelected = activeIndex === idx;
            return (
              <button
                key={`${span.start}-${span.end}-chip`}
                type="button"
                onClick={() => setPinnedIndex(idx)}
                className={`max-w-[220px] truncate rounded border px-2 py-0.5 font-mono text-[11px] transition ${
                  isSelected
                    ? `${sev.bgClass} ${sev.borderClass} ${sev.textClass}`
                    : 'border-[#1F2937] bg-[#0B0F17] text-slate-400 hover:border-slate-600 hover:text-slate-200'
                }`}
              >
                #{idx + 1} {span.phrase}
              </button>
            );
          })}
        </div>
      )}
    </div>
  );
}
