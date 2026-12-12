import { Fragment, useMemo, useRef, useState } from 'react';
import type { DragEvent } from 'react';
import {
  AlertCircle,
  ChevronDown,
  ChevronRight,
  Download,
  FileSpreadsheet,
  Filter,
  Layers,
  Loader2,
  Play,
  Search,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  analyzeBatchCsv,
  analyzeBatchJson,
  ApiError,
} from '../api/client';
import type {
  AnalyzeRequest,
  BatchAnalyzeResponse,
  BatchResultRow,
  Verdict,
} from '../types/api';
import { SEVERITY_META, VERDICT_META } from './RiskGauge';

const SAMPLE_BATCH_TEXT = `Title: Backend Engineering Intern
Company: Razorpay Technologies
Email: campus-hiring@razorpay.com
URL: https://razorpay.com/jobs/intern-backend
Salary: INR 40,000/month
Location: Bengaluru (Hybrid)
We are looking for a Backend Engineering Intern proficient in Python, FastAPI, PostgreSQL, and Docker. Two technical rounds and one hiring manager discussion. No fees at any stage.
---
Title: Remote Data Entry & Digital Marketing Intern
Company: Global MNC Careers
Email: hr.mnc.onboarding@gmail.com
URL: https://wa.me/919876543210
Salary: INR 65,000/month
Location: Work From Home
Urgent hiring! Limited 5 slots remaining, confirm tonight. Zero interview required, 15 mins daily task. Pay refundable registration & laptop security deposit of Rs. 2,500 via UPI and message on WhatsApp immediately.
---
Title: Software Developer Trainee (Infosys Off-Campus)
Company: Infosys
Email: infosys.offerdesk2026@outlook.com
Salary: INR 18 LPA
Location: Pan India
Direct joining offer letter without technical interview. Send Rs. 1,850 training & verification fee within 2 hours to lock your slot.
---
Title: ML & Full-Stack Intern (Early-Stage Startup)
Company: Kinetix Labs
Email: founders@kinetixlabs.in
URL: https://forms.gle/kinetix-intern-2026
Salary: INR 15,000/month
Location: Remote (India)
Small 6-person seed-stage AI team building developer tooling in TypeScript and Python. Apply via our Google Form with your GitHub profile. Zero fees; 30-min pairing call with the CTO.`;

function parseStructuredInput(raw: string): AnalyzeRequest[] {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error('Paste JSON postings or --- separated blocks first.');
  }

  // Attempt JSON parse if it looks like JSON
  if (trimmed.startsWith('[') || trimmed.startsWith('{')) {
    let parsed: unknown;
    try {
      parsed = JSON.parse(trimmed);
    } catch {
      throw new Error(
        'Invalid JSON syntax. Check brackets/quotes or use --- separated text blocks.',
      );
    }

    const list = Array.isArray(parsed)
      ? parsed
      : parsed &&
          typeof parsed === 'object' &&
          'postings' in parsed &&
          Array.isArray((parsed as { postings: unknown[] }).postings)
        ? (parsed as { postings: unknown[] }).postings
        : null;

    if (!list || list.length === 0) {
      throw new Error(
        'JSON must be a non-empty array of postings or { "postings": [...] }.',
      );
    }

    return list.map((item, idx) => {
      if (!item || typeof item !== 'object') {
        throw new Error(`Posting #${idx + 1} must be a JSON object.`);
      }
      const rec = item as Record<string, unknown>;
      const title = String(rec.title ?? '').trim();
      const description = String(rec.description ?? '').trim();
      if (!title && !description) {
        throw new Error(
          `Posting #${idx + 1} requires at least a title or description.`,
        );
      }
      return {
        title: title || 'Untitled Posting',
        company: String(rec.company ?? ''),
        recruiter_email: String(rec.recruiter_email ?? ''),
        application_url: String(rec.application_url ?? ''),
        salary_text: String(rec.salary_text ?? ''),
        location: String(rec.location ?? ''),
        description,
      };
    });
  }

  // Otherwise parse --- separated text blocks
  const blocks = trimmed
    .split(/\n\s*---+\s*\n/)
    .map((b) => b.trim())
    .filter(Boolean);

  if (blocks.length === 0) {
    throw new Error('No posting blocks detected.');
  }

  return blocks.map((block) => {
    const lines = block.split(/\r?\n/);
    const posting: AnalyzeRequest = {
      title: '',
      company: '',
      recruiter_email: '',
      application_url: '',
      salary_text: '',
      location: '',
      description: '',
    };
    const bodyLines: string[] = [];

    for (const line of lines) {
      const m = line.match(
        /^(title|company|email|recruiter_email|url|application_url|salary|salary_text|stipend|location)\s*:\s*(.*)$/i,
      );
      if (m && bodyLines.length === 0) {
        const key = m[1].toLowerCase();
        const val = m[2].trim();
        if (key === 'title') posting.title = val;
        else if (key === 'company') posting.company = val;
        else if (key === 'email' || key === 'recruiter_email')
          posting.recruiter_email = val;
        else if (key === 'url' || key === 'application_url')
          posting.application_url = val;
        else if (key === 'salary' || key === 'salary_text' || key === 'stipend')
          posting.salary_text = val;
        else if (key === 'location') posting.location = val;
      } else {
        bodyLines.push(line);
      }
    }

    if (!posting.title && bodyLines.length > 0) {
      posting.title = bodyLines[0].trim();
      posting.description = bodyLines.slice(1).join('\n').trim();
    } else {
      posting.description = bodyLines.join('\n').trim();
    }

    if (!posting.description && posting.title) {
      posting.description = posting.title;
    }
    if (!posting.title) {
      posting.title = 'Untitled Posting';
    }
    return posting;
  });
}

function downloadCsv(csvContent: string) {
  const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = 'verifire-batch-audit.csv';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

export function BatchAudit() {
  const [rawText, setRawText] = useState(SAMPLE_BATCH_TEXT);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [batchResult, setBatchResult] = useState<BatchAnalyzeResponse | null>(
    null,
  );

  const [verdictFilter, setVerdictFilter] = useState<Verdict | 'ALL'>('ALL');
  const [searchQuery, setSearchQuery] = useState('');
  const [expandedIndex, setExpandedIndex] = useState<number | null>(null);
  const [isDragOver, setIsDragOver] = useState(false);
  const csvInputRef = useRef<HTMLInputElement | null>(null);

  const handleRunTextBatch = async () => {
    setError(null);
    let postings: AnalyzeRequest[];
    try {
      postings = parseStructuredInput(rawText);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Invalid batch input.');
      return;
    }

    setLoading(true);
    try {
      const res = await analyzeBatchJson(postings);
      setBatchResult(res);
      setVerdictFilter('ALL');
      setExpandedIndex(res.results[0]?.index ?? null);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `HTTP ${err.status || 'NET'}: ${err.detail}`
          : 'Failed to analyze batch.',
      );
    } finally {
      setLoading(false);
    }
  };

  const handleCsvFile = async (file: File) => {
    setError(null);
    setLoading(true);
    try {
      const res = await analyzeBatchCsv(file);
      setBatchResult(res);
      setVerdictFilter('ALL');
      setExpandedIndex(res.results[0]?.index ?? null);
    } catch (err) {
      setError(
        err instanceof ApiError
          ? `HTTP ${err.status || 'NET'}: ${err.detail}`
          : 'Failed to process CSV batch.',
      );
    } finally {
      setLoading(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleCsvFile(file);
    }
  };

  const filteredRows = useMemo<BatchResultRow[]>(() => {
    if (!batchResult) return [];
    const sorted = [...batchResult.results].sort(
      (a, b) => b.risk_score - a.risk_score,
    );
    const q = searchQuery.trim().toLowerCase();
    return sorted.filter((row) => {
      if (verdictFilter !== 'ALL' && row.verdict !== verdictFilter) {
        return false;
      }
      if (q) {
        const hay = `${row.title} ${row.company} ${row.top_pillar}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [batchResult, verdictFilter, searchQuery]);

  return (
    <div className="space-y-6">
      {/* Input Controls: Paste Multi-Posting + CSV Upload */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Paste Input */}
        <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5 lg:col-span-8">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-emerald-400" />
              <h2 className="text-sm font-semibold text-slate-100">
                Multi-Posting Batch Input
              </h2>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setRawText(SAMPLE_BATCH_TEXT)}
                className="inline-flex items-center gap-1 rounded border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1 font-mono text-[11px] text-slate-300 hover:border-slate-600"
              >
                <Sparkles className="h-3 w-3 text-emerald-400" />
                Load 4-Posting Sample
              </button>
              <button
                type="button"
                onClick={() => setRawText('')}
                className="rounded border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1 font-mono text-[11px] text-slate-400 hover:border-slate-600 hover:text-slate-200"
              >
                Clear
              </button>
            </div>
          </div>

          <p className="mb-2 text-xs text-slate-400">
            Paste either a JSON array (
            <code className="font-mono text-slate-300">
              [{`{"title": "...", "description": "..."}`}]
            </code>
            ) or structured blocks separated by{' '}
            <code className="font-mono text-slate-300">---</code> (max 500
            postings).
          </p>

          <textarea
            rows={10}
            value={rawText}
            onChange={(e) => setRawText(e.target.value)}
            placeholder="Paste JSON array or --- separated job postings..."
            className="w-full rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3 font-mono text-xs leading-relaxed text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
          />

          <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
            <span className="font-mono text-[11px] text-slate-500">
              Supports Title:, Company:, Email:, URL:, Salary:, Location: headers
            </span>
            <button
              type="button"
              disabled={loading || !rawText.trim()}
              onClick={() => void handleRunTextBatch()}
              className="inline-flex items-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-2 font-mono text-xs font-semibold text-emerald-300 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Auditing Batch...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" />
                  Run Batch Forensic Audit
                </>
              )}
            </button>
          </div>
        </section>

        {/* CSV Upload Dropzone */}
        <section className="flex flex-col justify-between rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5 lg:col-span-4">
          <div>
            <div className="mb-3 flex items-center gap-2">
              <FileSpreadsheet className="h-4 w-4 text-emerald-400" />
              <h2 className="text-sm font-semibold text-slate-100">
                CSV File Audit
              </h2>
            </div>
            <p className="mb-3 text-xs text-slate-400">
              Upload a <code className="font-mono text-slate-300">.csv</code>{' '}
              containing <code className="font-mono text-slate-300">title</code>{' '}
              and{' '}
              <code className="font-mono text-slate-300">description</code>{' '}
              columns (plus optional{' '}
              <code className="font-mono text-slate-300">
                company, recruiter_email, application_url, salary_text, location
              </code>
              ).
            </p>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragOver(true);
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={handleDrop}
              onClick={() => csvInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  csvInputRef.current?.click();
                }
              }}
              className={`flex min-h-[180px] cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed p-5 text-center transition ${
                isDragOver
                  ? 'border-emerald-400 bg-emerald-500/10'
                  : 'border-[#374151] bg-[#0B0F17] hover:border-slate-500'
              }`}
            >
              <input
                ref={csvInputRef}
                type="file"
                accept=".csv,text/csv"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    void handleCsvFile(file);
                  }
                  e.target.value = '';
                }}
              />
              {loading ? (
                <div className="flex items-center gap-2 font-mono text-xs text-emerald-300">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Scoring CSV rows...
                </div>
              ) : (
                <>
                  <Upload className="mb-2 h-6 w-6 text-slate-400" />
                  <p className="text-xs font-medium text-slate-200">
                    Drop CSV file here or click to upload
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-500">
                    UTF-8 / UTF-8-BOM • Max 500 rows
                  </p>
                </>
              )}
            </div>
          </div>

          <div className="mt-4 rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3 font-mono text-[11px] text-slate-400">
            Results are automatically ranked highest-to-lowest scam risk with
            downloadable CSV output.
          </div>
        </section>
      </div>

      {error && (
        <div className="flex items-start gap-2 rounded-xl border border-red-500/40 bg-red-500/10 px-4 py-3 text-xs text-red-300">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
          <span>{error}</span>
        </div>
      )}

      {/* Results Dashboard */}
      {batchResult && (
        <div className="space-y-5">
          {/* Summary Stats Strip */}
          <section className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-7">
            {[
              {
                label: 'Total Audited',
                value: String(batchResult.total),
                cls: 'text-slate-100',
              },
              {
                label: 'Critical Scam',
                value: String(batchResult.summary.critical_scam),
                cls: 'text-red-400',
              },
              {
                label: 'High Risk',
                value: String(batchResult.summary.high_risk),
                cls: 'text-orange-400',
              },
              {
                label: 'Moderate Caution',
                value: String(batchResult.summary.moderate_caution),
                cls: 'text-amber-400',
              },
              {
                label: 'Low Risk',
                value: String(batchResult.summary.low_risk),
                cls: 'text-emerald-400',
              },
              {
                label: 'Avg Risk Score',
                value: `${batchResult.summary.avg_risk_score.toFixed(1)}`,
                cls: 'text-slate-100',
              },
              {
                label: 'Total Latency',
                value: `${batchResult.summary.total_inference_ms.toFixed(1)} ms`,
                cls: 'text-emerald-400',
              },
            ].map((stat) => (
              <div
                key={stat.label}
                className="rounded-xl border border-[#1F2937] bg-[#111827] p-3.5"
              >
                <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  {stat.label}
                </div>
                <div className={`mt-1 font-mono text-xl font-bold ${stat.cls}`}>
                  {stat.value}
                </div>
              </div>
            ))}
          </section>

          {/* Filter Bar + Ranked Table */}
          <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              {/* Verdict Filter Pills */}
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="mr-1 inline-flex items-center gap-1 font-mono text-[11px] text-slate-400">
                  <Filter className="h-3.5 w-3.5" />
                  Filter:
                </span>
                {(
                  [
                    { key: 'ALL', label: `ALL (${batchResult.total})` },
                    {
                      key: 'CRITICAL_SCAM',
                      label: `CRITICAL_SCAM (${batchResult.summary.critical_scam})`,
                    },
                    {
                      key: 'HIGH_RISK',
                      label: `HIGH_RISK (${batchResult.summary.high_risk})`,
                    },
                    {
                      key: 'MODERATE_CAUTION',
                      label: `MODERATE_CAUTION (${batchResult.summary.moderate_caution})`,
                    },
                    {
                      key: 'LOW_RISK',
                      label: `LOW_RISK (${batchResult.summary.low_risk})`,
                    },
                  ] as Array<{ key: Verdict | 'ALL'; label: string }>
                ).map((pill) => {
                  const active = verdictFilter === pill.key;
                  return (
                    <button
                      key={pill.key}
                      type="button"
                      onClick={() => setVerdictFilter(pill.key)}
                      className={`rounded-md border px-2.5 py-1 font-mono text-[11px] transition ${
                        active
                          ? 'border-emerald-500/45 bg-emerald-500/15 text-emerald-300'
                          : 'border-[#1F2937] bg-[#0B0F17] text-slate-400 hover:border-slate-600 hover:text-slate-200'
                      }`}
                    >
                      {pill.label}
                    </button>
                  );
                })}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Filter title / company..."
                    className="rounded-md border border-[#1F2937] bg-[#0B0F17] py-1.5 pl-8 pr-3 font-mono text-xs text-slate-200 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
                  />
                </div>
                <button
                  type="button"
                  onClick={() => downloadCsv(batchResult.csv_content)}
                  className="inline-flex items-center gap-1.5 rounded-md border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 font-mono text-xs font-semibold text-emerald-300 hover:bg-emerald-500/25"
                >
                  <Download className="h-3.5 w-3.5" />
                  Export Audited CSV
                </button>
              </div>
            </div>

            <div className="overflow-x-auto rounded-lg border border-[#1F2937] bg-[#0B0F17]">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-[#1F2937] font-mono text-[10px] uppercase tracking-wider text-slate-400">
                    <th className="px-3 py-2.5">Rank</th>
                    <th className="px-3 py-2.5">Posting &amp; Company</th>
                    <th className="px-3 py-2.5">Verdict</th>
                    <th className="px-3 py-2.5">Risk Score</th>
                    <th className="px-3 py-2.5">Top Risk Pillar</th>
                    <th className="px-3 py-2.5">Latency</th>
                    <th className="px-3 py-2.5 text-right">Inspect</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1F2937]">
                  {filteredRows.length === 0 ? (
                    <tr>
                      <td
                        colSpan={7}
                        className="px-4 py-8 text-center font-mono text-xs text-slate-500"
                      >
                        No postings match the active filter.
                      </td>
                    </tr>
                  ) : (
                    filteredRows.map((row, rankIdx) => {
                      const meta = VERDICT_META[row.verdict];
                      const isExpanded = expandedIndex === row.index;
                      return (
                        <Fragment key={row.index}>
                          <tr
                            onClick={() =>
                              setExpandedIndex(isExpanded ? null : row.index)
                            }
                            className="cursor-pointer transition hover:bg-slate-800/40"
                          >
                            <td className="px-3 py-3 font-mono text-slate-400">
                              #{rankIdx + 1}
                            </td>
                            <td className="px-3 py-3">
                              <div className="font-medium text-slate-100">
                                {row.title || 'Untitled Posting'}
                              </div>
                              <div className="font-mono text-[11px] text-slate-400">
                                {row.company || 'Company unspecified'} • row #
                                {row.index + 1}
                              </div>
                            </td>
                            <td className="px-3 py-3">
                              <span
                                className={`inline-flex items-center gap-1 rounded border px-2 py-0.5 font-mono text-[10px] font-semibold ${meta.bgClass} ${meta.borderClass} ${meta.textClass}`}
                              >
                                <span
                                  className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`}
                                />
                                {row.verdict}
                              </span>
                            </td>
                            <td className="px-3 py-3">
                              <div className="flex items-center gap-2">
                                <span
                                  className={`w-10 font-mono font-bold ${meta.textClass}`}
                                >
                                  {row.risk_score.toFixed(1)}
                                </span>
                                <div className="h-1.5 w-20 overflow-hidden rounded-full bg-slate-800">
                                  <div
                                    className={`h-full rounded-full ${meta.barClass}`}
                                    style={{
                                      width: `${Math.min(100, Math.max(2, row.risk_score))}%`,
                                    }}
                                  />
                                </div>
                              </div>
                            </td>
                            <td className="px-3 py-3 font-mono text-[11px] text-slate-300">
                              {row.top_pillar}
                            </td>
                            <td className="px-3 py-3 font-mono text-[11px] text-emerald-400">
                              {row.inference_ms.toFixed(2)} ms
                            </td>
                            <td className="px-3 py-3 text-right text-slate-400">
                              {isExpanded ? (
                                <ChevronDown className="ml-auto h-4 w-4 text-emerald-400" />
                              ) : (
                                <ChevronRight className="ml-auto h-4 w-4" />
                              )}
                            </td>
                          </tr>

                          {isExpanded && (
                            <tr className="bg-[#111827]/90">
                              <td colSpan={7} className="p-4">
                                <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                                  {/* 5 Pillars Mini View */}
                                  <div className="space-y-2 lg:col-span-5">
                                    <div className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                                      5 Risk Pillars Breakdown
                                    </div>
                                    {row.analysis.pillars.map((p) => {
                                      const sev = SEVERITY_META[p.severity];
                                      return (
                                        <div
                                          key={p.name}
                                          className="rounded border border-[#1F2937] bg-[#0B0F17] p-2"
                                        >
                                          <div className="flex items-center justify-between font-mono text-[11px]">
                                            <span className="text-slate-200">
                                              {p.name}
                                            </span>
                                            <span className={sev.textClass}>
                                              {p.score.toFixed(1)}/100
                                            </span>
                                          </div>
                                          <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-slate-800">
                                            <div
                                              className={`h-full ${sev.barClass}`}
                                              style={{
                                                width: `${Math.min(100, Math.max(2, p.score))}%`,
                                              }}
                                            />
                                          </div>
                                        </div>
                                      );
                                    })}
                                  </div>

                                  {/* Highlights & Checklist */}
                                  <div className="space-y-3 lg:col-span-7">
                                    <div>
                                      <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                                        Model Decomposition &amp; Flagged Spans (
                                        {row.analysis.highlights.length})
                                      </div>
                                      <div className="mb-2 flex flex-wrap gap-2 font-mono text-[11px]">
                                        <span className="rounded border border-[#1F2937] bg-[#0B0F17] px-2 py-1 text-slate-300">
                                          NLP:{' '}
                                          {(
                                            row.analysis.model_breakdown
                                              .nlp_prob * 100
                                          ).toFixed(1)}
                                          %
                                        </span>
                                        <span className="rounded border border-[#1F2937] bg-[#0B0F17] px-2 py-1 text-slate-300">
                                          Forensic:{' '}
                                          {(
                                            row.analysis.model_breakdown
                                              .forensic_prob * 100
                                          ).toFixed(1)}
                                          %
                                        </span>
                                        <span className="rounded border border-[#1F2937] bg-[#0B0F17] px-2 py-1 text-slate-300">
                                          Calibrated:{' '}
                                          {(
                                            row.analysis.model_breakdown
                                              .calibrated_prob * 100
                                          ).toFixed(1)}
                                          %
                                        </span>
                                      </div>
                                      {row.analysis.highlights.length > 0 ? (
                                        <div className="flex flex-wrap gap-1.5">
                                          {row.analysis.highlights
                                            .slice(0, 6)
                                            .map((h, i) => {
                                              const sev =
                                                SEVERITY_META[h.severity];
                                              return (
                                                <span
                                                  key={i}
                                                  title={h.reason}
                                                  className={`rounded border px-2 py-0.5 font-mono text-[11px] ${sev.bgClass} ${sev.borderClass} ${sev.textClass}`}
                                                >
                                                  &ldquo;{h.phrase}&rdquo; (
                                                  {h.pillar})
                                                </span>
                                              );
                                            })}
                                        </div>
                                      ) : (
                                        <p className="font-mono text-[11px] text-slate-500">
                                          No suspicious spans flagged.
                                        </p>
                                      )}
                                    </div>

                                    <div>
                                      <div className="mb-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
                                        Action Checklist
                                      </div>
                                      <ul className="space-y-1 text-xs text-slate-300">
                                        {row.analysis.action_checklist.map(
                                          (item, i) => (
                                            <li
                                              key={i}
                                              className="flex items-start gap-2"
                                            >
                                              <span className="font-mono text-emerald-400">
                                                •
                                              </span>
                                              <span>{item}</span>
                                            </li>
                                          ),
                                        )}
                                      </ul>
                                    </div>
                                  </div>
                                </div>
                              </td>
                            </tr>
                          )}
                        </Fragment>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
