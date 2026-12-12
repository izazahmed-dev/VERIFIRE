import { useCallback, useEffect, useRef, useState } from 'react';
import type { DragEvent, FormEvent } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  FileCode2,
  FileText,
  ImagePlus,
  Info,
  Loader2,
  RotateCcw,
  ScanSearch,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
  XCircle,
} from 'lucide-react';
import {
  analyzeImage,
  analyzePosting,
  ApiError,
  getPresets,
} from '../api/client';
import type {
  AnalyzeRequest,
  AnalyzeResponse,
  CheckStatus,
  ImageAnalyzeResponse,
  PresetItem,
} from '../types/api';
import { HighlightedDocument } from './HighlightedDocument';
import { PillarRadarChart } from './PillarRadarChart';
import { RiskGauge, SEVERITY_META, VERDICT_META } from './RiskGauge';

const EMPTY_FORM: AnalyzeRequest = {
  title: '',
  company: '',
  recruiter_email: '',
  application_url: '',
  salary_text: '',
  location: '',
  description: '',
};

const CHECK_STATUS_META: Record<
  CheckStatus,
  {
    icon: typeof CheckCircle2;
    badgeClass: string;
    textClass: string;
    label: string;
  }
> = {
  pass: {
    icon: CheckCircle2,
    badgeClass: 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300',
    textClass: 'text-emerald-400',
    label: 'PASS',
  },
  warn: {
    icon: AlertTriangle,
    badgeClass: 'border-amber-500/35 bg-amber-500/10 text-amber-300',
    textClass: 'text-amber-400',
    label: 'WARN',
  },
  fail: {
    icon: XCircle,
    badgeClass: 'border-red-500/40 bg-red-500/10 text-red-300',
    textClass: 'text-red-400',
    label: 'FAIL',
  },
  info: {
    icon: Info,
    badgeClass: 'border-slate-600/60 bg-slate-800/60 text-slate-300',
    textClass: 'text-slate-400',
    label: 'INFO',
  },
};

function triggerDownload(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}

function buildMarkdownReport(
  posting: AnalyzeRequest,
  result: AnalyzeResponse,
): string {
  const lines: string[] = [
    '# VERIFIRE Forensic Audit Report',
    '',
    `- **Verdict**: \`${result.verdict}\``,
    `- **Risk Score**: \`${result.risk_score.toFixed(1)} / 100\``,
    `- **Confidence**: \`${(result.confidence * 100).toFixed(1)}%\``,
    `- **Inference Latency**: \`${result.inference_ms.toFixed(2)} ms\``,
    `- **Engine**: \`${result.model_breakdown.engine}\``,
    '',
    '## Posting Metadata',
    `- **Title**: ${posting.title || 'N/A'}`,
    `- **Company**: ${posting.company || 'N/A'}`,
    `- **Location**: ${posting.location || 'N/A'}`,
    `- **Compensation**: ${posting.salary_text || 'N/A'}`,
    `- **Recruiter Email**: ${posting.recruiter_email || 'N/A'}`,
    `- **Application URL**: ${posting.application_url || 'N/A'}`,
    '',
    '## Model Breakdown',
    `- NLP Branch A: \`${(result.model_breakdown.nlp_prob * 100).toFixed(2)}%\``,
    `- Forensic Branch B (Tabular): \`${(result.model_breakdown.forensic_prob * 100).toFixed(2)}%\``,
    `- Hybrid Uncalibrated: \`${(result.model_breakdown.hybrid_prob * 100).toFixed(2)}%\``,
    `- Calibrated Posterior: \`${(result.model_breakdown.calibrated_prob * 100).toFixed(2)}%\``,
    '',
    '## 5 Risk Pillars',
    ...result.pillars.map(
      (p) =>
        `- **${p.name}** (${p.severity.toUpperCase()} — ${p.score.toFixed(1)}/100, log-odds contribution ${p.contribution >= 0 ? '+' : ''}${p.contribution.toFixed(3)}): ${p.summary}`,
    ),
    '',
    '## Recruiter & Channel Hygiene Checks',
    ...result.forensic_checks.map(
      (c) => `- **[${c.status.toUpperCase()}] ${c.label}**: ${c.detail}`,
    ),
    '',
    '## Flagged Evidence Spans',
    ...(result.highlights.length > 0
      ? result.highlights.map(
          (h) =>
            `- \`[${h.start}:${h.end}]\` **${h.pillar}** (${h.severity.toUpperCase()}): \`${h.phrase}\` — ${h.reason}`,
        )
      : ['- None detected.']),
    '',
    '## Before You Apply Checklist',
    ...result.action_checklist.map((item, i) => `${i + 1}. ${item}`),
    '',
  ];
  return lines.join('\n');
}

export function PostingAuditor() {
  const [presets, setPresets] = useState<PresetItem[]>([]);
  const [presetsLoading, setPresetsLoading] = useState(true);
  const [presetsError, setPresetsError] = useState<string | null>(null);
  const [activePresetId, setActivePresetId] = useState<string | null>(null);

  const [form, setForm] = useState<AnalyzeRequest>(EMPTY_FORM);
  const [metadataOpen, setMetadataOpen] = useState(false);

  const [analyzing, setAnalyzing] = useState(false);
  const [analyzeError, setAnalyzeError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [analyzedSnapshot, setAnalyzedSnapshot] =
    useState<AnalyzeRequest | null>(null);

  const [whatIfLoading, setWhatIfLoading] = useState(false);
  const [whatIfLabel, setWhatIfLabel] = useState<string | null>(null);
  const [whatIfResult, setWhatIfResult] = useState<AnalyzeResponse | null>(
    null,
  );
  const [whatIfPosting, setWhatIfPosting] = useState<AnalyzeRequest | null>(
    null,
  );

  const [ocrLoading, setOcrLoading] = useState(false);
  const [ocrError, setOcrError] = useState<string | null>(null);
  const [ocrResponse, setOcrResponse] = useState<ImageAnalyzeResponse | null>(
    null,
  );
  const [isDragOver, setIsDragOver] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadPresets = useCallback(async () => {
    setPresetsLoading(true);
    setPresetsError(null);
    try {
      const data = await getPresets();
      setPresets(data.presets);
    } catch (err) {
      setPresetsError(
        err instanceof ApiError
          ? err.detail
          : 'Failed to load forensic demo presets.',
      );
    } finally {
      setPresetsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadPresets();
  }, [loadPresets]);

  const runAnalysis = useCallback(async (payload: AnalyzeRequest) => {
    setAnalyzing(true);
    setAnalyzeError(null);
    try {
      const res = await analyzePosting(payload);
      setResult(res);
      setAnalyzedSnapshot({ ...payload });
      setWhatIfLabel(null);
      setWhatIfResult(null);
      setWhatIfPosting(null);
    } catch (err) {
      setAnalyzeError(
        err instanceof ApiError
          ? `HTTP ${err.status || 'NET'}: ${err.detail}`
          : 'Unexpected error while analyzing posting.',
      );
    } finally {
      setAnalyzing(false);
    }
  }, []);

  const handleSelectPreset = (preset: PresetItem) => {
    const nextForm: AnalyzeRequest = {
      title: preset.posting.title ?? '',
      company: preset.posting.company ?? '',
      recruiter_email: preset.posting.recruiter_email ?? '',
      application_url: preset.posting.application_url ?? '',
      salary_text: preset.posting.salary_text ?? '',
      location: preset.posting.location ?? '',
      description: preset.posting.description ?? '',
    };
    setActivePresetId(preset.id);
    setForm(nextForm);
    setOcrResponse(null);
    setOcrError(null);
    if (
      nextForm.company ||
      nextForm.recruiter_email ||
      nextForm.application_url
    ) {
      setMetadataOpen(true);
    }
    void runAnalysis(nextForm);
  };

  const runWhatIf = useCallback(
    async (
      label: string,
      mutator: (base: AnalyzeRequest) => AnalyzeRequest,
    ) => {
      const base = analyzedSnapshot ?? form;
      const mutated = mutator({ ...base });
      setWhatIfLoading(true);
      setWhatIfLabel(label);
      setWhatIfPosting(mutated);
      try {
        const res = await analyzePosting(mutated);
        setWhatIfResult(res);
      } catch {
        setWhatIfResult(null);
      } finally {
        setWhatIfLoading(false);
      }
    },
    [analyzedSnapshot, form],
  );

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    void runAnalysis(form);
  };

  const handleReset = () => {
    setForm(EMPTY_FORM);
    setActivePresetId(null);
    setResult(null);
    setAnalyzedSnapshot(null);
    setAnalyzeError(null);
    setOcrResponse(null);
    setOcrError(null);
  };

  const processImageFile = async (file: File) => {
    setOcrLoading(true);
    setOcrError(null);
    setOcrResponse(null);

    try {
      const res = await analyzeImage(file, {
        title: form.title,
        company: form.company,
        recruiter_email: form.recruiter_email,
        application_url: form.application_url,
        salary_text: form.salary_text,
        location: form.location,
        description: form.description,
      });
      setOcrResponse(res);

      const syncedDescription = [
        form.description.trim(),
        (res.extracted_text ?? '').trim(),
      ]
        .filter(Boolean)
        .join('\n')
        .trim();

      if (res.extracted_text && res.extracted_text.trim().length > 0) {
        const updatedForm: AnalyzeRequest = {
          ...form,
          title: form.title || 'Screenshot Posting Audit',
          description: syncedDescription,
        };
        setForm(updatedForm);
        if (res.analysis) {
          setResult(res.analysis);
          setAnalyzedSnapshot(updatedForm);
        }
      } else if (res.analysis) {
        const updatedForm: AnalyzeRequest = {
          ...form,
          description: syncedDescription,
        };
        setForm(updatedForm);
        setResult(res.analysis);
        setAnalyzedSnapshot(updatedForm);
      }
    } catch (err) {
      setOcrError(
        err instanceof ApiError
          ? `HTTP ${err.status || 'NET'}: ${err.detail}`
          : 'Failed to process screenshot upload.',
      );
    } finally {
      setOcrLoading(false);
    }
  };

  const handleFileDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragOver(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void processImageFile(file);
    }
  };

  const isDescriptionStale = Boolean(
    analyzedSnapshot && form.description !== analyzedSnapshot.description,
  );

  return (
    <div className="space-y-6">
      {/* Curated Demo Preset Chips */}
      <section className="rounded-xl border border-[#1F2937] bg-[#111827] p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-emerald-400" />
            <h2 className="text-sm font-semibold text-slate-100">
              Curated Forensic Presets
            </h2>
            <span className="font-mono text-xs text-slate-500">
              Click any scenario to load &amp; audit
            </span>
          </div>
          {presetsError && (
            <button
              type="button"
              onClick={() => void loadPresets()}
              className="rounded border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1 font-mono text-xs text-slate-300 hover:border-slate-600"
            >
              Retry Presets
            </button>
          )}
        </div>

        {presetsLoading ? (
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
            {[1, 2, 3, 4].map((n) => (
              <div
                key={n}
                className="h-16 animate-pulse rounded-lg border border-[#1F2937] bg-[#0B0F17]"
              />
            ))}
          </div>
        ) : presetsError ? (
          <div className="flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-2 text-xs text-amber-300">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{presetsError}</span>
          </div>
        ) : (
          <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
            {presets.map((preset) => {
              const meta = VERDICT_META[preset.expected_verdict];
              const isSelected = activePresetId === preset.id;
              return (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => handleSelectPreset(preset)}
                  className={`flex flex-col justify-between rounded-lg border p-3 text-left transition ${
                    isSelected
                      ? 'border-emerald-500/50 bg-emerald-500/10'
                      : 'border-[#1F2937] bg-[#0B0F17] hover:border-slate-600 hover:bg-[#161F30]'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                      {preset.category}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${meta.bgClass} ${meta.borderClass} ${meta.textClass}`}
                    >
                      <span className={`h-1.5 w-1.5 rounded-full ${meta.dotClass}`} />
                      {preset.expected_verdict}
                    </span>
                  </div>
                  <div className="mt-1.5 text-xs font-medium text-slate-100">
                    {preset.label}
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </section>

      {/* Main Split Workspace */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Left Column: Input Form + Screenshot OCR */}
        <div className="space-y-5 lg:col-span-5">
          <form
            onSubmit={handleSubmit}
            className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5"
          >
            <div className="mb-4 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <ScanSearch className="h-4 w-4 text-emerald-400" />
                <h2 className="text-sm font-semibold text-slate-100">
                  Posting Telemetry Input
                </h2>
              </div>
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1 rounded border border-[#1F2937] bg-[#0B0F17] px-2 py-1 font-mono text-[11px] text-slate-400 hover:border-slate-600 hover:text-slate-200"
              >
                <RotateCcw className="h-3 w-3" />
                Clear
              </button>
            </div>

            <div className="space-y-3.5">
              <div>
                <label
                  htmlFor="posting-title"
                  className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-slate-400"
                >
                  Job / Internship Title
                </label>
                <input
                  id="posting-title"
                  type="text"
                  value={form.title}
                  onChange={(e) =>
                    setForm((prev) => ({ ...prev, title: e.target.value }))
                  }
                  placeholder="e.g., Backend Engineering Intern"
                  className="w-full rounded-lg border border-[#1F2937] bg-[#0B0F17] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
                />
              </div>

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <div>
                  <label
                    htmlFor="posting-salary"
                    className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-slate-400"
                  >
                    Salary / Stipend
                  </label>
                  <input
                    id="posting-salary"
                    type="text"
                    value={form.salary_text ?? ''}
                    onChange={(e) =>
                      setForm((prev) => ({
                        ...prev,
                        salary_text: e.target.value,
                      }))
                    }
                    placeholder="e.g., INR 35,000/month"
                    className="w-full rounded-lg border border-[#1F2937] bg-[#0B0F17] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
                  />
                </div>
                <div>
                  <label
                    htmlFor="posting-location"
                    className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-slate-400"
                  >
                    Location / Mode
                  </label>
                  <input
                    id="posting-location"
                    type="text"
                    value={form.location ?? ''}
                    onChange={(e) =>
                      setForm((prev) => ({ ...prev, location: e.target.value }))
                    }
                    placeholder="e.g., Bengaluru / Remote"
                    className="w-full rounded-lg border border-[#1F2937] bg-[#0B0F17] px-3 py-2 text-sm text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
                  />
                </div>
              </div>

              {/* Collapsible Optional Recruiter Metadata */}
              <div className="rounded-lg border border-[#1F2937] bg-[#0B0F17]">
                <button
                  type="button"
                  onClick={() => setMetadataOpen((o) => !o)}
                  className="flex w-full items-center justify-between px-3 py-2.5 text-left"
                >
                  <div className="flex items-center gap-2">
                    {metadataOpen ? (
                      <ChevronDown className="h-4 w-4 text-slate-400" />
                    ) : (
                      <ChevronRight className="h-4 w-4 text-slate-400" />
                    )}
                    <span className="font-mono text-xs font-medium text-slate-300">
                      Recruiter &amp; Channel Metadata (Optional)
                    </span>
                  </div>
                  <span className="font-mono text-[10px] text-slate-500">
                    {form.company || form.recruiter_email || form.application_url
                      ? 'POPULATED'
                      : 'COLLAPSED'}
                  </span>
                </button>

                {metadataOpen && (
                  <div className="space-y-3 border-t border-[#1F2937] p-3">
                    <div>
                      <label
                        htmlFor="posting-company"
                        className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-slate-400"
                      >
                        Company / Organization
                      </label>
                      <input
                        id="posting-company"
                        type="text"
                        value={form.company ?? ''}
                        onChange={(e) =>
                          setForm((prev) => ({
                            ...prev,
                            company: e.target.value,
                          }))
                        }
                        placeholder="e.g., Razorpay / Infosys / Stealth AI"
                        className="w-full rounded-md border border-[#1F2937] bg-[#111827] px-3 py-1.5 text-sm text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="posting-email"
                        className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-slate-400"
                      >
                        Recruiter Email
                      </label>
                      <input
                        id="posting-email"
                        type="text"
                        value={form.recruiter_email ?? ''}
                        onChange={(e) =>
                          setForm((prev) => ({
                            ...prev,
                            recruiter_email: e.target.value,
                          }))
                        }
                        placeholder="e.g., hr@company.com or hr.offer@gmail.com"
                        className="w-full rounded-md border border-[#1F2937] bg-[#111827] px-3 py-1.5 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
                      />
                    </div>
                    <div>
                      <label
                        htmlFor="posting-url"
                        className="mb-1 block font-mono text-[11px] uppercase tracking-wider text-slate-400"
                      >
                        Application URL
                      </label>
                      <input
                        id="posting-url"
                        type="text"
                        value={form.application_url ?? ''}
                        onChange={(e) =>
                          setForm((prev) => ({
                            ...prev,
                            application_url: e.target.value,
                          }))
                        }
                        placeholder="e.g., https://careers.company.com/apply or https://forms.gle/..."
                        className="w-full rounded-md border border-[#1F2937] bg-[#111827] px-3 py-1.5 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
                      />
                    </div>
                  </div>
                )}
              </div>

              <div>
                <div className="mb-1 flex items-center justify-between">
                  <label
                    htmlFor="posting-description"
                    className="font-mono text-[11px] uppercase tracking-wider text-slate-400"
                  >
                    Job Description / Message Body
                  </label>
                  <span className="font-mono text-[11px] text-slate-500">
                    {form.description.length} chars
                  </span>
                </div>
                <textarea
                  id="posting-description"
                  rows={9}
                  value={form.description}
                  onChange={(e) =>
                    setForm((prev) => ({
                      ...prev,
                      description: e.target.value,
                    }))
                  }
                  placeholder="Paste full job description, WhatsApp/Telegram forward, or internship email body..."
                  className="w-full rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3 font-mono text-xs leading-relaxed text-slate-100 placeholder:text-slate-600 focus:border-emerald-500/60 focus:outline-none"
                />
              </div>

              {analyzeError && (
                <div className="flex items-start gap-2 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2.5 text-xs text-red-300">
                  <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
                  <span>{analyzeError}</span>
                </div>
              )}

              <button
                type="submit"
                disabled={analyzing || (!form.title.trim() && !form.description.trim())}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-4 py-2.5 font-mono text-sm font-semibold text-emerald-300 transition hover:bg-emerald-500/25 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {analyzing ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    Running Local Forensics...
                  </>
                ) : (
                  <>
                    <ShieldCheck className="h-4 w-4" />
                    Run Forensic Audit
                  </>
                )}
              </button>
            </div>
          </form>

          {/* Drag-and-Drop Screenshot OCR Zone */}
          <div className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
            <div className="mb-3 flex items-center justify-between">
              <div className="flex items-center gap-2">
                <ImagePlus className="h-4 w-4 text-emerald-400" />
                <h3 className="text-sm font-semibold text-slate-100">
                  Screenshot OCR Dropzone
                </h3>
              </div>
              <span className="font-mono text-[10px] uppercase text-slate-500">
                PNG / JPG / WEBP • MAX 10MB
              </span>
            </div>

            <div
              onDragOver={(e) => {
                e.preventDefault();
                setIsDragOver(true);
              }}
              onDragLeave={() => setIsDragOver(false)}
              onDrop={handleFileDrop}
              onClick={() => fileInputRef.current?.click()}
              role="button"
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === 'Enter' || e.key === ' ') {
                  fileInputRef.current?.click();
                }
              }}
              className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed px-4 py-5 text-center transition ${
                isDragOver
                  ? 'border-emerald-400 bg-emerald-500/10'
                  : 'border-[#374151] bg-[#0B0F17] hover:border-slate-500'
              }`}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept="image/png,image/jpeg,image/webp"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) {
                    void processImageFile(file);
                  }
                  e.target.value = '';
                }}
              />
              {ocrLoading ? (
                <div className="flex items-center gap-2 font-mono text-xs text-emerald-300">
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Inspecting screenshot locally...
                </div>
              ) : (
                <>
                  <Upload className="mb-2 h-5 w-5 text-slate-400" />
                  <p className="text-xs font-medium text-slate-200">
                    Drop a job screenshot or click to browse
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-slate-500">
                    Local pytesseract / metadata inspector (no cloud upload)
                  </p>
                </>
              )}
            </div>

            {ocrError && (
              <div className="mt-3 flex items-start gap-2 rounded-lg border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs text-red-300">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" />
                <span>{ocrError}</span>
              </div>
            )}

            {ocrResponse && (
              <div className="mt-3 space-y-2.5 rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3">
                <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11px]">
                  <span className="text-slate-300">
                    Image:{' '}
                    <span className="text-slate-100">
                      {ocrResponse.image_info.format} •{' '}
                      {ocrResponse.image_info.width}×
                      {ocrResponse.image_info.height}px
                    </span>
                  </span>
                  <span
                    className={`rounded border px-1.5 py-0.5 ${
                      ocrResponse.ocr_available
                        ? 'border-emerald-500/35 bg-emerald-500/10 text-emerald-300'
                        : 'border-amber-500/35 bg-amber-500/10 text-amber-300'
                    }`}
                  >
                    {ocrResponse.ocr_engine}
                  </span>
                </div>

                {ocrResponse.warning && (
                  <div className="flex items-start gap-2 rounded border border-amber-500/35 bg-amber-500/10 px-2.5 py-2 text-xs text-amber-200">
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                    <div>
                      <p>{ocrResponse.warning}</p>
                      {ocrResponse.analysis === null && (
                        <p className="mt-1 text-[11px] text-amber-300/80">
                          Paste the screenshot&apos;s text into the{' '}
                          <strong>Job Description</strong> field above and click{' '}
                          <strong>Run Forensic Audit</strong>.
                        </p>
                      )}
                    </div>
                  </div>
                )}

                {ocrResponse.extracted_text && (
                  <div className="space-y-1">
                    <div className="font-mono text-[10px] uppercase text-slate-500">
                      Extracted Text ({ocrResponse.extracted_text.length} chars)
                    </div>
                    <pre className="max-h-24 overflow-y-auto whitespace-pre-wrap rounded border border-[#1F2937] bg-[#111827] p-2 font-mono text-[11px] text-slate-300">
                      {ocrResponse.extracted_text}
                    </pre>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Forensic Output Dossier */}
        <div className="space-y-5 lg:col-span-7">
          {!result ? (
            <div className="flex min-h-[540px] flex-col items-center justify-center rounded-xl border border-dashed border-[#1F2937] bg-[#111827]/70 p-8 text-center">
              <div className="mb-4 flex h-14 w-14 items-center justify-center rounded-full border border-[#1F2937] bg-[#0B0F17]">
                <ScanSearch className="h-7 w-7 text-emerald-400" />
              </div>
              <h3 className="text-base font-semibold text-slate-100">
                Forensic Engine Armed &amp; Ready
              </h3>
              <p className="mt-2 max-w-md text-sm text-slate-400">
                Select one of the 4 curated scenarios above, paste a job or
                internship posting on the left, or drop a screenshot to inspect
                hybrid NLP + deterministic forensic risk signals in under 10 ms.
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-2 font-mono text-[11px] text-slate-400">
                <span className="rounded border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1">
                  Branch A: Word + Char TF-IDF
                </span>
                <span className="rounded border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1">
                  Branch B: 25+ Forensic Features
                </span>
                <span className="rounded border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1">
                  5-Pillar Log-Odds Attribution
                </span>
              </div>
            </div>
          ) : (
            <>
              {/* Gauge + Model Breakdown + Export */}
              <div className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-[#1F2937] pb-3">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      Calibrated Forensic Verdict
                    </h2>
                    <p className="font-mono text-[11px] text-slate-400">
                      {analyzedSnapshot?.title || 'Untitled Posting'}
                      {analyzedSnapshot?.company
                        ? ` • ${analyzedSnapshot.company}`
                        : ''}
                    </p>
                  </div>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        triggerDownload(
                          'verifire-report.json',
                          JSON.stringify(
                            { posting: analyzedSnapshot ?? form, analysis: result },
                            null,
                            2,
                          ),
                          'application/json',
                        )
                      }
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-slate-300 transition hover:border-slate-600 hover:text-slate-100"
                    >
                      <FileCode2 className="h-3.5 w-3.5 text-emerald-400" />
                      JSON
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        triggerDownload(
                          'verifire-report.md',
                          buildMarkdownReport(analyzedSnapshot ?? form, result),
                          'text/markdown',
                        )
                      }
                      className="inline-flex items-center gap-1.5 rounded-md border border-[#1F2937] bg-[#0B0F17] px-2.5 py-1.5 font-mono text-xs text-slate-300 transition hover:border-slate-600 hover:text-slate-100"
                    >
                      <Download className="h-3.5 w-3.5 text-emerald-400" />
                      Markdown
                    </button>
                  </div>
                </div>

                <div className="grid grid-cols-1 items-center gap-6 md:grid-cols-12">
                  <div className="md:col-span-6">
                    <RiskGauge
                      score={result.risk_score}
                      verdict={result.verdict}
                      confidence={result.confidence}
                      inferenceMs={result.inference_ms}
                      engine={result.model_breakdown.engine}
                    />
                  </div>

                  {/* Two-Branch Model Probability Breakdown */}
                  <div className="space-y-3 md:col-span-6">
                    <div className="font-mono text-[11px] uppercase tracking-wider text-slate-400">
                      Two-Branch Probability Decomposition
                    </div>

                    {[
                      {
                        label: 'Branch A — Text NLP (TF-IDF)',
                        value: result.model_breakdown.nlp_prob,
                        barColor: 'bg-sky-400',
                      },
                      {
                        label: 'Branch B — Tabular Forensic',
                        value: result.model_breakdown.forensic_prob,
                        barColor: 'bg-amber-400',
                      },
                      {
                        label: 'Hybrid Raw Ensemble',
                        value: result.model_breakdown.hybrid_prob,
                        barColor: 'bg-orange-400',
                      },
                      {
                        label: 'Calibrated Final Posterior',
                        value: result.model_breakdown.calibrated_prob,
                        barColor: VERDICT_META[result.verdict].barClass,
                      },
                    ].map((row) => (
                      <div
                        key={row.label}
                        className="rounded-lg border border-[#1F2937] bg-[#0B0F17] p-2.5"
                      >
                        <div className="flex items-center justify-between font-mono text-xs">
                          <span className="text-slate-300">{row.label}</span>
                          <span className="font-semibold text-slate-100">
                            {(row.value * 100).toFixed(1)}%
                          </span>
                        </div>
                        <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                          <div
                            className={`h-full rounded-full transition-all duration-500 ${row.barColor}`}
                            style={{
                              width: `${Math.min(100, Math.max(0, row.value * 100))}%`,
                            }}
                          />
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              {/* Interactive Highlighted Document */}
              <HighlightedDocument
                description={
                  analyzedSnapshot?.description ?? form.description
                }
                highlights={result.highlights}
                isStale={isDescriptionStale}
              />

              {/* 5 Risk Pillars Radar + Horizontal Meters */}
              <div className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
                <div className="mb-3 flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <FileText className="h-4 w-4 text-emerald-400" />
                    <h3 className="text-sm font-semibold text-slate-100">
                      5-Axis Forensic Risk Pillars
                    </h3>
                  </div>
                  <span className="font-mono text-[11px] text-slate-500">
                    Log-odds attribution &amp; severity
                  </span>
                </div>

                <div className="grid grid-cols-1 items-start gap-4 lg:grid-cols-12">
                  <div className="lg:col-span-5">
                    <PillarRadarChart
                      pillars={result.pillars}
                      verdict={result.verdict}
                    />
                  </div>
                  <div className="space-y-2.5 lg:col-span-7">
                    {result.pillars.map((pillar) => {
                      const sev = SEVERITY_META[pillar.severity];
                      return (
                        <div
                          key={pillar.name}
                          className="rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="text-xs font-semibold text-slate-100 sm:text-sm">
                                {pillar.name}
                              </span>
                              <span
                                className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase ${sev.bgClass} ${sev.borderClass} ${sev.textClass}`}
                              >
                                {sev.label}
                              </span>
                            </div>
                            <div className="flex items-center gap-3 font-mono text-xs">
                              <span className="text-slate-400">
                                Δlogit:{' '}
                                <span
                                  className={
                                    pillar.contribution >= 0
                                      ? 'text-orange-300'
                                      : 'text-emerald-400'
                                  }
                                >
                                  {pillar.contribution >= 0 ? '+' : ''}
                                  {pillar.contribution.toFixed(2)}
                                </span>
                              </span>
                              <span className={`font-bold ${sev.textClass}`}>
                                {pillar.score.toFixed(1)}/100
                              </span>
                            </div>
                          </div>
                          <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-slate-800">
                            <div
                              className={`h-full rounded-full transition-all duration-500 ${sev.barClass}`}
                              style={{
                                width: `${Math.min(100, Math.max(2, pillar.score))}%`,
                              }}
                            />
                          </div>
                          <p className="mt-1.5 text-xs text-slate-400">
                            {pillar.summary}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>

              {/* Adversarial What-If Simulator */}
              <div className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Sparkles className="h-4 w-4 text-amber-400" />
                    <div>
                      <h3 className="text-sm font-semibold text-slate-100">
                        Live Adversarial &ldquo;What-If&rdquo; Stress Test
                      </h3>
                      <p className="text-[11px] text-slate-400">
                        Perturb signals in real time to verify model sensitivity
                        to fraud vectors
                      </p>
                    </div>
                  </div>
                  {whatIfResult && whatIfPosting && (
                    <button
                      type="button"
                      onClick={() => {
                        setForm(whatIfPosting);
                        setMetadataOpen(true);
                        void runAnalysis(whatIfPosting);
                      }}
                      className="rounded border border-emerald-500/40 bg-emerald-500/10 px-2.5 py-1 font-mono text-[11px] text-emerald-300 hover:bg-emerald-500/20"
                    >
                      Apply Perturbation to Editor
                    </button>
                  )}
                </div>

                <div className="flex flex-wrap gap-2">
                  {[
                    {
                      label: '+ Add ₹1,499 UPI Fee',
                      fn: (b: AnalyzeRequest): AnalyzeRequest => ({
                        ...b,
                        description: `${b.description}\n\nNote: Pay refundable registration fee of ₹1,499 via UPI to hr.desk@okaxis within 2 hours to confirm onboarding.`,
                      }),
                    },
                    {
                      label: '+ Switch Email to @gmail.com',
                      fn: (b: AnalyzeRequest): AnalyzeRequest => ({
                        ...b,
                        recruiter_email: 'hr.careers.drive@gmail.com',
                      }),
                    },
                    {
                      label: '+ Add WhatsApp Funnel',
                      fn: (b: AnalyzeRequest): AnalyzeRequest => ({
                        ...b,
                        application_url: 'https://wa.me/919845123490',
                        description: `${b.description}\n\nMessage HR exclusively on WhatsApp at +91 9845123490 (https://wa.me/919845123490) for instant offer letter.`,
                      }),
                    },
                    {
                      label: 'Sanitize to Verified Corporate',
                      fn: (b: AnalyzeRequest): AnalyzeRequest => ({
                        ...b,
                        company: b.company || 'FinGrid Technologies',
                        recruiter_email: 'talent@fingrid.io',
                        application_url:
                          'https://boards.greenhouse.io/fingrid/jobs/4821903',
                        salary_text: '₹30,000 / month',
                        description:
                          'Software Engineering Intern building FastAPI services, PostgreSQL migrations, and Pytest integration suites. Two 45-minute technical interviews. Company strictly never charges any registration or security fee.',
                      }),
                    },
                  ].map((sim) => (
                    <button
                      key={sim.label}
                      type="button"
                      disabled={whatIfLoading}
                      onClick={() => void runWhatIf(sim.label, sim.fn)}
                      className={`rounded-md border px-2.5 py-1.5 font-mono text-xs transition ${
                        whatIfLabel === sim.label
                          ? 'border-amber-400/50 bg-amber-500/15 text-amber-200'
                          : 'border-[#1F2937] bg-[#0B0F17] text-slate-300 hover:border-slate-600'
                      }`}
                    >
                      {sim.label}
                    </button>
                  ))}
                </div>

                {(whatIfLoading || whatIfResult) && (
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-lg border border-[#1F2937] bg-[#0B0F17] px-3.5 py-2.5 font-mono text-xs">
                    {whatIfLoading ? (
                      <span className="inline-flex items-center gap-2 text-slate-400">
                        <Loader2 className="h-3.5 w-3.5 animate-spin text-amber-400" />
                        Simulating perturbation...
                      </span>
                    ) : (
                      whatIfResult && (
                        <>
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="text-slate-400">Scenario:</span>
                            <span className="text-slate-200">
                              {whatIfLabel}
                            </span>
                          </div>
                          <div className="flex items-center gap-3">
                            <span className="text-slate-400">
                              {result.risk_score.toFixed(1)} →{' '}
                              <strong
                                className={
                                  VERDICT_META[whatIfResult.verdict].textClass
                                }
                              >
                                {whatIfResult.risk_score.toFixed(1)}
                              </strong>
                            </span>
                            {(() => {
                              const delta =
                                whatIfResult.risk_score - result.risk_score;
                              return (
                                <span
                                  className={`rounded px-1.5 py-0.5 font-semibold ${
                                    delta > 5
                                      ? 'bg-red-500/15 text-red-300'
                                      : delta < -5
                                        ? 'bg-emerald-500/15 text-emerald-300'
                                        : 'bg-slate-800 text-slate-300'
                                  }`}
                                >
                                  {delta >= 0 ? '+' : ''}
                                  {delta.toFixed(1)} pts (
                                  {VERDICT_META[whatIfResult.verdict].label})
                                </span>
                              );
                            })()}
                          </div>
                        </>
                      )
                    )}
                  </div>
                )}
              </div>

              {/* Recruiter Hygiene Checks + Before You Apply Checklist */}
              <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
                <div className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
                  <h3 className="mb-3 text-sm font-semibold text-slate-100">
                    Recruiter &amp; Domain Hygiene
                  </h3>
                  <div className="space-y-2.5">
                    {result.forensic_checks.map((check) => {
                      const meta = CHECK_STATUS_META[check.status];
                      const Icon = meta.icon;
                      return (
                        <div
                          key={check.id}
                          className="rounded-lg border border-[#1F2937] bg-[#0B0F17] p-2.5"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <Icon className={`h-4 w-4 shrink-0 ${meta.textClass}`} />
                              <span className="text-xs font-medium text-slate-200">
                                {check.label}
                              </span>
                            </div>
                            <span
                              className={`rounded border px-1.5 py-0.5 font-mono text-[10px] font-semibold ${meta.badgeClass}`}
                            >
                              {meta.label}
                            </span>
                          </div>
                          <p className="mt-1 pl-6 text-xs text-slate-400">
                            {check.detail}
                          </p>
                        </div>
                      );
                    })}
                  </div>
                </div>

                <div className="rounded-xl border border-[#1F2937] bg-[#111827] p-4 sm:p-5">
                  <h3 className="mb-3 text-sm font-semibold text-slate-100">
                    Before You Apply — Action Checklist
                  </h3>
                  <ol className="space-y-2.5">
                    {result.action_checklist.map((item, idx) => (
                      <li
                        key={idx}
                        className="flex items-start gap-2.5 rounded-lg border border-[#1F2937] bg-[#0B0F17] p-3 text-xs leading-relaxed text-slate-200"
                      >
                        <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded border border-emerald-500/35 bg-emerald-500/10 font-mono text-[11px] font-bold text-emerald-400">
                          {idx + 1}
                        </span>
                        <span>{item}</span>
                      </li>
                    ))}
                  </ol>
                </div>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
