import { Activity, Cpu, FileSearch, Layers, RefreshCw, ShieldAlert, ShieldCheck } from 'lucide-react';
import type { HealthResponse } from '../types/api';

export type ActiveTab = 'auditor' | 'lab' | 'batch';

interface NavbarProps {
  activeTab: ActiveTab;
  onTabChange: (tab: ActiveTab) => void;
  health: HealthResponse | null;
  healthError: string | null;
  checkingHealth: boolean;
  onRefreshHealth: () => void;
}

const TABS: Array<{
  id: ActiveTab;
  label: string;
  sublabel: string;
  icon: typeof FileSearch;
}> = [
  {
    id: 'auditor',
    label: 'Posting Auditor',
    sublabel: 'Single Forensic Scan',
    icon: FileSearch,
  },
  {
    id: 'lab',
    label: 'Own Your AI: Model Lab',
    sublabel: 'Metrics & Ablations',
    icon: Cpu,
  },
  {
    id: 'batch',
    label: 'Batch Audit',
    sublabel: 'CSV & Multi-Posting',
    icon: Layers,
  },
];

export function Navbar({
  activeTab,
  onTabChange,
  health,
  healthError,
  checkingHealth,
  onRefreshHealth,
}: NavbarProps) {
  const isHealthy = Boolean(health?.model_loaded);

  return (
    <header className="sticky top-0 z-40 border-b border-[#1F2937] bg-[#0B0F17]/95 backdrop-blur-md">
      <div className="mx-auto flex max-w-7xl flex-col gap-3 px-4 py-3 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
        {/* Brand */}
        <div className="flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="relative flex h-10 w-10 items-center justify-center rounded-lg border border-emerald-500/30 bg-[#111827] shadow-inner">
              <svg
                viewBox="0 0 24 24"
                className="h-6 w-6 text-emerald-400"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.8"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M12 2.5 4.5 5.8v5.7c0 4.9 3.2 9.4 7.5 10.9 4.3-1.5 7.5-6 7.5-10.9V5.8L12 2.5Z" />
                <circle cx="12" cy="11.5" r="2.7" />
                <path d="M12 6.8v1.2M12 15v1.2M7.3 11.5h1.2M15.5 11.5h1.2" />
              </svg>
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-mono text-base font-bold tracking-wider text-slate-100">
                  VERIFIRE
                </span>
                <span className="rounded border border-[#1F2937] bg-[#111827] px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wider text-emerald-400">
                  LOCAL ML • ZERO LLM
                </span>
              </div>
              <p className="text-xs text-slate-400">
                Job &amp; Internship Fraud Forensics Engine
              </p>
            </div>
          </div>

          {/* Mobile telemetry pill */}
          <button
            type="button"
            onClick={onRefreshHealth}
            title="Refresh backend status"
            className="flex items-center gap-1.5 rounded-md border border-[#1F2937] bg-[#111827] px-2.5 py-1.5 font-mono text-xs text-slate-300 hover:border-slate-600 lg:hidden"
          >
            <span
              className={`h-2 w-2 rounded-full ${
                isHealthy
                  ? 'bg-emerald-400 shadow-[0_0_8px_#10B981]'
                  : healthError
                    ? 'bg-red-500'
                    : 'bg-amber-400'
              }`}
            />
            <span>{isHealthy ? 'ONLINE' : healthError ? 'OFFLINE' : 'INIT'}</span>
          </button>
        </div>

        {/* Navigation Tabs */}
        <nav
          aria-label="Primary sections"
          className="flex items-center gap-1.5 overflow-x-auto rounded-lg border border-[#1F2937] bg-[#111827] p-1"
        >
          {TABS.map((tab) => {
            const Icon = tab.icon;
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`group flex shrink-0 items-center gap-2 rounded-md px-3 py-1.5 text-left transition-colors ${
                  isActive
                    ? 'border border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
                    : 'border border-transparent text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                }`}
              >
                <Icon
                  className={`h-4 w-4 ${
                    isActive
                      ? 'text-emerald-400'
                      : 'text-slate-500 group-hover:text-slate-300'
                  }`}
                />
                <div className="leading-tight">
                  <div className="text-xs font-semibold tracking-tight sm:text-sm">
                    {tab.label}
                  </div>
                  <div className="hidden font-mono text-[10px] text-slate-500 sm:block">
                    {tab.sublabel}
                  </div>
                </div>
              </button>
            );
          })}
        </nav>

        {/* Desktop Telemetry Status */}
        <div className="hidden items-center gap-2 lg:flex">
          <div className="flex items-center gap-2.5 rounded-lg border border-[#1F2937] bg-[#111827] px-3 py-1.5 font-mono text-xs">
            {isHealthy && health ? (
              <>
                <span className="relative flex h-2.5 w-2.5">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-400 opacity-60" />
                  <span className="relative inline-flex h-2.5 w-2.5 rounded-full bg-emerald-400" />
                </span>
                <div className="flex items-center gap-2 text-slate-300">
                  <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
                  <span className="text-slate-200">{health.engine}</span>
                  <span className="text-slate-600">|</span>
                  <span className="inline-flex items-center gap-1 text-emerald-400">
                    <Activity className="h-3 w-3" />
                    {health.live_inference_ms.toFixed(2)} ms
                  </span>
                  <span className="text-slate-600">|</span>
                  <span
                    className={
                      health.ocr_available ? 'text-emerald-400' : 'text-amber-400'
                    }
                    title={`OCR Engine: ${health.ocr_engine}`}
                  >
                    OCR:{health.ocr_available ? 'ON' : 'FALLBACK'}
                  </span>
                </div>
              </>
            ) : (
              <div className="flex items-center gap-2 text-amber-400">
                <ShieldAlert className="h-3.5 w-3.5 text-red-400" />
                <span className="text-slate-300">
                  {healthError
                    ? 'API Offline'
                    : health && !health.model_loaded
                      ? 'Model Unloaded (503)'
                      : 'Checking API...'}
                </span>
              </div>
            )}
            <button
              type="button"
              onClick={onRefreshHealth}
              disabled={checkingHealth}
              title="Refresh API health"
              className="ml-1 rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200 disabled:opacity-50"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${checkingHealth ? 'animate-spin' : ''}`}
              />
            </button>
          </div>
        </div>
      </div>
    </header>
  );
}
