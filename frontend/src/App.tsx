import { useCallback, useEffect, useState } from 'react';
import { getHealth, ApiError } from './api/client';
import { BatchAudit } from './components/BatchAudit';
import { ModelLab } from './components/ModelLab';
import { Navbar, type ActiveTab } from './components/Navbar';
import { PostingAuditor } from './components/PostingAuditor';
import type { HealthResponse } from './types/api';

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('auditor');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [checkingHealth, setCheckingHealth] = useState(false);

  const refreshHealth = useCallback(async () => {
    setCheckingHealth(true);
    setHealthError(null);
    try {
      const data = await getHealth();
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setHealthError(
        err instanceof ApiError
          ? err.detail
          : 'Unable to reach VERIFIRE FastAPI service.',
      );
    } finally {
      setCheckingHealth(false);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  return (
    <div className="forensic-grid-bg flex min-h-screen flex-col bg-[#0B0F17] text-slate-100">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-4 focus:z-50 focus:rounded-md focus:border focus:border-emerald-400 focus:bg-[#111827] focus:px-3 focus:py-2 focus:font-mono focus:text-xs focus:text-emerald-300"
      >
        Skip to main content
      </a>
      <Navbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        healthError={healthError}
        checkingHealth={checkingHealth}
        onRefreshHealth={() => void refreshHealth()}
      />

      <main
        id="main-content"
        tabIndex={-1}
        className="mx-auto w-full max-w-7xl flex-1 px-4 py-6 focus:outline-none sm:px-6"
      >
        <h1 className="sr-only">
          VERIFIRE — Job and Internship Fraud Forensics Engine
        </h1>
        {activeTab === 'auditor' && <PostingAuditor />}
        {activeTab === 'lab' && <ModelLab />}
        {activeTab === 'batch' && <BatchAudit />}
      </main>

      <footer className="border-t border-[#1F2937] bg-[#0B0F17]/90 py-3">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 font-mono text-[11px] text-slate-500 sm:px-6">
          <span>
            VERIFIRE • AI BuildFest 2026 (Track 01 / PS 01: Own Your AI)
          </span>
          <span>
            100% Local Classical ML/NLP &amp; Deterministic Forensics • Zero
            External LLM APIs
          </span>
        </div>
      </footer>
    </div>
  );
}

export default App;
