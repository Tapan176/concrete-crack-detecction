import { useEffect, useRef, useState, type FormEvent } from "react";
import { api } from "./api";
import { useSpecimenForm } from "./components/SpecimenForm";
import { ActionButton, useAction, useToast } from "./components/ui";
import { TABS, useDashboard, type TabKey } from "./useDashboard";
import { Beam } from "./views/Beam";
import { Cracks } from "./views/Cracks";
import { Monitor } from "./views/Monitor";
import { Overview } from "./views/Overview";
import { Report } from "./views/Report";
import { Setup } from "./views/Setup";

function NewTestDialog({ onClose, onCreated }: { onClose: () => void; onCreated: (id: number) => Promise<void> }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const form = useSpecimenForm();
  const [busy, run] = useAction();
  useEffect(() => {
    if (!dialog.current?.open) dialog.current?.showModal();
  }, []);

  const submit = (event: FormEvent) => {
    event.preventDefault();
    run(async () => {
      const body = Object.fromEntries(Object.entries(form.read()).filter(([, v]) => v !== null));
      const created = await api.createTest(body);
      onClose();
      await onCreated(created.id);
    });
  };

  return (
    <dialog ref={dialog} onClose={onClose}>
      <form className="stack" onSubmit={submit}>
        <h1>New test</h1>
        <p className="muted small">Only the name is required; the rest can be filled in later.</p>
        <div className="grid-fields">{form.fields}</div>
        <div className="row end">
          <button type="button" className="btn" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn primary" disabled={busy}>Create</button>
        </div>
      </form>
    </dialog>
  );
}

export function App() {
  const toast = useToast();
  const { status, tests, test, data, loading, tab, setTab, select, reload } = useDashboard(toast);
  const [creating, setCreating] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem("crackmon-theme"));

  useEffect(() => {
    if (theme) {
      document.documentElement.dataset.theme = theme;
      localStorage.setItem("crackmon-theme", theme);
    }
  }, [theme]);

  const toggleTheme = () => {
    const dark = theme ? theme === "dark" : window.matchMedia("(prefers-color-scheme: dark)").matches;
    setTheme(dark ? "light" : "dark");
  };

  // the beam view has no meaning for single photographs
  const tabs = TABS.filter(([key]) => test?.analysis_mode !== "single" || key !== "beam");
  const active: TabKey = tabs.some(([key]) => key === tab) ? tab : "overview";
  const live = status?.live ?? null;

  const view = () => {
    if (!test || !data) {
      return (
        <div className="card">
          <p>Create a test to monitor a beam, or load the demo data:</p>
          <p><code>python tools/seed_demo.py</code></p>
        </div>
      );
    }
    // keyed by test, so that switching tests drops unsaved form and camera state
    switch (active) {
      case "overview": return <Overview key={test.id} test={test} data={data} />;
      case "monitor": return <Monitor key={test.id} test={test} data={data} live={live} reload={reload} />;
      case "beam": return <Beam key={test.id} test={test} data={data} />;
      case "cracks": return <Cracks key={test.id} test={test} data={data} />;
      case "setup": return <Setup key={test.id} test={test} data={data} reload={reload} onDeleted={() => select(null)} />;
      case "report": return <Report key={test.id} test={test} data={data} />;
    }
  };

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true" />
          <div><strong>Crack Monitor</strong><span>Concrete beam flexural testing</span></div>
        </div>
        <button type="button" className="btn primary block" onClick={() => setCreating(true)}>New test</button>
        <nav className="test-list" aria-label="Tests">
          {tests.map((t) => (
            <button type="button" key={t.id} className="test-item" aria-current={t.id === test?.id}
              onClick={() => select(t.id).catch((e: Error) => toast(e.message, true))}>
              {t.name}
              <span>{new Date(t.created_at * 1000).toLocaleDateString()} · {t.frame_count} frames · {t.status}</span>
            </button>
          ))}
        </nav>
        <div className="sidebar-foot">
          <span>{!status ? "Connecting…" : status.model_loaded ? `AI model loaded${status.model_kind === "roboflow" ? " (Roboflow)" : ""}` : "AI model missing"}</span>
          <button type="button" className="btn ghost small" onClick={toggleTheme}>Theme</button>
        </div>
      </aside>

      <main>
        <header className="page-head">
          <div>
            <h1>{test?.name ?? (loading ? "Loading…" : "Welcome")}</h1>
            {test && <div className="muted small">{[test.specimen_id, test.operator].filter(Boolean).join(" · ")}</div>}
          </div>
          {test && data && (
            <div className="row">
              {live?.running && live.test_id === test.id && <span className="badge critical">Live</span>}
              {data.summary.peak_passed && <span className="badge warning">Peak load passed</span>}
              <span className={`badge ${test.status === "active" ? "good" : ""}`}>{test.status}</span>
              <ActionButton className="btn small no-print" action={reload}>Refresh</ActionButton>
            </div>
          )}
        </header>
        {test && Boolean(test.is_demo) && data?.summary.data_sources.includes("simulated") && (
          <div className="banner">
            Demo data: the photographs are real, but load, temperature, humidity and specimen dimensions are SIMULATED. Do not read
            these as test results.
          </div>
        )}
        {test && (
          <div className="tabs" role="tablist">
            {tabs.map(([key, label]) => (
              <button type="button" role="tab" key={key} aria-selected={key === active} onClick={() => setTab(key)}>{label}</button>
            ))}
          </div>
        )}
        {view()}
      </main>

      {creating && (
        <NewTestDialog onClose={() => setCreating(false)} onCreated={async (id) => {
          await select(id, "monitor");
          toast("Test created. Add the unloaded image first, then mark the beam in Setup.");
        }} />
      )}
    </div>
  );
}
