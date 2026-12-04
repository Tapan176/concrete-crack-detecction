// Server state for the dashboard: the test list, the selected test and its series.
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type { Series, ServerStatus, Test, TestSummaryRow } from "./types";

export const TABS = [
  ["overview", "Overview"],
  ["monitor", "Monitor"],
  ["beam", "Beam view"],
  ["cracks", "Cracks"],
  ["setup", "Setup & data"],
  ["report", "Report"],
] as const;
export type TabKey = (typeof TABS)[number][0];

interface State {
  status: ServerStatus | null;
  tests: TestSummaryRow[];
  test: Test | null;
  data: Series | null;
  loading: boolean;
}

function readHash(): { id: number | null; tab: TabKey } {
  const [id, tab] = location.hash.slice(1).split("/");
  return { id: Number(id) || null, tab: TABS.some(([key]) => key === tab) ? (tab as TabKey) : "overview" };
}

export function useDashboard(onError: (message: string, isError?: boolean) => void) {
  const [state, setState] = useState<State>({ status: null, tests: [], test: null, data: null, loading: true });
  const [tab, setTab] = useState<TabKey>(() => readHash().tab);
  const selected = useRef<number | null>(readHash().id);
  const sequence = useRef(0);

  const reload = useCallback(async () => {
    const mine = ++sequence.current;
    const [status, tests] = await Promise.all([api.status(), api.tests()]);
    const id = tests.some((t) => t.id === selected.current) ? selected.current : (tests[0]?.id ?? null);
    const [test, data] = id ? await Promise.all([api.test(id), api.series(id)]) : [null, null];
    // a newer reload (another test clicked) wins over a slow older one
    if (mine !== sequence.current) return;
    selected.current = id;
    setState({ status, tests, test, data, loading: false });
  }, []);

  const select = useCallback(async (id: number | null, nextTab?: TabKey) => {
    selected.current = id;
    if (nextTab) setTab(nextTab);
    await reload();
  }, [reload]);

  useEffect(() => {
    reload().catch((error: Error) => {
      setState((s) => ({ ...s, loading: false }));
      onError(error.message, true);
    });
  }, [reload, onError]);

  useEffect(() => {
    if (state.test) history.replaceState(null, "", `#${state.test.id}/${tab}`);
  }, [state.test, tab]);

  // while a live session runs, pull new results as frames are analysed
  const running = state.status?.live?.running ?? false;
  const analysed = useRef(0);
  useEffect(() => {
    if (!running) return;
    let pending = false;
    const timer = setInterval(async () => {
      if (pending || document.hidden) return;
      pending = true;
      try {
        const status = await api.status();
        const count = status.live?.frames_analysed ?? 0;
        if (!status.live?.running || count !== analysed.current) {
          analysed.current = count;
          await reload();
        }
      } catch {
        /* server restarting */
      }
      pending = false;
    }, 3000);
    return () => clearInterval(timer);
  }, [running, reload]);

  return { ...state, tab, setTab, select, reload };
}
