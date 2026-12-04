import {
  createContext, useCallback, useContext, useRef, useState,
  type ButtonHTMLAttributes, type ReactNode,
} from "react";

type Notify = (message: string, isError?: boolean) => void;
const ToastContext = createContext<Notify>(() => {});
export const useToast = () => useContext(ToastContext);

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<{ id: number; message: string; isError: boolean }[]>([]);
  const next = useRef(0);
  const notify = useCallback<Notify>((message, isError = false) => {
    const id = ++next.current;
    setItems((list) => [...list, { id, message, isError }]);
    setTimeout(() => setItems((list) => list.filter((t) => t.id !== id)), isError ? 7000 : 3500);
  }, []);
  return (
    <ToastContext.Provider value={notify}>
      {children}
      <div className="toasts" role="status" aria-live="polite">
        {items.map((t) => <div key={t.id} className={t.isError ? "error" : ""}>{t.message}</div>)}
      </div>
    </ToastContext.Provider>
  );
}

/** Run an async action, reporting failures as a toast. */
export function useAction(): [boolean, (action: () => Promise<unknown>) => Promise<void>] {
  const notify = useToast();
  const [busy, setBusy] = useState(false);
  const run = useCallback(async (action: () => Promise<unknown>) => {
    setBusy(true);
    try {
      await action();
    } catch (error) {
      notify(error instanceof Error ? error.message : String(error), true);
    } finally {
      setBusy(false);
    }
  }, [notify]);
  return [busy, run];
}

type ActionProps = Omit<ButtonHTMLAttributes<HTMLButtonElement>, "onClick"> & { action: () => Promise<unknown> };

/** A button that stays disabled while its action runs. */
export function ActionButton({ action, className = "btn", disabled, ...rest }: ActionProps) {
  const [busy, run] = useAction();
  return <button type="button" {...rest} className={className} disabled={busy || disabled} onClick={() => run(action)} />;
}

export function Card({ title, aside, children, className = "" }: {
  title?: ReactNode; aside?: ReactNode; children: ReactNode; className?: string;
}) {
  return (
    <section className={`card ${className}`}>
      {(title || aside) && <header>{title && <h2>{title}</h2>}{aside}</header>}
      {children}
    </section>
  );
}

export function Stats({ rows }: { rows: [string, ReactNode][] }) {
  return (
    <dl className="stats">
      {rows.map(([label, value]) => [<dt key={`t-${label}`}>{label}</dt>, <dd key={`d-${label}`}>{value}</dd>])}
    </dl>
  );
}

export interface Tip { x: number; y: number; text: string }

export function Tooltip({ tip }: { tip: Tip | null }) {
  if (!tip) return null;
  const left = Math.max(8, Math.min(tip.x + 14, window.innerWidth - 230));
  const top = tip.y > 110 ? tip.y - 90 : tip.y + 16;
  return <div className="tooltip" style={{ left, top }}>{tip.text}</div>;
}
