import {
  AlertOctagon,
  AlertTriangle,
  Info,
  ShieldAlert,
} from "lucide-react";
import type { SafetyFlag } from "../types/medical";

interface SafetyBannerProps {
  flags: SafetyFlag[];
  title?: string;
}

const SEVERITY_ORDER: Record<SafetyFlag["severity"], number> = {
  critical: 0,
  warning: 1,
  info: 2,
};

const SEVERITY_STYLES: Record<
  SafetyFlag["severity"],
  {
    box: string;
    badge: string;
    label: string;
    Icon: typeof AlertOctagon;
  }
> = {
  critical: {
    box: "bg-red-50 border-red-700 text-red-950",
    badge: "bg-red-800 text-white",
    label: "Important Safety Alert",
    Icon: AlertOctagon,
  },
  warning: {
    box: "bg-amber-50 border-amber-700 text-amber-950",
    badge: "bg-amber-800 text-white",
    label: "Please Check Carefully",
    Icon: AlertTriangle,
  },
  info: {
    box: "bg-sky-50 border-sky-700 text-sky-950",
    badge: "bg-sky-800 text-white",
    label: "Helpful Note",
    Icon: Info,
  },
};

export function SafetyBanner({ flags, title }: SafetyBannerProps) {
  if (!flags || flags.length === 0) return null;

  const sorted = [...flags].sort(
    (a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity],
  );

  return (
    <section
      aria-label={title || "Safety Alerts"}
      className="space-y-3"
    >
      <div className="flex items-center gap-2 text-slate-900 font-bold">
        <ShieldAlert className="w-6 h-6 text-red-800 shrink-0" aria-hidden="true" />
        <h2 className="text-xl font-bold">
          {title || `Safety & Verification Notices (${sorted.length})`}
        </h2>
      </div>
      <ul className="space-y-3 list-none p-0 m-0" role="list">
        {sorted.map((flag, idx) => {
          const style = SEVERITY_STYLES[flag.severity] || SEVERITY_STYLES.warning;
          const Icon = style.Icon;
          return (
            <li
              key={`${flag.code}-${idx}`}
              className={`rounded-xl border-2 p-4 flex items-start gap-3 ${style.box}`}
            >
              <Icon className="w-6 h-6 shrink-0 mt-0.5" aria-hidden="true" />
              <div className="space-y-1.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span
                    className={`inline-block px-2.5 py-0.5 rounded-md text-sm font-bold ${style.badge}`}
                  >
                    {style.label}
                  </span>
                  <span className="text-sm font-semibold opacity-85">
                    {flag.code.replace(/_/g, " ")}
                  </span>
                </div>
                <p className="m-0 font-medium reading-prose">{flag.message}</p>
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}
