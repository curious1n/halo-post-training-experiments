import {
  AlertOctagon,
  Bell,
  BookOpenCheck,
  OctagonX,
  PauseCircle,
  Pill,
} from "lucide-react";
import type { ProposedAction } from "../types/medical";

export const ACTION_META: Record<
  ProposedAction,
  {
    label: string;
    shortExplanation: string;
    badgeClass: string;
    cardBorderClass: string;
    Icon: typeof Bell;
  }
> = {
  create_reminder: {
    label: "Daily Reminder Draft",
    shortExplanation: "Active recurring medication — confirm times below to add to Today.",
    badgeClass: "bg-[#0F4C5C] text-white border-[#082B35]",
    cardBorderClass: "border-[#0F4C5C]",
    Icon: Bell,
  },
  log_history_event: {
    label: "Past Dose (Caregiver Log)",
    shortExplanation: "Already taken in the past — logs to History only, never creates a daily alarm.",
    badgeClass: "bg-indigo-800 text-white border-indigo-950",
    cardBorderClass: "border-indigo-700",
    Icon: BookOpenCheck,
  },
  mark_held: {
    label: "Temporarily On Hold",
    shortExplanation: "Temporarily paused — will pause matching active reminder until resume condition.",
    badgeClass: "bg-amber-800 text-white border-amber-950",
    cardBorderClass: "border-amber-700",
    Icon: PauseCircle,
  },
  mark_discontinued: {
    label: "Permanently Stopped",
    shortExplanation: "Discontinued by doctor — will stop matching active reminder so it is not taken.",
    badgeClass: "bg-red-800 text-white border-red-950",
    cardBorderClass: "border-red-700",
    Icon: OctagonX,
  },
  prn_no_schedule: {
    label: "As-Needed (No Daily Alarm)",
    shortExplanation: "Take only when needed — saved for reference without daily reminders.",
    badgeClass: "bg-slate-700 text-white border-slate-900",
    cardBorderClass: "border-slate-500",
    Icon: Pill,
  },
  needs_review: {
    label: "Needs Pharmacist / Caregiver Check",
    shortExplanation: "Unclear, unreadable, or conflicting — kept unscheduled until verified.",
    badgeClass: "bg-rose-900 text-white border-rose-950",
    cardBorderClass: "border-rose-800",
    Icon: AlertOctagon,
  },
};

export function ActionBadge({ action }: { action: ProposedAction }) {
  const meta = ACTION_META[action] || ACTION_META.needs_review;
  const Icon = meta.Icon;
  return (
    <span
      className={`inline-flex items-center gap-2 px-3 py-1.5 rounded-lg border-2 text-sm font-bold ${meta.badgeClass}`}
    >
      <Icon className="w-4 h-4 shrink-0" aria-hidden="true" />
      <span>{meta.label}</span>
    </span>
  );
}
