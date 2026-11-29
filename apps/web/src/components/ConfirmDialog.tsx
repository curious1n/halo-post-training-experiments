import { useEffect, useId, useRef, type ReactNode } from "react";

interface ConfirmDialogProps {
  open: boolean;
  title: string;
  confirmLabel: string;
  cancelLabel?: string;
  confirmTone?: "primary" | "danger";
  onConfirm: () => void;
  onClose: () => void;
  children: ReactNode;
}

/**
 * Accessible native modal `<dialog>` confirmation gate.
 * Follows `dialog` modern web guidance:
 * - Uses native `showModal()` (no redundant role="dialog" or aria-modal, no manual focus trap).
 * - Uses level-1 heading `<h1>` inside modal scope referenced by `aria-labelledby`.
 * - Places `autofocus` on the safe Cancel button for destructive/state-changing actions.
 * - Resets `dialog.returnValue = ''` on close to prevent stale values across invocations.
 * - Progressive fallback for light-dismiss outside pointer click when `closedBy` is unsupported.
 */
export function ConfirmDialog({
  open,
  title,
  confirmLabel,
  cancelLabel = "Cancel & Go Back",
  confirmTone = "primary",
  onConfirm,
  onClose,
  children,
}: ConfirmDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const titleId = useId();
  const confirmedRef = useRef(false);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    if (open && !dialog.open) {
      confirmedRef.current = false;
      dialog.returnValue = "";
      dialog.showModal();
    } else if (!open && dialog.open) {
      dialog.close();
    }
  }, [open]);

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;

    const handleClose = () => {
      const value = dialog.returnValue;
      dialog.returnValue = "";
      if (value === "confirm" && !confirmedRef.current) {
        confirmedRef.current = true;
        onConfirm();
      }
      onClose();
    };

    dialog.addEventListener("close", handleClose);
    return () => dialog.removeEventListener("close", handleClose);
  }, [onClose, onConfirm]);

  // Progressive fallback for click-outside when closedby="any" is unsupported (Safari)
  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if ("closedBy" in HTMLDialogElement.prototype) return;

    const outside = (e: PointerEvent) => {
      const rect = dialog.getBoundingClientRect();
      return (
        e.clientX < rect.left ||
        e.clientX > rect.right ||
        e.clientY < rect.top ||
        e.clientY > rect.bottom
      );
    };

    let pressedOutside = false;
    const onDown = (e: PointerEvent) => {
      pressedOutside = outside(e);
    };
    const onUp = (e: PointerEvent) => {
      if (pressedOutside && outside(e) && dialog.open) {
        dialog.close("cancel");
      }
      pressedOutside = false;
    };

    dialog.addEventListener("pointerdown", onDown);
    dialog.addEventListener("pointerup", onUp);
    return () => {
      dialog.removeEventListener("pointerdown", onDown);
      dialog.removeEventListener("pointerup", onUp);
    };
  }, []);

  const confirmBtnClasses =
    confirmTone === "danger"
      ? "bg-red-800 hover:bg-red-900 text-white border-2 border-red-950"
      : "bg-[#0F4C5C] hover:bg-[#0A3642] text-white border-2 border-[#082B35]";

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby={titleId}
      {...({ closedby: "any" } as Record<string, string>)}
    >
      <div className="p-6 sm:p-7 space-y-5">
        <h1 id={titleId} className="text-2xl font-bold text-slate-900 leading-snug">
          {title}
        </h1>

        <div className="space-y-4 text-slate-800">{children}</div>

        <form method="dialog" className="flex flex-col-reverse sm:flex-row sm:justify-end gap-3 pt-3 border-t-2 border-slate-200">
          <button
            type="submit"
            value="cancel"
            autoFocus
            className="tap-target px-5 py-3 rounded-xl font-bold text-slate-900 bg-slate-100 hover:bg-slate-200 border-2 border-slate-500 cursor-pointer"
          >
            {cancelLabel}
          </button>
          <button
            type="submit"
            value="confirm"
            className={`tap-target px-6 py-3 rounded-xl font-bold cursor-pointer ${confirmBtnClasses}`}
          >
            {confirmLabel}
          </button>
        </form>
      </div>
    </dialog>
  );
}
