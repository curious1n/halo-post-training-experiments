import { Maximize2, RotateCw, X, ZoomIn, ZoomOut, RotateCcw } from "lucide-react";
import { useEffect, useId, useRef, useState } from "react";

interface ZoomableDocProps {
  imageUrl: string;
  fileName: string;
}

const ZOOM_STEPS = [1, 1.4, 1.9, 2.5, 3.2];

/**
 * Side-by-side zoomable original document viewer with rotation and full-screen native `<dialog>` lightbox.
 */
export function ZoomableDoc({ imageUrl, fileName }: ZoomableDocProps) {
  const [zoomIdx, setZoomIdx] = useState(0);
  const [rotation, setRotation] = useState(0);
  const [lightboxOpen, setLightboxOpen] = useState(false);
  const lightboxRef = useRef<HTMLDialogElement | null>(null);
  const lightboxTitleId = useId();

  const zoom = ZOOM_STEPS[zoomIdx];

  useEffect(() => {
    const dialog = lightboxRef.current;
    if (!dialog) return;
    if (lightboxOpen && !dialog.open) {
      dialog.showModal();
    } else if (!lightboxOpen && dialog.open) {
      dialog.close();
    }
  }, [lightboxOpen]);

  useEffect(() => {
    const dialog = lightboxRef.current;
    if (!dialog) return;
    const onClose = () => setLightboxOpen(false);
    dialog.addEventListener("close", onClose);
    return () => dialog.removeEventListener("close", onClose);
  }, []);

  // Progressive light-dismiss fallback for browsers without <dialog closedby="any">
  useEffect(() => {
    const dialog = lightboxRef.current;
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
        dialog.close();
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

  const zoomIn = () => setZoomIdx((i) => Math.min(ZOOM_STEPS.length - 1, i + 1));
  const zoomOut = () => setZoomIdx((i) => Math.max(0, i - 1));
  const resetView = () => {
    setZoomIdx(0);
    setRotation(0);
  };
  const rotate = () => setRotation((r) => (r + 90) % 360);

  return (
    <div className="cm-card bg-white border-2 border-slate-400 rounded-2xl overflow-hidden flex flex-col">
      <div className="p-3 sm:p-4 bg-slate-100 border-b-2 border-slate-300 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-bold text-slate-900 m-0">
            Original Photo
          </h2>
          <p className="text-sm text-slate-700 m-0 break-all">{fileName}</p>
        </div>

        <div className="flex flex-wrap items-center gap-2" role="group" aria-label="Photo zoom and rotation controls">
          <button
            type="button"
            onClick={zoomOut}
            disabled={zoomIdx === 0}
            aria-label="Zoom out photo"
            className="tap-target px-3 py-2 rounded-lg bg-white border-2 border-slate-500 font-bold text-slate-900 hover:bg-slate-200 disabled:opacity-45 cursor-pointer inline-flex items-center gap-1.5"
          >
            <ZoomOut className="w-5 h-5" aria-hidden="true" />
            <span className="sr-only sm:not-sr-only text-sm">Out</span>
          </button>

          <span
            className="px-2.5 py-1.5 rounded-lg bg-slate-200 text-slate-900 font-bold text-sm"
            aria-live="polite"
          >
            {Math.round(zoom * 100)}%
          </span>

          <button
            type="button"
            onClick={zoomIn}
            disabled={zoomIdx === ZOOM_STEPS.length - 1}
            aria-label="Zoom in photo"
            className="tap-target px-3 py-2 rounded-lg bg-white border-2 border-slate-500 font-bold text-slate-900 hover:bg-slate-200 disabled:opacity-45 cursor-pointer inline-flex items-center gap-1.5"
          >
            <ZoomIn className="w-5 h-5" aria-hidden="true" />
            <span className="sr-only sm:not-sr-only text-sm">In</span>
          </button>

          <button
            type="button"
            onClick={rotate}
            aria-label="Rotate photo 90 degrees"
            className="tap-target px-3 py-2 rounded-lg bg-white border-2 border-slate-500 font-bold text-slate-900 hover:bg-slate-200 cursor-pointer inline-flex items-center gap-1.5"
          >
            <RotateCw className="w-5 h-5" aria-hidden="true" />
          </button>

          {(zoomIdx > 0 || rotation !== 0) && (
            <button
              type="button"
              onClick={resetView}
              aria-label="Reset photo zoom and rotation"
              className="tap-target px-3 py-2 rounded-lg bg-white border-2 border-slate-500 font-bold text-slate-900 hover:bg-slate-200 cursor-pointer inline-flex items-center gap-1.5"
            >
              <RotateCcw className="w-5 h-5" aria-hidden="true" />
              <span className="text-sm">Reset</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setLightboxOpen(true)}
            aria-label="Open full-screen photo view"
            className="tap-target px-3 py-2 rounded-lg bg-[#0F4C5C] text-white border-2 border-[#082B35] font-bold hover:bg-[#0A3642] cursor-pointer inline-flex items-center gap-1.5"
          >
            <Maximize2 className="w-5 h-5" aria-hidden="true" />
            <span className="text-sm">Full Screen</span>
          </button>
        </div>
      </div>

      <div
        className="overflow-auto bg-slate-900/5 p-3 block"
        style={{ maxBlockSize: "38rem", minBlockSize: "18rem" }}
        tabIndex={0}
        aria-label="Scrollable photo preview. Use zoom buttons above to inspect fine print."
      >
        <div
          className={zoom === 1 ? "mx-auto" : ""}
          style={{
            width: `${zoom * 100}%`,
            maxWidth: zoom === 1 ? "100%" : "none",
            transition: "width 140ms ease",
          }}
        >
          <img
            src={imageUrl}
            alt={`Uploaded medical document photo: ${fileName}`}
            className="block w-full h-auto rounded-lg shadow-sm border border-slate-300"
            style={{
              transform: rotation ? `rotate(${rotation}deg)` : undefined,
              transformOrigin: "center center",
            }}
          />
        </div>
      </div>

      <p className="px-4 py-2.5 m-0 text-sm text-slate-700 bg-slate-50 border-t border-slate-200">
        Compare each item on the right directly against this photo before confirming.
      </p>

      {/* Native full-screen lightbox dialog */}
      <dialog
        ref={lightboxRef}
        className="lightbox-dialog"
        aria-labelledby={lightboxTitleId}
        {...({ closedby: "any" } as Record<string, string>)}
      >
        <div className="p-4 sm:p-5 bg-slate-100 border-b-2 border-slate-300 flex flex-wrap items-center justify-between gap-3 sticky top-0 z-10">
          <h1 id={lightboxTitleId} className="text-xl font-bold text-slate-900 m-0">
            Full-Screen Photo: {fileName}
          </h1>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={zoomOut}
              disabled={zoomIdx === 0}
              className="tap-target px-3 py-2 rounded-lg bg-white border-2 border-slate-500 font-bold text-slate-900 disabled:opacity-45 cursor-pointer"
            >
              Zoom Out
            </button>
            <button
              type="button"
              onClick={zoomIn}
              disabled={zoomIdx === ZOOM_STEPS.length - 1}
              className="tap-target px-3 py-2 rounded-lg bg-white border-2 border-slate-500 font-bold text-slate-900 disabled:opacity-45 cursor-pointer"
            >
              Zoom In ({Math.round(zoom * 100)}%)
            </button>
            <button
              type="button"
              onClick={() => setLightboxOpen(false)}
              autoFocus
              className="tap-target px-4 py-2 rounded-lg bg-slate-900 text-white font-bold inline-flex items-center gap-1.5 cursor-pointer"
            >
              <X className="w-5 h-5" aria-hidden="true" />
              Close
            </button>
          </div>
        </div>
        <div className="p-4 overflow-auto bg-slate-900/10 block">
          <div
            className={zoom === 1 ? "mx-auto" : ""}
            style={{ width: `${zoom * 100}%`, maxWidth: zoom === 1 ? "100%" : "none" }}
          >
            <img
              src={imageUrl}
              alt={`Full-screen medical document photo: ${fileName}`}
              className="block w-full h-auto rounded-lg"
              style={{
                transform: rotation ? `rotate(${rotation}deg)` : undefined,
              }}
            />
          </div>
        </div>
      </dialog>
    </div>
  );
}
