import React, { useEffect, useImperativeHandle, useRef, useState } from 'react';
import { OpenSheetMusicDisplay } from 'opensheetmusicdisplay';
import { Loader2, ZoomIn, ZoomOut, RotateCcw, AlertCircle } from 'lucide-react';
import type { SyncMap } from '../api/client';
import { timeToScorePosition } from '../utils/sync';

export interface ScoreViewerHandle {
  syncToTime: (timeSec: number) => void;
  resetCursor: () => void;
  printScore: (title?: string) => boolean;
}

interface ScoreViewerProps {
  xmlText: string | null;
  syncMap: SyncMap | null;
  isLoading?: boolean;
}

interface CursorStepEntry {
  totalBeats: number;
  stepIndex: number;
}

function isAbortError(err: unknown): boolean {
  if (!err || typeof err !== 'object') return false;
  const name = (err as { name?: string }).name;
  const message = (err as { message?: string }).message || '';
  return name === 'AbortError' || /abort/i.test(message);
}

export const ScoreViewer = React.forwardRef<ScoreViewerHandle, ScoreViewerProps>(
  ({ xmlText, syncMap, isLoading }, ref) => {
    const containerRef = useRef<HTMLDivElement | null>(null);
    const osmdRef = useRef<OpenSheetMusicDisplay | null>(null);
    const cursorStepsRef = useRef<CursorStepEntry[]>([]);
    const currentStepIdxRef = useRef<number>(0);
    const renderedZoomRef = useRef<number>(0.85);
    const [zoom, setZoom] = useState<number>(0.85);
    const [renderError, setRenderError] = useState<string | null>(null);
    const [isRendering, setIsRendering] = useState<boolean>(false);

    // Helper: index every OSMD cursor step to its continuous quarter-note timestamp once after render.
    const indexCursorSteps = (osmd: OpenSheetMusicDisplay) => {
      const steps: CursorStepEntry[] = [];
      try {
        osmd.cursor.show();
        osmd.cursor.reset();
        const maxSteps = 20000;
        let step = 0;
        while (!osmd.cursor.iterator.EndReached && step < maxSteps) {
          const ts = osmd.cursor.iterator.CurrentSourceTimestamp;
          // OSMD timestamps are measured in whole notes; multiply by 4 for quarter-note beats.
          const totalBeats = ts ? ts.RealValue * 4 : 0;
          steps.push({ totalBeats, stepIndex: step });
          osmd.cursor.next();
          step += 1;
        }
        osmd.cursor.reset();
        currentStepIdxRef.current = 0;
      } catch {
        // Empty score or cursor unavailable
      }
      cursorStepsRef.current = steps;
    };

    // Instantiate, load, render, and dispose OSMD cleanly (OSMD 3.0 lifecycle).
    useEffect(() => {
      const container = containerRef.current;
      if (!container || !xmlText) {
        return;
      }

      let cancelled = false;
      setRenderError(null);
      setIsRendering(true);

      const osmd = new OpenSheetMusicDisplay(container, {
        autoResize: true,
        followCursor: true,
        drawTitle: true,
        drawComposer: true,
        drawPartNames: true,
        drawPartAbbreviations: true,
        drawMeasureNumbers: true,
        drawTimeSignatures: true,
        drawMetronomeMarks: true,
        cursorsOptions: [
          {
            type: 0,
            color: '#E8A33D',
            alpha: 0.45,
            follow: true,
          },
        ],
      });
      osmd.zoom = zoom;
      renderedZoomRef.current = zoom;
      osmdRef.current = osmd;

      osmd
        .load(xmlText)
        .then(() => {
          if (cancelled) return;
          osmd.render();
          indexCursorSteps(osmd);
          setIsRendering(false);
        })
        .catch((err: unknown) => {
          if (cancelled || isAbortError(err)) return;
          const msg = err instanceof Error ? err.message : String(err);
          setRenderError(msg);
          setIsRendering(false);
        });

      return () => {
        cancelled = true;
        cursorStepsRef.current = [];
        currentStepIdxRef.current = 0;
        osmdRef.current = null;
        try {
          osmd.clear();
          // OSMD 3.0 destroy() tears down ResizeObserver, listeners, and pending fetches.
          const maybeDestroy = (osmd as unknown as { destroy?: () => void }).destroy;
          if (typeof maybeDestroy === 'function') {
            maybeDestroy.call(osmd);
          } else {
            const maybeDispose = (osmd as unknown as { dispose?: () => void }).dispose;
            if (typeof maybeDispose === 'function') {
              maybeDispose.call(osmd);
            }
          }
        } catch {
          // Ignore teardown errors during fast unmount/re-render
        }
        container.innerHTML = '';
      };
      // Note: zoom changes are applied in the lightweight effect below to avoid re-parsing XML.
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [xmlText]);

    // Apply zoom smoothly without re-loading XML or double-rendering on initial mount.
    useEffect(() => {
      const osmd = osmdRef.current;
      if (!osmd || isRendering || !xmlText) return;
      if (Math.abs(renderedZoomRef.current - zoom) < 1e-4) return;
      try {
        osmd.zoom = zoom;
        renderedZoomRef.current = zoom;
        osmd.render();
        indexCursorSteps(osmd);
      } catch {
        // Ignore transient resize race
      }
    }, [zoom, isRendering, xmlText]);

    useImperativeHandle(
      ref,
      () => ({
        resetCursor() {
          const osmd = osmdRef.current;
          if (!osmd || cursorStepsRef.current.length === 0) return;
          try {
            osmd.cursor.show();
            osmd.cursor.reset();
            currentStepIdxRef.current = 0;
          } catch {
            // noop
          }
        },
        printScore(title?: string) {
          const container = containerRef.current;
          if (!container) return false;
          const svgs = Array.from(container.querySelectorAll('svg'));
          if (svgs.length === 0) return false;

          const safeTitle = (title || 'Song-to-Notes Score')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;');
          const markup = svgs
            .map((svg) => {
              const clone = svg.cloneNode(true) as SVGElement;
              clone.style.width = '100%';
              clone.style.height = 'auto';
              clone.style.display = 'block';
              return `<div class="score-page">${clone.outerHTML}</div>`;
            })
            .join('');

          const iframe = document.createElement('iframe');
          iframe.style.position = 'fixed';
          iframe.style.right = '0';
          iframe.style.bottom = '0';
          iframe.style.width = '0';
          iframe.style.height = '0';
          iframe.style.border = '0';
          iframe.setAttribute('aria-hidden', 'true');
          document.body.appendChild(iframe);

          const doc = iframe.contentDocument || iframe.contentWindow?.document;
          const win = iframe.contentWindow;
          if (!doc || !win) {
            iframe.remove();
            return false;
          }

          doc.open();
          doc.write(`<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>${safeTitle}</title>
  <style>
    @page { margin: 12mm; }
    * { box-sizing: border-box; }
    body { margin: 0; padding: 0; background: #fff; color: #111; }
    .score-page { width: 100%; margin: 0 0 12px 0; break-inside: avoid; }
    .score-page + .score-page { break-before: page; }
    svg { width: 100% !important; height: auto !important; display: block; }
  </style>
</head>
<body>${markup}</body>
</html>`);
          doc.close();

          const cleanup = () => window.setTimeout(() => iframe.remove(), 1000);
          win.addEventListener('afterprint', cleanup, { once: true });
          window.setTimeout(() => {
            win.focus();
            win.print();
          }, 150);
          return true;
        },
        syncToTime(timeSec: number) {
          const osmd = osmdRef.current;
          const steps = cursorStepsRef.current;
          if (!osmd || steps.length === 0) return;

          const { totalBeats } = timeToScorePosition(timeSec, syncMap);

          // Binary search for latest cursor step whose beat <= current playback beat.
          let lo = 0;
          let hi = steps.length - 1;
          let targetIdx = 0;
          while (lo <= hi) {
            const mid = (lo + hi) >> 1;
            if (steps[mid].totalBeats <= totalBeats + 1e-3) {
              targetIdx = mid;
              lo = mid + 1;
            } else {
              hi = mid - 1;
            }
          }

          if (targetIdx === currentStepIdxRef.current) return;

          try {
            osmd.cursor.show();
            if (targetIdx < currentStepIdxRef.current || targetIdx - currentStepIdxRef.current > 200) {
              osmd.cursor.reset();
              for (let i = 0; i < targetIdx; i += 1) {
                osmd.cursor.next();
              }
            } else {
              const delta = targetIdx - currentStepIdxRef.current;
              for (let i = 0; i < delta; i += 1) {
                osmd.cursor.next();
              }
            }
            currentStepIdxRef.current = targetIdx;
          } catch {
            // Cursor iterator already at end
          }
        },
      }),
      [syncMap]
    );

    return (
      <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden bg-studio-bg">
        {/* Toolbar */}
        <div className="flex items-center justify-between border-b border-studio-border bg-studio-surface/90 px-4 py-2">
          <span className="font-mono text-[11px] uppercase tracking-[0.18em] text-studio-muted">
            Interactive Sheet Music · OSMD 3.0
          </span>
          <div className="flex items-center gap-1.5">
            <button
              type="button"
              onClick={() => setZoom((z) => Math.max(0.45, Number((z - 0.1).toFixed(2))))}
              className="rounded-lg border border-studio-border bg-studio-bg p-1.5 text-studio-muted transition hover:border-amber-accent/60 hover:text-studio-text"
              title="Zoom out"
              aria-label="Zoom out"
            >
              <ZoomOut className="h-3.5 w-3.5" />
            </button>
            <span className="w-12 text-center font-mono text-xs text-studio-text">
              {Math.round(zoom * 100)}%
            </span>
            <button
              type="button"
              onClick={() => setZoom((z) => Math.min(1.8, Number((z + 0.1).toFixed(2))))}
              className="rounded-lg border border-studio-border bg-studio-bg p-1.5 text-studio-muted transition hover:border-amber-accent/60 hover:text-studio-text"
              title="Zoom in"
              aria-label="Zoom in"
            >
              <ZoomIn className="h-3.5 w-3.5" />
            </button>
            <button
              type="button"
              onClick={() => setZoom(0.85)}
              className="ml-1 rounded-lg border border-studio-border bg-studio-bg p-1.5 text-studio-muted transition hover:border-amber-accent/60 hover:text-studio-text"
              title="Reset zoom"
              aria-label="Reset zoom"
            >
              <RotateCcw className="h-3.5 w-3.5" />
            </button>
          </div>
        </div>

        {/* Ivory engraved paper viewport */}
        <div className="relative flex-1 overflow-auto p-4 sm:p-6">
          <div className="mx-auto min-h-[520px] max-w-6xl rounded-xl border border-paper-edge bg-paper px-4 py-6 shadow-[0_18px_50px_rgba(0,0,0,0.45)] sm:px-8 sm:py-8">
            {renderError ? (
              <div className="flex flex-col items-center justify-center gap-2 py-24 text-center text-red-700">
                <AlertCircle className="h-6 w-6" />
                <p className="text-sm font-medium">Could not render MusicXML score</p>
                <p className="max-w-md font-mono text-xs text-red-600/80">{renderError}</p>
              </div>
            ) : !xmlText ? (
              <div className="flex items-center justify-center py-24 text-sm text-neutral-500">
                No score loaded yet.
              </div>
            ) : null}

            <div id="osmd-score-container" ref={containerRef} className="w-full text-neutral-900" />
          </div>

          {(isLoading || isRendering) && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center bg-studio-bg/55 backdrop-blur-[2px]">
              <div className="flex items-center gap-2.5 rounded-full border border-studio-border bg-studio-surface px-4 py-2 text-xs font-medium text-studio-text shadow-lg">
                <Loader2 className="h-4 w-4 animate-spin text-amber-accent" />
                <span>Engraving sheet music…</span>
              </div>
            </div>
          )}
        </div>
      </div>
    );
  }
);

ScoreViewer.displayName = 'ScoreViewer';
