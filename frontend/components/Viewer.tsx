"use client";
import { useEffect, useRef, useState } from "react";
import { Maximize, Minus, Plus } from "lucide-react";
import {
  Analysis,
  Detector,
  detectors,
  Layer,
  Photo,
  rules,
  Rule,
} from "./model";

export default function Viewer({
  result,
  photo,
  layer,
  onEmpty,
}: {
  result: Analysis;
  photo: Photo;
  layer: Layer;
  onEmpty: (layer: Layer, empty: boolean) => void;
}) {
  const canvas = useRef<HTMLCanvasElement>(null),
    outline = useRef<HTMLCanvasElement>(null),
    stage = useRef<HTMLDivElement>(null),
    wrapper = useRef<HTMLDivElement>(null);
  const [fit, setFit] = useState(1),
    [zoom, setZoom] = useState(1),
    [pan, setPan] = useState({ x: 0, y: 0 });
  const [overlay, setOverlay] = useState(true),
    [opacity, setOpacity] = useState(55),
    [status, setStatus] = useState("loading");
  const points = useRef(new Map<number, { x: number; y: number }>());
  const detector = detectors[layer as Detector],
    label = detector?.name || rules[layer as Rule][0],
    color = detector?.color || "#ffb020";
  const reset = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };
  function magnify(factor: number) {
    setZoom((z) => Math.max(0.25, Math.min(16, z * factor)));
  }
  useEffect(() => {
    const el = stage.current!;
    const resize = new ResizeObserver(() =>
      setFit(
        Math.min(
          el.clientWidth / result.width,
          el.clientHeight / result.height,
        ),
      ),
    );
    resize.observe(el);
    const wheel = (e: WheelEvent) => {
      if (document.activeElement === el) {
        e.preventDefault();
        magnify(e.deltaY < 0 ? 1.1 : 1 / 1.1);
      }
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => {
      resize.disconnect();
      el.removeEventListener("wheel", wheel);
    };
  }, [result]);
  useEffect(() => {
    const ctx = canvas.current?.getContext("2d", { willReadFrequently: true });
    const border = outline.current?.getContext("2d");
    if (!ctx || !border) return;
    let live = true;
    ctx.clearRect(0, 0, result.width, result.height);
    border.clearRect(0, 0, result.width, result.height);
    setStatus("loading");
    setOverlay(true);
    const img = new Image();
    img.onload = () => {
      if (!live) return;
      ctx.drawImage(img, 0, 0);
      const pixels = ctx.getImageData(0, 0, result.width, result.height),
        arr = pixels.data;
      const rgb = [1, 3, 5].map((start) =>
        parseInt(color.slice(start, start + 2), 16),
      );
      const strokes = border.createImageData(result.width, result.height);
      const active = new Uint8Array(arr.length / 4);
      let count = 0;
      for (let n = 0; n < active.length; n++) {
        active[n] = Number(arr[n * 4] > 127);
        count += active[n];
      }
      for (let n = 0; n < active.length; n++) {
        const i = n * 4;
        if (!active[n]) {
          arr[i + 3] = 0;
          continue;
        }
        const x = n % result.width,
          y = Math.floor(n / result.width);
        const edge =
          !x ||
          x === result.width - 1 ||
          !active[n - 1] ||
          !active[n + 1] ||
          !active[n - result.width] ||
          !active[n + result.width];
        const phase = x + y;
        const stroke =
          !detector ||
          (layer === "sift"
            ? phase % 4 < 2
            : layer === "dct"
              ? phase % 10 < 6
              : phase % 12 < 6 || phase % 12 === 9);
        for (let c = 0; c < 3; c++) {
          arr[i + c] = rgb[c];
          if (edge && stroke) strokes.data[i + c] = rgb[c];
        }
        if (edge && stroke) strokes.data[i + 3] = 255;
        arr[i + 3] = 255;
      }
      ctx.putImageData(pixels, 0, 0);
      border.putImageData(strokes, 0, 0);
      setStatus(count ? "ready" : "empty");
      onEmpty(layer, !count);
    };
    img.onerror = () => {
      if (live) setStatus("error");
    };
    img.src = "data:image/png;base64," + result.masks[layer].data_base64;
    return () => {
      live = false;
    };
  }, [layer, color, detector, result, onEmpty]);
  return (
    <div className="viewer" ref={wrapper}>
      <div className="framehead">
        <span>{photo.file.name}</span>
        <span>
          {result.width} × {result.height}
        </span>
      </div>
      <div
        ref={stage}
        className="stage"
        data-lenis-prevent
        tabIndex={0}
        aria-label="Image viewer. Plus and minus zoom, zero fits, O toggles overlay."
        onKeyDown={(e) => {
          if (["+", "=", "-", "0", "o", "O"].includes(e.key)) {
            e.preventDefault();
            if (e.key === "0") reset();
            else if (e.key.toLowerCase() === "o") setOverlay((v) => !v);
            else magnify(e.key === "-" ? 0.8 : 1.25);
          }
        }}
        onPointerDown={(e) => {
          e.currentTarget.focus();
          e.currentTarget.setPointerCapture(e.pointerId);
          points.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
        }}
        onPointerMove={(e) => {
          const prev = points.current.get(e.pointerId);
          if (!prev) return;
          const other = [...points.current.entries()].find(
            ([id]) => id !== e.pointerId,
          )?.[1];
          if (other) {
            const before = Math.hypot(prev.x - other.x, prev.y - other.y);
            if (before > 1)
              magnify(
                Math.hypot(e.clientX - other.x, e.clientY - other.y) / before,
              );
          }
          const dx = e.clientX - prev.x,
            dy = e.clientY - prev.y;
          setPan((p) => ({
            x: p.x + dx / (other ? 2 : 1),
            y: p.y + dy / (other ? 2 : 1),
          }));
          points.current.set(e.pointerId, { x: e.clientX, y: e.clientY });
        }}
        onLostPointerCapture={(e) => points.current.delete(e.pointerId)}
      >
        <div
          className="imgstack"
          style={{
            width: result.width * fit * zoom,
            height: result.height * fit * zoom,
            transform:
              "translate(calc(-50% + " +
              pan.x +
              "px),calc(-50% + " +
              pan.y +
              "px))",
          }}
        >
          <img src={photo.url} alt="Uploaded photo" />
          <canvas
            aria-label={label + " localization mask"}
            ref={canvas}
            width={result.width}
            height={result.height}
            style={{
              opacity: overlay && status === "ready" ? opacity / 100 : 0,
            }}
          />
          <canvas
            ref={outline}
            width={result.width}
            height={result.height}
            aria-hidden="true"
            style={{ opacity: overlay && status === "ready" ? 1 : 0 }}
          />
        </div>
        <span className="legend">
          <i style={{ background: color }} />
          {label} ·{" "}
          {status === "empty"
            ? "No region to display"
            : overlay
              ? "Overlay"
              : "Original"}
        </span>
      </div>
      <div className="toolbar">
        <button aria-pressed={!overlay} onClick={() => setOverlay(false)}>
          Original
        </button>
        <button
          disabled={status !== "ready"}
          aria-pressed={overlay && status === "ready"}
          onClick={() => setOverlay(true)}
        >
          Overlay
        </button>
        <label>
          Opacity{" "}
          <input
            aria-label="Overlay opacity"
            type="range"
            value={opacity}
            onChange={(e) => setOpacity(+e.target.value)}
            disabled={!overlay || status !== "ready"}
          />
        </label>
        <button aria-label="Zoom out" onClick={() => magnify(0.8)}>
          <Minus />
        </button>
        <button aria-label="Zoom in" onClick={() => magnify(1.25)}>
          <Plus />
        </button>
        <button onClick={reset}>Fit</button>
        <button
          onClick={() => {
            setZoom(1 / fit);
            setPan({ x: 0, y: 0 });
          }}
        >
          100%
        </button>
        <button
          aria-label="Toggle fullscreen"
          onClick={() => {
            if (document.fullscreenElement) void document.exitFullscreen();
            else void wrapper.current?.requestFullscreen?.();
          }}
        >
          <Maximize />
        </button>
      </div>
      {status === "error" && (
        <p role="alert">This overlay could not be displayed.</p>
      )}
    </div>
  );
}
