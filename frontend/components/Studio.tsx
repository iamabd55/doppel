"use client";
import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import Motion from "./Motion";
import {
  ArrowUpRight,
  Upload,
  Image as ImageIcon,
  Menu,
  X,
  LoaderCircle,
  ScanLine,
  Layers,
  AlertCircle,
} from "lucide-react";
import Brand from "./Brand";
import { Guide, SampleFrame } from "./Guide";
import Results from "./Results";
import {
  Analysis,
  Photo,
  Limits,
  defaults,
  origin,
  detectorIds,
  ruleIds,
} from "./model";

function formatList(limits: Limits) {
  return limits.formats.map((f) => (f === "JPEG" ? "JPG" : f)).join(", ");
}
function limitText(limits: Limits) {
  return (
    (limits.max_file_bytes / 1048576).toLocaleString("en-US") +
    " MiB · " +
    limits.max_pixels.toLocaleString("en-US") +
    " pixels · " +
    limits.max_side.toLocaleString("en-US") +
    " px longest side"
  );
}
export default function Studio() {
  const [limits, setLimits] = useState(defaults),
    [menu, setMenu] = useState(false),
    [drag, setDrag] = useState(false);
  const [photo, setPhoto] = useState<Photo | null>(null),
    [result, setResult] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [reading, setReading] = useState(false);
  const input = useRef<HTMLInputElement>(null),
    generation = useRef(0),
    request = useRef<AbortController | null>(null);
  useEffect(() => {
    const abort = new AbortController();
    fetch(origin + "/api/v1/capabilities", { signal: abort.signal })
      .then(async (r) => {
        if (r.ok) setLimits(await r.json());
      })
      .catch(() => {});
    return () => {
      abort.abort();
      request.current?.abort();
      generation.current++;
    };
  }, []);
  useEffect(
    () => () => {
      if (photo) URL.revokeObjectURL(photo.url);
    },
    [photo],
  );
  function clear() {
    generation.current++;
    setPhoto(null);
    setResult(null);
    setReading(false);
    setError("");
    window.scrollTo({ top: 0, behavior: "instant" });
  }
  async function select(load: () => Promise<File>) {
    if (request.current) return;
    const version = ++generation.current;
    setError("");
    setReading(true);
    setPhoto(null);
    let url = "";
    try {
      const file = await load();
      const allowed = limits.formats.map((f) => "image/" + f.toLowerCase());
      if (file.type && !allowed.includes(file.type))
        throw new Error(
          "That file type isn’t supported. Choose " + formatList(limits) + ".",
        );
      if (file.size > limits.max_file_bytes)
        throw new Error(
          "This image is too large. Limits: " + limitText(limits) + ".",
        );
      url = URL.createObjectURL(file);
      const img = new Image();
      img.src = url;
      try {
        await img.decode();
      } catch {
        throw new Error("We couldn’t read this image. Try exporting it again.");
      }
      if (
        Math.max(img.naturalWidth, img.naturalHeight) > limits.max_side ||
        img.naturalWidth * img.naturalHeight > limits.max_pixels
      )
        throw new Error(
          "This image is too large. Limits: " + limitText(limits) + ".",
        );
      if (version === generation.current) {
        setPhoto({
          file,
          url,
          width: img.naturalWidth,
          height: img.naturalHeight,
        });
        url = "";
      }
    } catch (e) {
      if (version === generation.current)
        setError(e instanceof Error ? e.message : "Could not open the image.");
    } finally {
      if (url) URL.revokeObjectURL(url);
      if (version === generation.current) setReading(false);
    }
  }
  async function analyze() {
    if (!photo || request.current) return;
    const abort = new AbortController();
    request.current = abort;
    setBusy(true);
    setError("");
    try {
      const body = new FormData();
      body.append("image", photo.file);
      const query = new URLSearchParams();
      [...detectorIds, ...ruleIds].forEach((id) => query.append("mask", id));
      const response = await fetch(origin + "/api/v1/analyze?" + query, {
        method: "POST",
        body,
        signal: abort.signal,
      });
      if (!response.ok) {
        const details = (await response.json().catch(() => null))?.error;
        if (details?.code === "busy")
          throw new Error(
            "Doppel is busy right now. Wait a moment and try again.",
          );
        if (response.status === 503)
          throw new Error(
            details?.message || "The analysis service is unavailable. Try again shortly.",
          );
        throw new Error(
          details?.message ||
            "Analysis failed. Try again or choose another image.",
        );
      }
      setResult(await response.json());
      window.scrollTo({ top: 0, behavior: "instant" });
    } catch (e) {
      if (!abort.signal.aborted)
        setError(
          e instanceof TypeError
            ? "Doppel can’t be reached. Check your connection and try again."
            : e instanceof Error
              ? e.message
              : "Analysis failed.",
        );
    } finally {
      request.current = null;
      setBusy(false);
    }
  }
  if (photo && result)
    return <Results photo={photo} result={result} reset={clear} />;
  return (
    <main id="main" className="studio">
      <Motion />
      <nav className="topnav" aria-label="Main">
        <Brand />
        <div
          className={"navlinks " + (menu ? "open" : "")}
          onClick={() => setMenu(false)}
        >
          <a href="#home">Home</a>
          <a href="#how">How it works</a>
          <a href="#detectors">Detectors</a>
          <Link href="/methodology">Methodology</Link>
        </div>
        <a
          className="btn primary navcta"
          href="#upload"
          onClick={() => setMenu(false)}
        >
          Analyze image <ArrowUpRight size={16} />
        </a>
        <button
          className="mobilemenu"
          aria-label="Toggle navigation"
          aria-expanded={menu}
          onClick={() => setMenu(!menu)}
        >
          {menu ? <X /> : <Menu />}
        </button>
      </nav>
      <div className="heropanel" id="home">
        <div className="arc arc-left" aria-hidden="true" />
        <div className="arc arc-right" aria-hidden="true" />
        <header className="headline" data-reveal>
          <h1>
            Spot the <em>duplicates</em>
            <br className="desktop" />{" "}
            hiding in a photo.
          </h1>
          <p>
            Doppel checks photos for copy-move editing and shows you
            <br className="desktop" /> where to look closer.
          </p>
        </header>
        <div
          id="upload"
          data-reveal
          className={
            "upload " + (drag ? "drag " : "") + (error ? "invalid" : "")
          }
          onDragOver={(e) => {
            e.preventDefault();
            if (!busy) setDrag(true);
          }}
          onDragLeave={(e) => {
            if (!e.currentTarget.contains(e.relatedTarget as Node))
              setDrag(false);
          }}
          onDrop={(e) => {
            e.preventDefault();
            setDrag(false);
            const f = e.dataTransfer.files[0];
            if (f) void select(async () => f);
          }}
        >
          <input
            ref={input}
            type="file"
            className="hidden"
            aria-label="Choose photo"
            accept={limits.formats
              .map((f) => "image/" + f.toLowerCase())
              .join(",")}
            onChange={(e) => {
              const f = e.target.files?.[0];
              e.target.value = "";
              if (f) void select(async () => f);
            }}
          />
          {photo ? (
            <>
              <div className={"fileline " + (busy ? "scanning" : "")}>
                <img src={photo.url} alt="Selected photo" />
                <div>
                  <b>{photo.file.name}</b>
                  <p>
                    {photo.width} × {photo.height} ·{" "}
                    {(photo.file.size / 1024).toFixed(0)} KiB
                  </p>
                </div>
              </div>
              <div className="actions">
                <button
                  className="btn primary"
                  disabled={busy}
                  onClick={analyze}
                >
                  {busy ? <LoaderCircle className="spin" /> : <ScanLine />}
                  {busy ? "Analyzing…" : error ? "Try again" : "Analyze image"}
                </button>
                <button disabled={busy} onClick={() => input.current?.click()}>
                  Replace
                </button>
                <button disabled={busy} onClick={clear}>
                  Remove
                </button>
              </div>
            </>
          ) : (
            <>
              <button className="drop" onClick={() => input.current?.click()}>
                <span className="uploadicon">
                  <Upload size={22} />
                </span>
                <strong>
                  {drag ? "Release to upload" : "Drop an image here"}
                </strong>
                <span className="limits">
                  {formatList(limits)} · {limitText(limits)}
                </span>
              </button>
              <div className="actions">
                <button
                  className="btn primary"
                  onClick={() => input.current?.click()}
                >
                  <Upload size={17} /> Browse images
                </button>
                <button
                  className="btn outline"
                  onClick={() =>
                    select(async () => {
                      const r = await fetch("/assets/launch-study.png");
                      if (!r.ok)
                        throw new Error(
                          "Sample unavailable. Choose an image instead.",
                        );
                      return new File([await r.blob()], "launch-study.png", {
                        type: "image/png",
                      });
                    })
                  }
                >
                  <ImageIcon size={17} /> Try a sample
                </button>
              </div>
            </>
          )}
          <div role="status">
            {reading
              ? "Opening image…"
              : busy
                ? "Checking for duplicated regions…"
                : ""}
          </div>
          {error && (
            <div className="error" role="alert">
              <AlertCircle size={17} />
              {error}
            </div>
          )}
        </div>
        <div className="hero-frame" data-reveal>
          <div className="floatcard left" aria-hidden="true">
            <Layers size={20} />
            <span>
              Inspection layer<b>Region overlay</b>
            </span>
          </div>
          <SampleFrame />
          <div className="floatcard right" aria-hidden="true">
            <ScanLine size={20} />
            <span>
              Copy-move example<b>Repeated tower</b>
            </span>
          </div>
        </div>
      </div>
      <Guide />
    </main>
  );
}
