"use client";
import { useEffect, useRef, useState } from "react";
import Link from "next/link";
import {
  ArrowUpRight,
  Upload,
  Image as ImageIcon,
  Menu,
  X,
  ScanLine,
  Layers,
  AlertCircle,
} from "lucide-react";
import Brand from "./Brand";
import { Guide, SampleFrame } from "./Guide";
import Results from "./Results";
import AnalysisScreen from "./AnalysisScreen";
import {
  Analysis,
  Photo,
  Limits,
  defaults,
  origin,
  useJobs,
  detectorIds,
  ruleIds,
  repositoryUrl,
} from "./model";
import {
  clearActiveJob,
  JobStatus,
  loadActiveJob,
  loadJobPreview,
  saveActiveJob,
  watchJob,
} from "./jobs";

function formatList(limits: Limits) {
  return limits.formats.map((f) => (f === "JPEG" ? "JPG" : f)).join(", ");
}

function GitHubLink({ mobile = false }: { mobile?: boolean }) {
  return (
    <a className={`btn navgithub ${mobile ? "navgithub-mobile" : "navgithub-desktop"}`} href={repositoryUrl}>
      <svg aria-hidden="true" width="17" height="17" viewBox="0 0 24 24" fill="currentColor">
        <path d="M12 .75C5.73.75.65 5.84.65 12.12c0 5.02 3.25 9.28 7.76 10.79.57.11.78-.25.78-.55v-2.11c-3.16.69-3.82-1.34-3.82-1.34-.52-1.31-1.27-1.66-1.27-1.66-1.04-.71.08-.70.08-.70 1.15.08 1.75 1.18 1.75 1.18 1.02 1.74 2.67 1.24 3.32.95.1-.73.4-1.24.72-1.52-2.52-.29-5.17-1.26-5.17-5.62 0-1.24.44-2.25 1.17-3.04-.12-.29-.51-1.44.11-3.01 0 0 .95-.30 3.12 1.16a10.9 10.9 0 0 1 5.68 0c2.17-1.46 3.12-1.16 3.12-1.16.62 1.57.23 2.72.11 3.01.73.79 1.17 1.80 1.17 3.04 0 4.37-2.65 5.33-5.18 5.61.41.35.77 1.04.77 2.10v3.11c0 .30.20.66.78.55 4.50-1.51 7.75-5.77 7.75-10.79C23.35 5.84 18.27.75 12 .75Z" />
      </svg>
      GitHub
    </a>
  );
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
  const [activeSection, setActiveSection] = useState("home");
  const [photo, setPhoto] = useState<Photo | null>(null),
    [result, setResult] = useState<Analysis | null>(null);
  const [busy, setBusy] = useState(false),
    [error, setError] = useState(""),
    [reading, setReading] = useState(false),
    [jobStage, setJobStage] = useState(""),
    [expiresAt, setExpiresAt] = useState<string | null>(null);
  const input = useRef<HTMLInputElement>(null),
    generation = useRef(0),
    request = useRef<AbortController | null>(null),
    idempotencyKey = useRef<string | null>(null);
  useEffect(() => {
    if (result || busy) return;
    const sections = Array.from(document.querySelectorAll<HTMLElement>(".studio #home, .studio section[id]"));
    const observer = new IntersectionObserver((entries) => {
      const current = entries.find((entry) => entry.isIntersecting)?.target.id;
      if (!current) return;
      setActiveSection(current);
      const hash = current === "home" ? "" : `#${current}`;
      if (location.hash === "#upload" && current === "home" && window.scrollY > 8) return;
      if (location.hash !== hash) history.replaceState(history.state, "", location.pathname + location.search + hash);
    }, { rootMargin: "-20% 0px -75% 0px" });
    sections.forEach((section) => observer.observe(section));
    return () => observer.disconnect();
  }, [result, busy]);
  useEffect(() => {
    const abort = new AbortController();
    fetch(origin + "/api/v1/capabilities", { signal: abort.signal })
      .then(async (r) => {
        if (r.ok) setLimits(await r.json());
      })
      .catch(() => {});

    if (useJobs) {
      const savedId = loadActiveJob();
      if (savedId) {
        const restoreAbort = new AbortController();
        request.current = restoreAbort;
        setBusy(true);
        setJobStage("Restoring…");
        void (async () => {
          try {
            const [preview, analysis] = await Promise.all([
              loadJobPreview(savedId, restoreAbort.signal),
              watchJob(savedId, restoreAbort.signal, (status: JobStatus) => {
                if (status.expires_at) setExpiresAt(status.expires_at);
                setJobStage(
                  status.status === "succeeded"
                    ? "Complete"
                    : status.status === "running"
                      ? "Analyzing…"
                      : "Queued…",
                );
              }),
            ]);
            if (!restoreAbort.signal.aborted) {
              setPhoto(preview);
              setResult(analysis);
            }
          } catch (e) {
            if (!restoreAbort.signal.aborted) {
              clearActiveJob();
              setError(
                e instanceof Error ? e.message : "Could not restore previous analysis.",
              );
            }
          } finally {
            if (request.current === restoreAbort) {
              request.current = null;
              setBusy(false);
              setJobStage("");
            }
          }
        })();
      }
    }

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
    idempotencyKey.current = null;
    clearActiveJob();
    setPhoto(null);
    setShowResults(false);
    setResult(null);
    setReading(false);
    setError("");
    setJobStage("");
    setExpiresAt(null);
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
          `This image is ${img.naturalWidth} × ${img.naturalHeight} pixels. Resize it to fit the ${limits.max_pixels.toLocaleString("en-US")}-pixel total limit and ${limits.max_side.toLocaleString("en-US")}-pixel longest side.`,
        );
      if (version === generation.current) {
        idempotencyKey.current = crypto.randomUUID();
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
    if (!photo?.file || request.current) return;
    const abort = new AbortController();
    request.current = abort;
    setBusy(true);
    setError("");
    try {
      const body = new FormData();
      body.append("image", photo.file);
      const query = new URLSearchParams();
      [...detectorIds, ...ruleIds].forEach((id) => query.append("mask", id));
      if (useJobs) setJobStage("Uploading…");
      const endpoint = useJobs ? "/api/v1/jobs?" : "/api/v1/analyze?";
      if (useJobs && !idempotencyKey.current) {
        idempotencyKey.current = crypto.randomUUID();
      }
      const headers: Record<string, string> = {};
      if (useJobs && idempotencyKey.current) {
        headers["Idempotency-Key"] = idempotencyKey.current;
      }
      const response = await fetch(origin + endpoint + query, {
        method: "POST",
        body,
        headers,
        credentials: useJobs ? "same-origin" : "omit",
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
      if (useJobs) {
        const job = await response.json();
        saveActiveJob(job.job_id);
        setJobStage("Queued…");
        const analysis = await watchJob(job.job_id, abort.signal, (status) => {
          if (status.expires_at) setExpiresAt(status.expires_at);
          setJobStage(
            status.status === "succeeded"
              ? "Complete"
              : status.status === "running"
                ? "Analyzing…"
                : "Queued…",
          );
        });
        setResult(analysis);
      } else {
        setResult(await response.json());
      }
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
      setJobStage("");
    }
  }
  const [showResults, setShowResults] = useState(false);
  useEffect(() => {
    if (!result) return;
    const timer = window.setTimeout(() => setShowResults(true), 450);
    return () => window.clearTimeout(timer);
  }, [result]);
  if (photo && result && showResults)
    return <Results photo={photo} result={result} reset={clear} expiresAt={expiresAt} />;
  if (busy || result) return <AnalysisScreen photo={photo} stage={result ? "Ready" : jobStage} />;
  return (
    <main id="main" className="studio">
      <nav className="topnav" aria-label="Main">
        <Brand />
        <div
          className={"navlinks " + (menu ? "open" : "")}
          onClick={() => setMenu(false)}
        >
          <a href="#home" aria-current={activeSection === "home" ? "location" : undefined}>Home</a>
          <a href="#how" aria-current={activeSection === "how" ? "location" : undefined}>How it works</a>
          <a href="#detectors" aria-current={activeSection === "detectors" ? "location" : undefined}>Detectors</a>
          <Link href="/methodology">Methodology</Link>
          <GitHubLink mobile />
        </div>
        <div className="navactions">
          <GitHubLink />
          <a
            className="btn primary navcta"
            href="#upload"
            onClick={() => setMenu(false)}
          >
            Analyze image <ArrowUpRight size={16} />
          </a>
        </div>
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
        <header className="headline">
          <h1>
            Spot the <em>duplicates</em>
            <br className="desktop" />{" "}
            hiding in a photo.
          </h1>
          <p>
            Three detectors check for copy-move edits. See where they flag
            <br className="desktop" /> a region and when they agree.
          </p>
        </header>
        <div
          id="upload"
          className={
            "upload " + (drag ? "drag " : "") + (error ? "invalid" : "")
          }
          onDragOver={(e) => {
            e.preventDefault();
            setDrag(true);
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
              <div className="fileline">
                <img src={photo.url} alt="Selected photo" />
                <div>
                  <b>{photo.file?.name || "Restored analysis"}</b>
                  <p>
                    {photo.width} × {photo.height}
                    {photo.file ? ` · ${(photo.file.size / 1024).toFixed(0)} KiB` : ""}
                  </p>
                </div>
              </div>
              <div className="actions">
                <button
                  className="btn primary"
                  onClick={analyze}
                >
                  <ScanLine />
                  {error ? "Try again" : "Analyze image"}
                </button>
                <button onClick={() => input.current?.click()}>
                  Replace
                </button>
                <button onClick={clear}>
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
                  <span className="pointer-upload">{drag ? "Release to upload" : "Drop an image here"}</span>
                  <span className="touch-upload">Tap to choose a photo</span>
                </strong>
                <span className="limits">
                  {formatList(limits)} · up to {(limits.max_file_bytes / 1048576).toLocaleString("en-US")} MiB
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
              <p className="limits upload-help"><a href="#faq">File limits</a></p>
            </>
          )}
          <div role="status">
            {reading ? "Opening image…" : ""}
          </div>
          {error && (
            <div className="error" role="alert">
              <AlertCircle size={17} />
              {error}
            </div>
          )}
        </div>
        <div className="hero-frame">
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
