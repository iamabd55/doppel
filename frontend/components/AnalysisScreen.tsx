import { useEffect, useRef, useState } from "react";
import { ScanLine } from "lucide-react";
import type { Photo } from "./model";
import styles from "./AnalysisScreen.module.css";

const headings: Record<string, string> = {
  "Uploading…": "Uploading your photo",
  "Queued…": "Your photo is queued",
  "Restoring…": "Reopening your analysis",
  Complete: "Loading your results",
  Ready: "Your results are ready",
};

export default function AnalysisScreen({ photo, stage }: { photo: Photo | null; stage: string }) {
  const [estimate, setEstimate] = useState(0);
  const elapsed = useRef(0);
  const running = !stage || stage === "Analyzing…";
  useEffect(() => {
    if (!running) return;
    const started = performance.now();
    const timer = window.setInterval(() => {
      const seconds = (elapsed.current + performance.now() - started) / 1000;
      const value = seconds < 6 ? seconds * 71 / 6
        : seconds < 18 ? 71 + (seconds - 6) * 18 / 12
        : Math.min(99, 89 + (seconds - 18) * 10 / 24);
      setEstimate(Math.floor(value));
      if (value >= 99) window.clearInterval(timer);
    }, 100);
    return () => {
      window.clearInterval(timer);
      elapsed.current += performance.now() - started;
    };
  }, [running]);

  const percent = stage === "Ready" ? 100 : stage === "Complete" ? 99 : estimate;
  const captions: Record<string, string> = {
    "Uploading…": "Sending your photo for analysis.",
    "Queued…": "Your photo is in line. The scan will start automatically.",
    "Restoring…": "Checking the status of your saved analysis.",
    Complete: "Retrieving the detector results.",
    Ready: "Opening your image inspection.",
  };
  const caption = captions[stage] || (percent < 71
    ? "Doppel is looking for details that repeat within your photo."
    : percent < 89 ? "The detectors look for copies even when a patch is rotated or resized."
    : percent < 99 ? "You’ll be able to inspect each detector’s highlighted regions."
    : "Still processing. Your results will open as soon as they arrive.");
  return (
    <main id="main" className={styles.screen}>
      <img className={styles.brand} src="/assets/doppel.svg" alt="Doppel" width="110" height="41" />
      <div className={styles.content}>
        <div className={styles.frame} aria-hidden="true">
          <div className={styles.slide}>
            <div className={styles.preview}>
              {photo ? <img src={photo.url} alt="" /> : <ScanLine size={60} />}
              <div className={styles.beam} />
            </div>
          </div>
        </div>
        <div role="status" aria-live="polite" aria-atomic="true">
          <h1>{headings[stage] || "Analyzing your photo"}</h1>
          <p>{caption}</p>
        </div>
        <div className={styles.progress}>
          <div className={styles.progressLabel}><span>Estimated progress</span><strong>{percent}%</strong></div>
          <div className={styles.track} role="progressbar" aria-label="Estimated analysis progress" aria-valuemin={0} aria-valuemax={100} aria-valuenow={percent}>
            <div className={styles.fill} style={{ transform: `scaleX(${percent / 100})` }} />
          </div>
        </div>
        {photo?.file && <div className={styles.filename}>{photo.file.name}</div>}
      </div>
    </main>
  );
}
