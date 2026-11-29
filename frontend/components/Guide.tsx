import {
  ArrowUpRight,
  Grid2X2,
  ScanLine,
  ScanSearch,
  Flag,
  Focus,
  ImagePlus,
} from "lucide-react";
import Link from "next/link";
import Comparison from "./Comparison";
import { detectors, detectorIds } from "./model";

export const report =
  "https://github.com/iamabd55/doppel/blob/78790dd/docs/natural_results.md";
export function SampleFrame() {
  return (
    <figure className="showcase">
      <div className="framehead">
        <span>
          <ScanLine size={15} /> Sample inspection
        </span>
        <span>launch-study.png</span>
      </div>
      <div className="sample-photo">
        <div className="sample-inner">
          <img
            src="/assets/launch-study.png"
            width="640"
            height="427"
            alt="Launch pad with an intentionally duplicated tower on the right"
          />
          <i className="box source" />
          <i className="box copy" />
        </div>
      </div>
      <figcaption>
        <span className="swatch" />
        Known duplicated regions{" "}
        <span className="ml-auto">Illustrated example</span>
      </figcaption>
    </figure>
  );
}
export function Benchmarks() {
  return (
    <div className="stats">
      {[
        ["7,564", "Held-out CASIA2 photos"],
        ["57.03%", "Forged photos flagged"],
        ["1.98%", "Authentic photos flagged"],
      ].map(([n, label]) => (
        <div key={n}>
          <strong>{n}</strong>
          <p>{label}</p>
        </div>
      ))}
    </div>
  );
}
export function Guide() {
  return (
    <>
      <section className="section" id="how">
        <div data-reveal>
          <span className="tag">How it works</span>
          <h2>
            From photo to <em>evidence.</em>
          </h2>
        </div>
        <div className="cards">
          {(
            [
              [
                ImagePlus,
                "Upload a photo",
                "Choose a natural image, or start with our edited sample.",
              ],
              [
                ScanSearch,
                "Run three detectors",
                "DCT, SIFT and DOA-GAN each look for signs of duplication.",
              ],
              [
                Focus,
                "Inspect the regions",
                "Switch overlays and compare how the fusion rules interpret the evidence.",
              ],
            ] as const
          ).map(([Icon, title, copy], i) => (
            <article data-reveal key={title}>
              <div className="cardicons">
                <Icon />
                <small>Step {i + 1}</small>
              </div>
              <h3>{title}</h3>
              <p>{copy}</p>
            </article>
          ))}
        </div>
      </section>
      <section className="section tinted" id="detectors">
        <div data-reveal>
          <span className="tag">Detectors</span>
          <h2>
            Three ways to find <em>a copy.</em>
          </h2>
        </div>
        <div className="cards">
          {detectorIds.map((id, i) => {
            const Icon = [Grid2X2, Focus, ScanLine][i];
            return (
              <article data-reveal key={id}>
                <div className="cardicons">
                  <Icon />
                  <small>{detectors[id].name}</small>
                </div>
                <h3>{detectors[id].title}</h3>
                <p>{detectors[id].text}</p>
              </article>
            );
          })}
        </div>
      </section>
      <Comparison />
      <section className="section" id="limits">
        <div data-reveal>
          <span className="tag">Limits</span>
          <h2>Reading a result in context.</h2>
        </div>
        <div className="cards">
          {[
            [
              "Natural repetition",
              "Windows, foliage and patterned surfaces can produce convincing matches.",
            ],
            [
              "Missed copies",
              "Small edits and low-texture regions can escape all three detectors.",
            ],
            [
              "Other edits",
              "Doppel looks for copying within one photo. Composites from different photos require other methods.",
            ],
          ].map(([title, description]) => (
            <article key={title} data-reveal>
              <h3>{title}</h3>
              <p>{description}</p>
            </article>
          ))}
        </div>
      </section>
      <section className="banner" data-reveal>
        <div>
          <Flag size={26} />
          <h2>Take a closer look.</h2>
          <p>
            A flag gives you a region to inspect. An unflagged photo can still
            contain edits.
          </p>
        </div>
        <a className="btn white" href="#upload">
          Analyze an image <ArrowUpRight size={17} />
        </a>
      </section>
      <footer data-reveal>
        <img className="word" src="/assets/doppel-dark.svg" width="237" height="88" alt="Doppel" />
        <nav aria-label="Footer">
          <a href="#upload">Analyze</a>
          <a href="#detectors">Detectors</a>
          <Link href="/methodology">Methodology</Link>
          <a href={report}>Evaluation report ↗</a>
        </nav>
      </footer>
    </>
  );
}
