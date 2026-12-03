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
import { BenchmarkSummary } from "./Benchmarks";
import { detectors, detectorIds, repositoryUrl } from "./model";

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
export function Guide() {
  return (
    <>
      <section className="section" id="how">
        <div>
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
                "Choose an unedited photo or try the free edited sample. No signup is needed.",
              ],
              [
                ScanSearch,
                "Run three detectors",
                "The detectors compare blocks, keypoints, and image patches.",
              ],
              [
                Focus,
                "Inspect the regions",
                "Use Strict to require agreement or Sensitive to see flags from any detector. Check the highlighted regions.",
              ],
            ] as const
          ).map(([Icon, title, copy], i) => (
            <article key={title}>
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
        <div>
          <span className="tag">Detectors</span>
          <h2>
            Three ways to find <em>a copy.</em>
          </h2>
        </div>
        <div className="cards detector-cards">
          {detectorIds.map((id, i) => {
            const Icon = [Grid2X2, Focus, ScanLine][i];
            return (
              <article key={id}>
                <div className="cardicons">
                  <Icon />
                  <small>{detectors[id].name}</small>
                </div>
                <h3>{detectors[id].title}</h3>
                <p className="detector-full-name">{detectors[id].fullName}</p>
                <p>{detectors[id].text}</p>
              </article>
            );
          })}
        </div>
        <p className="section-action"><Link className="btn outline" href="/methodology">Learn more about the detectors</Link></p>
      </section>
      <Comparison />
      <BenchmarkSummary />
      <section className="section" id="limits">
        <div>
          <span className="tag">Limits</span>
          <h2>Reading a result in context.</h2>
          <p>A flag is a lead for a human to check, not a verdict.</p>
        </div>
        <div className="cards">
          {[
            [
              "Natural repetition",
              "The lattice on the original left tower in the launch example triggered a false alarm. Repeating patterns can look like copied regions.",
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
            <article key={title}>
              <h3>{title}</h3>
              <p>{description}</p>
            </article>
          ))}
        </div>
      </section>
      <section className="section tinted text-section" id="privacy">
        <h2>Privacy</h2>
        <p>Queued analysis stores your photo and result so you can reopen it in the same browser session. Cleanup removes them after the job expires, normally 24 hours after it finishes. The result shows its expiry time.</p>
        <p>Uploads are used to run the inspection and display the result. When real D2PRL is enabled, Modal receives a decoded copy for inference. The direct analysis endpoint processes uploads without keeping a job history.</p>
      </section>
      <section className="section text-section" id="faq">
        <h2>Frequently asked questions</h2>
        {[
          ["Which files can I upload?", "JPEG, PNG, and single-frame WebP."],
          ["What does a flag mean?", "A detector found a pattern consistent with copying inside the same photo. Review the marked area before drawing a conclusion."],
          ["Why can a clean photo be flagged?", "Naturally repeated objects and textures can look like copies to a detector."],
          ["Why can a JPEG be missed?", "JPEG compression can change the details detectors use to match copied regions."],
          ["How large can my photo be?", "By default, up to 10 MiB, 2 million pixels in total, and 4,096 pixels on the longest side. A 1920 × 1080 photo exceeds the default pixel cap. Resize it below 2 million pixels before uploading."],
        ].map(([question, answer]) => (
          <details key={question}><summary>{question}</summary><p>{answer}</p></details>
        ))}
      </section>
      <section className="banner">
        <div>
          <Flag size={26} />
          <h2>Take a closer look.</h2>
          <p>
            A flag gives you a region to inspect. An unflagged photo can still
            contain edits.
          </p>
        </div>
        <a className="btn white" href="#upload">
          Analyze image <ArrowUpRight size={17} />
        </a>
      </section>
      <footer>
        <img className="word" src="/assets/doppel-dark.svg" width="237" height="88" alt="Doppel" />
        <nav aria-label="Footer">
          <a href="#upload">Analyze image</a>
          <a href="#how">How it works</a>
          <a href="#detectors">Detectors</a>
          <a href="#privacy">Privacy</a>
          <a href={repositoryUrl}>GitHub</a>
          <Link href="/methodology">Methodology</Link>
        </nav>
      </footer>
    </>
  );
}
