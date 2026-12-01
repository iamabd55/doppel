"use client";
import { useState } from "react";

const views = {
  Original: ["/assets/launch-original.jpg", "Original launch photo with one tower to the right of the rocket"],
  Edited: ["/assets/launch-study.png", "Edited photo with a second tower to the right of the rocket"],
  "Detector result": ["/assets/launch-detector-result.webp", "Detector regions in violet and SIFT match lines in gold on the launch photo"],
} as const;

export default function Comparison() {
  const [view, setView] = useState<keyof typeof views>("Detector result");
  const [source, description] = views[view];
  return (
    <section className="comparison" id="example">
      <figure className="comparison-figure">
        <div className="compare-switch" role="group" aria-label="Compare the example photos">
          {(Object.keys(views) as Array<keyof typeof views>).map((option) => (
            <button key={option} type="button" aria-pressed={view === option} onClick={() => setView(option)}>
              {option}
            </button>
          ))}
        </div>
        <div className="compareframe">
          <img src={source} width="640" height="427" alt={description} />
          {view !== "Original" && <i className="box copy comparison-copy" aria-hidden="true" />}
        </div>
        <figcaption>
          <ul className="example-legend">
            <li><span className="key-copy" /> Known copied tower</li>
            <li><span className="key-region" /> DCT or SIFT region</li>
            <li><span className="key-match" /> SIFT match</li>
          </ul>
          {view === "Detector result" && (
            <p><strong>Left tower: natural repetition, not an edit.</strong> DCT and SIFT flagged the photo. Their regions cover much of the copied tower on the right and miss its dark lower section.</p>
          )}
        </figcaption>
      </figure>
      <div>
        <span className="tag">What a flag looks like</span>
        <h2>
          One tower, <em>twice.</em>
        </h2>
        <p>
          Look just to the right of the rocket. Switch between the two photos to
          see exactly what was copied.
        </p>
        <h3>Why the file format matters</h3>
        <p>
          DCT, SIFT, and D2PRL all flagged both the PNG and the JPEG version
          of this sample. JPEG compression can still weaken matches on other
          photos. <a href="/assets/launch-study.jpg" download className="underline">Download the JPEG sample</a>.
          {" "}<strong>TODO</strong> Measure miss rates across a set of compressed photos.
        </p>
      </div>
    </section>
  );
}
