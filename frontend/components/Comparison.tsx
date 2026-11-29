"use client";
import { useState } from "react";
export default function Comparison() {
  const [edited, setEdited] = useState(true);
  return (
    <section className="comparison" data-reveal>
      <div className="compareframe">
        <img
          src={
            edited ? "/assets/launch-study.png" : "/assets/launch-original.jpg"
          }
          width="640"
          height="427"
          alt={
            edited
              ? "Edited launch photo showing a second tower beside the right tower"
              : "Original launch photo with a single tower to the right of the rocket"
          }
        />
        <div role="group" aria-label="Compare the example photos">
          <button aria-pressed={!edited} onClick={() => setEdited(false)}>
            Original
          </button>
          <button aria-pressed={edited} onClick={() => setEdited(true)}>
            Edited sample
          </button>
        </div>
      </div>
      <div>
        <span className="tag">Reading the evidence</span>
        <h2>
          One tower, <em>twice.</em>
        </h2>
        <p>
          Look just to the right of the rocket. Switch between the two photos to
          see exactly what was copied.
        </p>
        <h3>Why the file format matters</h3>
        <p>
          DCT and SIFT both flag the lossless sample. Saving the same edit as a JPEG
          changes enough detail that both miss it.{" "}
          <a href="/assets/launch-study.jpg" download className="underline">Download the missed JPEG</a>
          {" "}to compare the two results.
        </p>
      </div>
    </section>
  );
}
