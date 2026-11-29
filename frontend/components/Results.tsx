"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { Flag, CircleMinus, RotateCcw } from "lucide-react";
import Brand from "./Brand";
import Viewer from "./Viewer";
import {
  Analysis,
  Photo,
  detectors,
  detectorIds,
  rules,
  ruleIds,
  Layer,
  Rule,
} from "./model";
function Badge({ flag }: { flag: boolean }) {
  return (
    <span className={"badge " + (flag ? "flag" : "")}>
      {flag ? <Flag size={14} /> : <CircleMinus size={14} />}{" "}
      {flag ? "Flagged" : "Not flagged"}
    </span>
  );
}
export default function Results({
  result,
  photo,
  reset,
}: {
  result: Analysis;
  photo: Photo;
  reset: () => void;
}) {
  const [rule, setRule] = useState<Rule>(result.default_rule),
    [layer, setLayer] = useState<Layer>(result.default_rule);
  const [empty, setEmpty] = useState<Partial<Record<Layer, boolean>>>({});
  const onEmpty = useCallback(
    (id: Layer, value: boolean) =>
      setEmpty((prev) => ({ ...prev, [id]: value })),
    [],
  );
  const title = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    title.current?.focus();
  }, []);
  const flag = result.fusion[rule].flagged;
  return (
    <main id="main" className="workspace">
      <nav className="subnav">
        <Brand />
        <a href="/methodology" target="_blank" rel="noreferrer">
          Methodology ↗
        </a>
        <button className="btn primary" onClick={reset}>
          <RotateCcw size={15} /> Analyze another image
        </button>
      </nav>
      <h1 ref={title} tabIndex={-1}>
        Image inspection
      </h1>
      <div className="workgrid">
        <section
          className={"summary " + (flag ? "flagged" : "")}
          aria-live="polite"
        >
          <Badge flag={flag} />
          <h2>
            {flag
              ? empty[rule]
                ? "Flagged with no visible highlight"
                : "Possible copy-move detected"
              : "No copy-move flagged by this rule"}
          </h2>
          <p>
            {flag
              ? empty[rule]
                ? "The selected rule flagged this photo but produced no region to display."
                : "Inspect the highlighted areas for repeated content."
              : "The evidence did not meet this rule’s criteria. A duplicated region can still be present."}
          </p>
          <small>
            {rule} · {rules[rule][0]}
          </small>
        </section>
        <Viewer photo={photo} result={result} layer={layer} onEmpty={onEmpty} />
        <div className="controls">
          <h2>Detector evidence</h2>
          {detectorIds.map((id) => (
            <div
              className={"detrow " + (layer === id ? "selected" : "")}
              key={id}
            >
              <div>
                <b>{detectors[id].name}</b>
                <Badge flag={result.detectors[id].flagged} />
              </div>
              <p>{detectors[id].text}</p>
              <button aria-pressed={layer === id} onClick={() => setLayer(id)}>
                {layer === id ? "Viewing mask" : "View mask"}
              </button>
            </div>
          ))}
          <details>
            <summary>DOA-GAN mask area score</summary>
            <p>
              {(result.detectors.doagan.score * 100).toFixed(2)}% of the output
              passed the pixel cutoff. The decision threshold is{" "}
              {(result.detectors.doagan.cutoff * 100).toFixed(2)}% coverage.
              This measures area, rather than confidence.
            </p>
          </details>
          <fieldset>
            <legend>Fusion rules</legend>
            {ruleIds.map((id) => (
              <label className="rule" key={id}>
                <input
                  type="radio"
                  name="fusion"
                  checked={rule === id}
                  onChange={() => {
                    setRule(id);
                    setLayer(id);
                  }}
                />
                <span>
                  {rules[id][0]}
                  {id === result.default_rule ? " · Default" : ""}
                </span>
                <small>{id}</small>
              </label>
            ))}
          </fieldset>
          <p>{rules[rule][1]}</p>
          <button
            className="btn outline"
            onClick={() => setLayer(rule)}
            disabled={layer === rule}
          >
            View selected rule mask
          </button>
        </div>
      </div>
    </main>
  );
}
