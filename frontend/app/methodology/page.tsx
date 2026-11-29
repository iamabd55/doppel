import Link from "next/link";
import Motion from "../../components/Motion";
import Brand from "../../components/Brand";
import { Benchmarks, report } from "../../components/Guide";
import { detectorIds, detectors, ruleIds, rules } from "../../components/model";
export default function Methodology() {
  return (
    <main id="main" className="method">
      <Motion />
      <nav className="subnav">
        <Brand />
        <Link className="btn primary" href="/#upload">
          Analyze an image ↗
        </Link>
      </nav>
      <article>
        <span className="tag">Methodology</span>
        <h1>
          How Doppel reads <em>a photo.</em>
        </h1>
        <h2>What is copy-move editing?</h2>
        <p>
          Someone copies part of a photo and places it elsewhere in the same
          image, often to hide an object or make one appear twice. Doppel
          searches for these repetitions in natural photographs.
        </p>
        <h2>How the detectors work together</h2>
        {detectorIds.map((id) => (
          <p key={id}>
            <b>{detectors[id].name}.</b> {detectors[id].text}
          </p>
        ))}
        <table>
          <caption>Image-level fusion decisions</caption>
          <tbody>
            {ruleIds.map((id) => (
              <tr key={id}>
                <th>{id}</th>
                <td>
                  {rules[id][0]}
                  {id === "F1" ? " (default)" : ""}
                </td>
                <td>{rules[id][1]}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <h2>Reading a highlight</h2>
        <p>
          A mask points to pixels worth inspecting. Switch between the original
          and overlay to compare texture and edges. Detectors can disagree about
          the location, so a fusion decision can flag an image even when its
          combined mask is empty.
        </p>
        <h2>Held-out benchmark</h2>
        <Benchmarks />
        <p>
          These rates describe calibrated DCT or SIFT on CASIA2. Including
          DOA-GAN in the OR rule raised recall to 58.79% and false alarms to
          3.66%. Calibration scores are in-sample. CoMoFoD dev scores are
          optimistic for the classical detectors.
        </p>
        <h2>Limits</h2>
        <p>
          Repeated structures can occur naturally. Compression, small copied
          regions and textureless surfaces can obscure real edits. A single
          result cannot establish authenticity, and edits such as splicing
          across photos fall outside the scope of this evaluation.
        </p>
        <a className="btn outline" href={report}>
          Full evaluation report ↗
        </a>
      </article>
    </main>
  );
}
