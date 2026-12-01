import Link from "next/link";
import Brand from "../../components/Brand";
import { BenchmarkDetails } from "../../components/Benchmarks";
import { detectorIds, detectors, ruleIds, rules } from "../../components/model";
export default function Methodology() {
  return (
    <main id="main" className="method">
      <nav className="subnav">
        <Brand />
        <Link className="btn primary" href="/#upload">
          Analyze image ↗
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
            <b>{detectors[id].fullName} ({detectors[id].name}).</b> {detectors[id].text}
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
        <BenchmarkDetails />
        <h2>Credits</h2>
        <p>D2PRL is based on <a href="https://arxiv.org/abs/2404.17310">Image Copy-Move Forgery Detection via Deep PatchMatch and Pairwise Ranking Learning</a> by Yuanman Li, Yingjie He, Changsheng Chen, Li Dong, Bin Li, Jiantao Zhou, and Xia Li. <a href="https://github.com/byc33/D2PRL/tree/a4314b614ea3186b4fac98e9e96939e37f275fc5">Upstream implementation</a>. <strong>TODO</strong> Confirm the code and checkpoint license with the authors.</p>
        <p>Dataset credits: <a href="https://doi.org/10.1109/ChinaSIP.2013.6625374">CASIA2 by Dong, Wang, and Tan</a> and <a href="https://www.vcl.fer.hr/comofod/index.html">CoMoFoD by Tralić, Župančić, Grgić, and Grgić</a>.</p>
        <h2>Limits</h2>
        <p>
          Repeated structures can occur naturally. Compression, small copied
          regions and textureless surfaces can obscure real edits. A single
          result cannot establish authenticity, and edits such as splicing
          across photos fall outside the scope of this evaluation.
        </p>
      </article>
    </main>
  );
}
