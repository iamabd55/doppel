import Link from "next/link";

const sampleSize = 20;
const casia = [
  { detector: "DCT", trueFlags: 5, falseFlags: 0 },
  { detector: "SIFT", trueFlags: 14, falseFlags: 3 },
  { detector: "D2PRL", trueFlags: 16, falseFlags: 2 },
];

function percent(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function metric(count: number, total: number) {
  const proportion = count / total;
  const z = 1.96;
  const divisor = 1 + z ** 2 / total;
  const center = (proportion + z ** 2 / (2 * total)) / divisor;
  const radius = z * Math.sqrt((proportion * (1 - proportion) + z ** 2 / (4 * total)) / total) / divisor;
  return (
    <>
      {percent(proportion)}
      <small className="metric-interval">
        {count}/{total} · {percent(Math.max(0, center - radius))} to {percent(Math.min(1, center + radius))}
      </small>
    </>
  );
}

export function BenchmarkSummary() {
  return (
    <section className="section benchmark-summary" id="benchmarks">
      <h2>Detector evaluation</h2>
      <p>We check how often Doppel flags clean photos and finds known copy-move edits.</p>
      <p className="section-action">
        <Link className="btn outline" href="/methodology#benchmarks">Compare all three detectors</Link>
      </p>
    </section>
  );
}

export function BenchmarkDetails() {
  return (
    <section id="benchmarks">
      <h2>Detector evaluation</h2>
      <div className="benchmark-table" role="region" aria-label="Detector evaluation table" tabIndex={0}>
        <table aria-describedby="benchmark-caption">
          <caption>CASIA2 test split · 40 images · 95% Wilson intervals</caption>
          <thead>
            <tr>
              {["Detector", "Dataset", "Split", "Forged", "Clean", "False-alarm rate", "Precision", "Recall"].map((label) => (
                <th key={label} scope="col">{label}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {casia.map(({ detector, trueFlags, falseFlags }) => (
              <tr key={detector}>
                <th scope="row">{detector}</th>
                <td>CASIA2</td>
                <td>Test</td>
                <td>{sampleSize}</td>
                <td>{sampleSize}</td>
                <td>{metric(falseFlags, sampleSize)}</td>
                <td>{metric(trueFlags, trueFlags + falseFlags)}</td>
                <td>{metric(trueFlags, sampleSize)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p id="benchmark-caption">False alarms count clean photos flagged, precision counts correct flags, and recall counts edited photos found.</p>
      <p>Precision reflects this equally balanced test sample and can vary with how common edits are in the photos you check.</p>
      <p><a href="https://github.com/iamabd55/doppel/blob/d2prl-hybrid-baseline/README.md#detector-benchmarks">Recorded CASIA2 counts</a></p>
      <h3>Strict and Sensitive</h3>
      <p><strong>Strict (F4)</strong> flags the photo when at least two detectors agree. The overlay shows the regions they flagged.</p>
      <p><strong>Sensitive (F3)</strong> flags the photo when any detector finds a possible copy. This can catch more edits and raise more false alarms.</p>
      <p><strong>TODO</strong> Publish Strict and Sensitive scores once results with the dataset, split and confusion counts are available.</p>
    </section>
  );
}
