export const repositoryUrl = "https://github.com/iamabd55/doppel";
export const useJobs = process.env.NEXT_PUBLIC_USE_JOBS === "true";
export const origin = useJobs ? "" : (
  process.env.NEXT_PUBLIC_API_ORIGIN || "http://127.0.0.1:8000"
).replace(/\/$/, "");
export const detectors = {
  dct: {
    name: "DCT",
    fullName: "Discrete Cosine Transform",
    title: "Block matching",
    text: "Compares overlapping blocks to find patches with similar textures.",
    color: "#14b8a6",
  },
  sift: {
    name: "SIFT",
    fullName: "Scale-Invariant Feature Transform",
    title: "Feature matching",
    text: "Pairs distinctive points to find repeated details, even after rotation or resizing.",
    color: "#f43f5e",
  },
  d2prl: {
    name: "D2PRL",
    fullName: "Deep PatchMatch and Pairwise Ranking Learning",
    title: "Learned matching",
    text: "Uses a neural network to match repeated image patches across scales.",
    color: "#3b82f6",
  },
};
export const rules = {
  F1: ["DCT or SIFT", "Either classical detector flags the image."],
  F2: ["DCT and SIFT", "Both classical detectors must flag the image."],
  F3: ["Sensitive", "At least one of the three detectors flags the image."],
  F4: ["Strict", "At least two detectors agree."],
  F5: [
    "Classical + D2PRL",
    "D2PRL and at least one classical detector agree.",
  ],
};
export type Detector = keyof typeof detectors;
export type Rule = keyof typeof rules;
export type Layer = Detector | Rule;
export const detectorIds = Object.keys(detectors) as Detector[];
export const ruleIds = Object.keys(rules) as Rule[];
export interface Analysis {
  width: number;
  height: number;
  default_rule: Rule;
  request_id: string;
  pipeline_version: string;
  detectors: Record<Detector, { flagged: boolean }> & {
    d2prl: { mask_area_fraction: number };
  };
  fusion: Record<Rule, { flagged: boolean }>;
  masks: Record<Layer, { data_base64: string }>;
}
export interface Limits {
  formats: string[];
  max_file_bytes: number;
  max_side: number;
  max_pixels: number;
}
export const defaults: Limits = {
  formats: ["JPEG", "PNG", "WEBP"],
  max_file_bytes: 10485760,
  max_side: 4096,
  max_pixels: 2000000,
};
export interface Photo {
  file?: File;
  url: string;
  width: number;
  height: number;
}
