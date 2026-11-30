"""Run the natural-image detectors and combine their decisions and masks."""

from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
import yaml
from skimage import img_as_ubyte

from detector.d2prl import detect_mask
from detector.dct import detect
from detector.sift.localization import detect_sift

ROOT = Path(__file__).resolve().parents[1]
CLASSICAL_CONFIG = ROOT / "configs" / "natural_classical_calibrated.yaml"

FROZEN_DCT = dict(
    B=8, K=16, Q=4, min_std=4.0, window=5, min_dist=30,
    min_votes=50, kernel=9, min_size=500,
)
FROZEN_SIFT = dict(
    ratio_threshold=0.70, min_dist=30.0, ransac_threshold=3.0,
    min_inliers=6, cluster_threshold=100.0, mask_radius=12,
    use_convex_hull=True, check_flip=True, min_inlier_ratio=0.25,
    min_inliers_flip=10, filter_orientation=True, orientation_tolerance=20.0,
)


class Detection(NamedTuple):
    flagged: bool
    mask: np.ndarray


class PipelineResult(NamedTuple):
    detectors: dict[str, Detection]
    fusion: dict[str, Detection]


def classical_parameters(config_path=None):
    if config_path is None:
        return FROZEN_DCT.copy(), FROZEN_SIFT.copy()
    config = yaml.safe_load(Path(config_path).read_text())
    dct = FROZEN_DCT | {name: config["dct"][name] for name in ("min_votes", "min_size")}
    sift = FROZEN_SIFT | {"min_inliers": config["sift"]["min_inliers"]}
    return dct, sift


def classical_masks(gray, dct_params, sift_params, *, sift_image=None):
    dct = detect(gray, **dct_params) > 0
    sift = detect_sift(gray if sift_image is None else sift_image, **sift_params)[0] > 0
    return dct, sift


def from_mask(mask):
    return Detection(bool(mask.any()), mask)


def fuse(dct, sift, d2prl):
    """Apply F1 through F5 to three aligned binary detections."""
    shape = dct.mask.shape
    if sift.mask.shape != shape or d2prl.mask.shape != shape:
        raise ValueError("All detector masks must have the same image dimensions")

    empty = np.zeros(shape, dtype=bool)
    dct_mask = dct.mask if dct.flagged else empty
    sift_mask = sift.mask if sift.flagged else empty
    d2prl_mask = d2prl.mask if d2prl.flagged else empty
    classical_or = dct.flagged or sift.flagged
    union = dct_mask | sift_mask
    all_masks = union | d2prl_mask
    majority = sum((dct.flagged, sift.flagged, d2prl.flagged)) >= 2
    return {
        "F1": Detection(classical_or, union),
        "F2": Detection(dct.flagged and sift.flagged, dct_mask & sift_mask),
        "F3": Detection(classical_or or d2prl.flagged, all_masks),
        "F4": Detection(majority, all_masks if majority else empty),
        "F5": Detection(classical_or and d2prl.flagged, union & d2prl_mask),
    }


class NaturalPipeline:
    """Run all three detectors and fuse their decisions and masks."""

    def __init__(self, infer, classical_config=CLASSICAL_CONFIG):
        self.infer = infer
        self.dct_params, self.sift_params = classical_parameters(classical_config)
        self.sensitive_dct_params = self.dct_params | {"min_votes": 15, "min_size": 100}
        self.sensitive_sift_params = self.sift_params | {
            "min_inliers": 6, "ratio_threshold": 0.75, "transformed_fallback": True,
        }

    def classical(self, rgb8, *, sensitive):
        gray = cv2.cvtColor(rgb8, cv2.COLOR_RGB2GRAY)
        if sensitive:
            dct_params, sift_params = self.sensitive_dct_params, self.sensitive_sift_params
            sift_image = cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)
        else:
            dct_params, sift_params = self.dct_params, self.sift_params
            sift_image = gray
        dct, sift = classical_masks(gray, dct_params, sift_params, sift_image=sift_image)
        return from_mask(dct), from_mask(sift)

    def _run(self, rgb, *, sensitive):
        rgb8 = img_as_ubyte(rgb)
        dct, sift = self.classical(rgb8, sensitive=sensitive)
        d2prl = from_mask(detect_mask(self.infer, rgb8))
        return PipelineResult({"dct": dct, "sift": sift, "d2prl": d2prl}, fuse(dct, sift, d2prl))

    def predict(self, rgb):
        return self._run(rgb, sensitive=False)

    def predict_sensitive(self, rgb):
        return self._run(rgb, sensitive=True)
