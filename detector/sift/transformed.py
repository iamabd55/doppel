"""Recover transformed copies missed by the standard grayscale SIFT pass."""

import cv2
import numpy as np

from detector.sift.features import detect_and_compute
from detector.sift.matching import match_spatial_neighbors
from detector.sift.verification import verify_matches_ransac


_PATCH_AXIS = np.linspace(-5, 5, 7, dtype=np.float32)
_PATCH_OFFSETS = np.stack(np.meshgrid(_PATCH_AXIS, _PATCH_AXIS), axis=-1).reshape(-1, 2)


def _sample_patches(image, coordinates):
    patches = cv2.remap(
        image, coordinates[..., 0], coordinates[..., 1], cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if patches.ndim == 2:
        patches = patches[..., None]
    return patches


def _supports_copy(image, src, dst, transform, min_inliers):
    linear = transform[:, :2]
    scales = np.linalg.svd(linear, compute_uv=False)
    if np.linalg.det(linear) <= 0 or scales[0] > 3 or scales[1] < 1 / 3:
        return False

    # Count distinct locations and reject fits supported only by a line or edge.
    for points in (src, dst):
        if cv2.contourArea(cv2.convexHull(points)) < 30:
            return False
    _, unique_src = np.unique(np.round(src / 2), axis=0, return_index=True)
    if len(np.unique(np.round(dst[unique_src] / 2), axis=0)) < min_inliers:
        return False

    # Require both color agreement and matching local detail after alignment.
    # Normalized correlation alone can accept repeated objects of different shades.
    coords = src[unique_src, None, :] + _PATCH_OFFSETS
    first = _sample_patches(image, coords)
    second = _sample_patches(image, cv2.transform(coords, transform))
    axes = (1, 2)
    if np.median(np.mean(np.abs(first - second), axis=axes)) > 5:
        return False
    first -= first.mean(axis=1, keepdims=True)
    second -= second.mean(axis=1, keepdims=True)
    energy = np.sqrt(np.sum(first ** 2, axis=axes) * np.sum(second ** 2, axis=axes))
    correlation = np.sum(first * second, axis=axes) / np.maximum(energy, 1e-8)
    return np.median(correlation) >= 0.985 and np.mean(correlation >= 0.97) >= 0.6


def recover_transformed(
    gray, color, *, ratio_threshold, min_dist, ransac_threshold, min_inliers,
    cluster_threshold, min_inlier_ratio,
):
    image = gray if color is None else color
    blurred = cv2.GaussianBlur(image.astype(np.float32), (5, 5), 1)

    channels = [(gray, 0.02, min(ratio_threshold + 0.02, 1.0))]
    if color is not None:
        _, green, red = cv2.split(color)
        # Preserve edges between colors with similar grayscale intensity.
        chroma = cv2.addWeighted(red, 0.5, green, -0.5, 128)
        channels.append((chroma, 0.015, ratio_threshold))

    for channel, contrast, ratio in channels:
        keypoints, descriptors = detect_and_compute(channel, nfeatures=3000, contrast_threshold=contrast)
        src, dst = match_spatial_neighbors(keypoints, descriptors, ratio, min_dist)
        # Let the affine fit establish consistency. Shear can change different
        # keypoint orientations by different amounts.
        inliers_src, inliers_dst, transforms = verify_matches_ransac(
            src, dst,
            ransac_threshold=min(ransac_threshold, 2.5),
            min_inliers=max(min_inliers, 3),
            cluster_threshold=cluster_threshold,
            min_inlier_ratio=min_inlier_ratio,
            validate=lambda a, b, transform: _supports_copy(blurred, a, b, transform, min_inliers),
        )
        if transforms:
            return inliers_src, inliers_dst, transforms

    empty = np.empty((0, 2), dtype=np.float32)
    return empty, empty, []
