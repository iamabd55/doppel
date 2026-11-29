import cv2
import numpy as np
import pytest

from detector.sift import detect_sift


@pytest.mark.parametrize("linear", [
    cv2.getRotationMatrix2D((0, 0), 31, 1)[:, :2],
    np.diag([0.75, 0.75]),
    np.array([[1.0, 0.22], [0.15, 0.86]]),
], ids=["rotation", "scaling", "affine-shear"])
def test_sift_recovers_transformed_copy_with_color_only_detail(linear):
    rng = np.random.default_rng(42)
    background = (57, 57, 57)
    # All three colors round to the same grayscale intensity.
    palette = [(0, 0, 190), (0, 97, 0), (255, 48, 0)]
    patch = np.full((110, 110, 3), background, dtype=np.uint8)
    for _ in range(35):
        center = tuple(map(int, rng.integers(10, 100, size=2)))
        radius = int(rng.integers(2, 8))
        cv2.circle(patch, center, radius, palette[int(rng.integers(3))], -1)

    original = np.full((360, 540, 3), background, dtype=np.uint8)
    original[55:165, 65:175] = patch
    forged = original.copy()
    offset = np.array([80, 80]) - linear @ np.array([55, 55])
    transform = np.column_stack((linear, offset))
    forged[160:320, 310:470] = cv2.warpAffine(patch, transform, (160, 160), borderValue=background)

    options = {"ratio_threshold": 0.75, "transformed_fallback": True}
    assert not detect_sift(original, **options)[0].any()
    mask, _, _, transforms = detect_sift(forged, **options)

    assert np.count_nonzero(mask[55:165, 65:175]) > 500
    assert np.count_nonzero(mask[160:320, 310:470]) > 500
    actual = transforms[0]
    # Correspondences can be returned in either direction.
    if actual[0, 2] < 0:
        actual = cv2.invertAffineTransform(actual)
    np.testing.assert_allclose(actual[:, :2], linear, atol=0.02)
