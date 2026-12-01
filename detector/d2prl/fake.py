"""Simulate D2PRL's inference transport for local and CI tests."""

from time import sleep

import cv2
import numpy as np

from detector.d2prl import D2PRLTimeout, D2PRLUnavailable


def connect_fake(*, latency_ms: int, failure: str):
    if latency_ms < 0:
        raise ValueError("DOPPEL_FAKE_LATENCY_MS must be nonnegative")
    if failure not in {"none", "timeout", "unavailable", "malformed_mask"}:
        raise ValueError("DOPPEL_FAKE_FAILURE must be none, timeout, unavailable, or malformed_mask")

    def infer(samples, *, call_id=None, save_call_id=None, timeout=None):
        if latency_ms:
            sleep(latency_ms / 1000)
        if failure == "timeout":
            raise D2PRLTimeout("Simulated D2PRL timeout")
        if failure == "unavailable":
            raise D2PRLUnavailable("Simulated D2PRL outage")

        image = cv2.imdecode(np.frombuffer(samples["image"], dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
        value = 128 if failure == "malformed_mask" else 0
        mask = np.full(image.shape, value, dtype=np.uint8)
        encoded, png = cv2.imencode(".png", mask)
        if not encoded:
            raise D2PRLUnavailable("Could not encode the simulated mask")
        return None, {"image": {"png": png.tobytes()}}

    return infer
