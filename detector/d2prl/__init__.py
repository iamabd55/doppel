"""Client for Doppel's D2PRL worker on Modal."""

import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)
INFERENCE_TIMEOUT_SECONDS = 120


class D2PRLUnavailable(RuntimeError):
    """The remote worker failed to return a usable mask."""


class D2PRLTimeout(D2PRLUnavailable):
    """The GPU queue or inference exceeded the API's wait limit."""


def connect(app_name):
    import modal

    worker = modal.Cls.from_name(app_name, "D2PRL").hydrate()
    method = worker().infer

    def infer(samples):
        call = method.spawn(samples)
        try:
            return call.get(timeout=INFERENCE_TIMEOUT_SECONDS)
        except (TimeoutError, modal.exception.TimeoutError) as exc:
            try:
                call.cancel()
            except modal.exception.Error:
                logger.warning("Could not cancel timed-out D2PRL request", exc_info=True)
            raise D2PRLTimeout("D2PRL exceeded the GPU wait limit") from exc

    return infer


def detect_mask(infer, rgb8):
    # Send the same oriented RGB pixels as the local detectors receive.
    bgr = cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)
    encoded, png = cv2.imencode(".png", bgr)
    if not encoded:
        raise ValueError("Could not encode RGB image")
    try:
        _, results = infer({"image": png.tobytes()})
        mask_png = np.frombuffer(results["image"]["png"], dtype=np.uint8)
        mask = cv2.imdecode(mask_png, cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != rgb8.shape[:2]:
            raise ValueError("D2PRL mask has unexpected dimensions")
        if not np.all((mask == 0) | (mask == 255)):
            raise ValueError("D2PRL mask is not binary")
    except D2PRLUnavailable:
        raise
    except Exception as exc:
        raise D2PRLUnavailable("D2PRL inference failed") from exc

    return mask > 0
