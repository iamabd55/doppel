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


class D2PRLMalformedMask(D2PRLUnavailable):
    """The worker responded with missing or invalid mask data."""


def connect(app_name):
    import modal

    worker = modal.Cls.from_name(app_name, "D2PRL").hydrate()
    method = worker().infer

    def infer(samples, *, call_id=None, save_call_id=None, timeout=INFERENCE_TIMEOUT_SECONDS):
        if call_id is not None:
            call = modal.FunctionCall.from_id(call_id)
        else:
            call = method.spawn(samples)
            if save_call_id is not None:
                try:
                    save_call_id(call.object_id)
                except Exception:
                    cancel(call)
                    raise
        try:
            return call.get(timeout=timeout)
        except (TimeoutError, modal.exception.TimeoutError) as exc:
            # A background job can retrieve this same call on its next attempt.
            if save_call_id is None:
                cancel(call)
            raise D2PRLTimeout("D2PRL exceeded the GPU wait limit") from exc

    return infer


def cancel(call):
    try:
        call.cancel()
    except Exception:
        logger.warning("Could not cancel D2PRL request", exc_info=True)


def detect_mask(infer, rgb8):
    # Send the same oriented RGB pixels as the local detectors receive.
    bgr = cv2.cvtColor(rgb8, cv2.COLOR_RGB2BGR)
    encoded, png = cv2.imencode(".png", bgr)
    if not encoded:
        raise ValueError("Could not encode RGB image")
    try:
        _, results = infer({"image": png.tobytes()})
    except D2PRLUnavailable:
        raise
    except Exception as exc:
        raise D2PRLUnavailable("D2PRL inference failed") from exc
    try:
        mask_png = np.frombuffer(results["image"]["png"], dtype=np.uint8)
        mask = cv2.imdecode(mask_png, cv2.IMREAD_GRAYSCALE)
        if mask is None or mask.shape != rgb8.shape[:2]:
            raise ValueError("D2PRL mask has unexpected dimensions")
        if not np.all((mask == 0) | (mask == 255)):
            raise ValueError("D2PRL mask is not binary")
    except Exception as exc:
        raise D2PRLMalformedMask("D2PRL returned a malformed mask") from exc

    return mask > 0
