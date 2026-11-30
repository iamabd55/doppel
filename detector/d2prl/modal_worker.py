"""D2PRL inference service for Doppel, deployed on Modal."""

import os
from pathlib import Path
import time

import modal

UPSTREAM_REVISION = "a4314b614ea3186b4fac98e9e96939e37f275fc5"
UPSTREAM_DIR = Path("/opt/d2prl")
WEIGHTS = Path("/models/pretrain.pth")
VOLUME_NAME = os.environ.get("D2PRL_MODAL_VOLUME", "d2prl-weights")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/cu124")
    .pip_install("numpy==1.26.4", "scipy==1.15.3", "opencv-python-headless==4.11.0.86")
    .run_commands(
        f"git clone https://github.com/byc33/D2PRL.git {UPSTREAM_DIR}",
        f"git -C {UPSTREAM_DIR} checkout --detach {UPSTREAM_REVISION}",
        # Strict loading below restores the entire encoder from the checkpoint.
        f"sed -i 's/pretrained=True/pretrained=False/' {UPSTREAM_DIR}/scse.py",
    )
)
app = modal.App("doppel-d2prl")
volume = modal.Volume.from_name(VOLUME_NAME)


@app.cls(
    image=image, gpu=["L4", "T4"], volumes={"/models": volume.with_mount_options(read_only=True)},
    timeout=600, scaledown_window=60,
)
class D2PRL:
    @modal.enter()
    def load(self):
        import sys

        import torch

        if not WEIGHTS.is_file():
            raise FileNotFoundError(f"{WEIGHTS} is missing from volume {VOLUME_NAME}")
        sys.path.insert(0, str(UPSTREAM_DIR))
        from models_D2PRL import DPM

        # Upstream resolves its four .mat files relative to the working directory.
        os.chdir(UPSTREAM_DIR)
        started = time.perf_counter()
        model = DPM(448, 1, 40)
        checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint, strict=True)
        del checkpoint
        self.model = model.cuda().eval()
        torch.cuda.synchronize()
        self.model_load_seconds = time.perf_counter() - started

    @modal.method()
    def infer(self, samples: dict[str, bytes]) -> tuple[float, dict]:
        import cv2
        import numpy as np
        import torch
        from torch.nn.functional import interpolate

        results = {}
        with torch.inference_mode():
            for name, data in samples.items():
                rgb = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR_RGB)
                if rgb is None:
                    raise ValueError(f"Could not decode {name}")
                height, width = rgb.shape[:2]
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255
                tensor = interpolate(tensor, (448, 448), mode="bilinear", align_corners=False, antialias=True)
                tensor = tensor.cuda()

                torch.manual_seed(22)
                torch.cuda.synchronize()
                started = time.perf_counter()
                prediction, _, _ = self.model(tensor)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - started
                probabilities = prediction[0, 0].cpu().numpy()
                if not np.isfinite(probabilities).all():
                    raise ValueError(f"Non-finite predictions for {name}")

                binary = (probabilities > 0.5).astype(np.uint8)
                _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
                mask = (labels != 0) & (stats[labels, cv2.CC_STAT_AREA] >= 500)
                mask = cv2.resize(mask.astype(np.uint8) * 255, (width, height), interpolation=cv2.INTER_NEAREST)
                encoded, png = cv2.imencode(".png", mask)
                if not encoded:
                    raise RuntimeError(f"Could not encode mask for {name}")
                results[name] = {
                    "seconds": seconds,
                    "mask_pixels": int(np.count_nonzero(mask)),
                    "png": png.tobytes(),
                }
        return self.model_load_seconds, results
