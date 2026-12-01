"""Pin the pre-job API's image handling, classical detectors, and fusion output.

The small synthetic pair is generated locally so the test needs neither datasets
nor Modal credentials. The D2PRL transport returns a fixed mask to exercise its
normal encoding and decoding path, rather than claiming to test model accuracy.
"""

import base64
import hashlib
from io import BytesIO
from urllib.parse import urlencode

import cv2
from httpx import ASGITransport, AsyncClient
import numpy as np
from PIL import Image
import pytest

from api.main import create_app
from detector.natural import NaturalPipeline


EMPTY = "de676bae28a480011d3d012db14bef539324e62a841a9627863c689bea168af3"
DCT = "940132e8c923e11bd9b494013ea63e9bd7755e5afda53ecafaf67f4e5eb9e848"
D2PRL = "ef0237c93e67ca11f44f6448ffc9081956075112f7cbc5093ae4d9c8be8dba7c"
UNION = "139e1af76d16ec1e589be01ecd0d83702415911643cc9a50e94900ddcf451380"
INTERSECTION = "b126977187247e6e642874c7b78c7042e44b06724b6c76ae911231f4aef00e2a"
LAYERS = ("dct", "sift", "d2prl", "F1", "F2", "F3", "F4", "F5")


@pytest.fixture
def anyio_backend():
    return "asyncio"


def sample_image(forged):
    rng = np.random.default_rng(502)
    pixels = rng.integers(10, 235, size=(128, 192, 3), dtype=np.uint8)
    if forged:
        pixels[64:104, 130:170] = pixels[15:55, 20:60]
    exif = Image.Exif()
    exif[274] = 6
    encoded = BytesIO()
    Image.fromarray(pixels).save(encoded, format="PNG", exif=exif)
    return encoded.getvalue(), np.rot90(pixels, k=3)


@pytest.mark.parametrize("forged", [False, True], ids=["authentic", "copied-patch"])
@pytest.mark.parametrize("mode", ["sensitive", "calibrated"])
@pytest.mark.anyio
async def test_analysis_baseline(forged, mode):
    image, expected_rgb = sample_image(forged)
    seen = []

    def infer(samples):
        bgr = cv2.imdecode(np.frombuffer(samples["image"], np.uint8), cv2.IMREAD_COLOR)
        seen.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        mask = np.zeros(bgr.shape[:2], dtype=np.uint8)
        mask[20:80, 30:100] = 255
        success, png = cv2.imencode(".png", mask)
        assert success
        return 0, {"image": {"png": png.tobytes()}}

    cv2.setNumThreads(1)
    app = create_app(pipeline_factory=lambda: NaturalPipeline(infer))
    query = urlencode([("mode", mode), *(("mask", layer) for layer in LAYERS)])
    async with app.router.lifespan_context(app):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            response = await client.post(
                "/api/v1/analyze?" + query,
                files={"image": ("sample.png", image, "image/png")},
            )

    assert response.status_code == 200
    body = response.json()
    assert (body["width"], body["height"]) == (128, 192)
    assert len(seen) == 1
    np.testing.assert_array_equal(seen[0], expected_rgb)
    assert {name: value["flagged"] for name, value in body["detectors"].items()} == {
        "dct": forged, "sift": False, "d2prl": True,
    }
    assert {name: value["flagged"] for name, value in body["fusion"].items()} == {
        "F1": forged, "F2": False, "F3": True, "F4": forged, "F5": forged,
    }
    expected_hashes = {
        "dct": DCT if forged else EMPTY,
        "sift": EMPTY,
        "d2prl": D2PRL,
        "F1": DCT if forged else EMPTY,
        "F2": EMPTY,
        "F3": UNION if forged else D2PRL,
        "F4": UNION if forged else EMPTY,
        "F5": INTERSECTION if forged else EMPTY,
    }
    assert set(body["masks"]) == set(LAYERS)
    for layer, expected_hash in expected_hashes.items():
        png = base64.b64decode(body["masks"][layer]["data_base64"])
        with Image.open(BytesIO(png)) as mask:
            assert (mask.format, mask.mode, mask.size) == ("PNG", "L", (128, 192))
            assert hashlib.sha256(np.asarray(mask).tobytes()).hexdigest() == expected_hash
