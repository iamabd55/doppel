"""Load test for Doppel's queued analysis API.

Measures accept latency, status latency, throughput, and zero-lost-job guarantees
with DETECTOR_BACKEND=fake against a running API + worker stack.
"""

import argparse
import asyncio
from io import BytesIO
import platform
from time import perf_counter

import httpx
import numpy as np
from PIL import Image


def make_test_png() -> bytes:
    rng = np.random.default_rng(42)
    pixels = rng.integers(10, 235, size=(128, 128, 3), dtype=np.uint8)
    pixels[40:72, 40:72] = pixels[8:40, 8:40]
    out = BytesIO()
    Image.fromarray(pixels).save(out, format="PNG")
    return out.getvalue()


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


async def submit_one(base_url: str, image: bytes, accept_ms: list[float]):
    async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
        t0 = perf_counter()
        resp = await client.post(
            "/api/v1/jobs?mask=F1",
            files={"image": ("load.png", image, "image/png")},
        )
        accept_ms.append((perf_counter() - t0) * 1000)
        return resp.status_code, resp.json().get("job_id") if resp.status_code == 202 else None, client.cookies


async def poll_to_done(base_url: str, job_id: str, cookies, status_ms: list[float]) -> str:
    async with httpx.AsyncClient(base_url=base_url, cookies=cookies, timeout=30.0) as client:
        while True:
            t0 = perf_counter()
            resp = await client.get(f"/api/v1/jobs/{job_id}")
            status_ms.append((perf_counter() - t0) * 1000)
            if resp.status_code == 200:
                status = resp.json()["status"]
                if status in {"succeeded", "failed", "expired"}:
                    if status == "succeeded":
                        res = await client.get(f"/api/v1/jobs/{job_id}/result")
                        if res.status_code != 200:
                            return f"result_http_{res.status_code}"
                    return status
            await asyncio.sleep(0.25)


async def run_load_test(base_url: str, count: int, overload_count: int) -> int:
    image = make_test_png()
    accept_ms: list[float] = []
    status_ms: list[float] = []

    print(f"Host: {platform.machine()} / {platform.processor() or 'unknown'} / Python {platform.python_version()}")
    print(f"Phase A: {count} simultaneous valid submissions -> {base_url}")
    t_start = perf_counter()
    results = await asyncio.gather(*[submit_one(base_url, image, accept_ms) for _ in range(count)])

    accepted = [(jid, cookies) for code, jid, cookies in results if code == 202 and jid]
    rejected = [code for code, _, _ in results if code != 202]
    print(f"  Accepted: {len(accepted)}/{count}, Rejected: {len(rejected)} ({set(rejected)})")
    print(f"  Accept latency: p50={percentile(accept_ms, 50):.1f}ms p95={percentile(accept_ms, 95):.1f}ms")

    final_states = await asyncio.gather(
        *[poll_to_done(base_url, jid, cookies, status_ms) for jid, cookies in accepted]
    )
    elapsed = perf_counter() - t_start
    succeeded = sum(1 for s in final_states if s == "succeeded")
    print(f"  Completed: {succeeded}/{len(accepted)} in {elapsed:.2f}s ({(succeeded / elapsed) * 60:.1f} jobs/min)")
    print(f"  Status latency: p50={percentile(status_ms, 50):.1f}ms p95={percentile(status_ms, 95):.1f}ms")

    if overload_count > 0:
        print(f"Phase B: Overload ramp ({overload_count} simultaneous submissions)")
        ov_accept: list[float] = []
        ov_results = await asyncio.gather(*[submit_one(base_url, image, ov_accept) for _ in range(overload_count)])
        ov_accepted = [(jid, cookies) for code, jid, cookies in ov_results if code == 202 and jid]
        ov_429_503 = sum(1 for code, _, _ in ov_results if code in {429, 503})
        ov_states = await asyncio.gather(
            *[poll_to_done(base_url, jid, cookies, status_ms) for jid, cookies in ov_accepted]
        )
        ov_done = sum(1 for s in ov_states if s == "succeeded")
        print(f"  Accepted: {len(ov_accepted)}, Shed (429/503): {ov_429_503}, Drained succeeded: {ov_done}/{len(ov_accepted)}")
        if ov_done != len(ov_accepted):
            return 1

    return 0 if succeeded == len(accepted) and len(accepted) == count else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--overload", type=int, default=70)
    args = parser.parse_args()
    raise SystemExit(asyncio.run(run_load_test(args.url, args.count, args.overload)))


if __name__ == "__main__":
    main()
