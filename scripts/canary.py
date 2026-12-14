"""Synthetic canary: does the API return *correct* embeddings, not just HTTP 200?

Run every minute (k8s CronJob, GitHub Actions schedule, Azure availability test, ...) against
each environment. It catches failures that error-rate metrics cannot see: a deploy that swaps
the model revision, breaks the query/passage prefixes, mangles pooling or dtype. All of those
return 200 with plausible-looking vectors and quietly destroy search quality.

    python scripts/canary.py --url http://localhost:8000 [--pushgateway http://pgw:9091]

Stdlib only, so it runs anywhere. Exit code 0 = healthy, 1 = failed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import urllib.request

PASSAGES = [
    "Folkepensionsalderen i Danmark er 67 år og stiger gradvist til 70 år i 2040.",
    "Med en ratepension får du udbetalt din opsparing i rater over mindst 10 år.",
    "Invaliditetsdækning giver en månedlig udbetaling, hvis du mister erhvervsevnen.",
]
# (query, index of the passage that must rank first) - Danish, English and cross-lingual.
CHECKS = [
    ("Hvornår kan jeg få folkepension?", 0),
    ("How long is a ratepension paid out?", 1),
    ("Jeg kan ikke længere arbejde pga. sygdom", 2),
]


def _post(url: str, body: dict[str, object], timeout: float) -> dict[str, object]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())  # type: ignore[no-any-return]


def run(url: str, timeout: float) -> list[str]:
    failures: list[str] = []
    p = _post(f"{url}/v1/embed", {"texts": PASSAGES, "input_type": "passage"}, timeout)
    q = _post(f"{url}/v1/embed", {"texts": [c[0] for c in CHECKS], "input_type": "query"}, timeout)
    pv: list[list[float]] = p["embeddings"]  # type: ignore[assignment]
    qv: list[list[float]] = q["embeddings"]  # type: ignore[assignment]

    if p["dimensions"] != 1024 or any(len(v) != 1024 for v in pv + qv):
        failures.append(f"unexpected dimensions {p['dimensions']}")
    for v in pv + qv:
        if abs(math.sqrt(sum(x * x for x in v)) - 1) > 1e-3:
            failures.append("vectors are not unit-normalised")
            break
    for (query, expected), qvec in zip(CHECKS, qv, strict=True):
        scores = [sum(a * b for a, b in zip(qvec, pvec, strict=True)) for pvec in pv]
        best = max(range(len(scores)), key=scores.__getitem__)
        if best != expected:
            failures.append(f"'{query}' ranked passage {best} first, expected {expected}")
        # E5 scores relevant pairs ~0.8+; a broken prefix/pooling collapses the margin.
        margin = scores[expected] - sorted(scores)[-2]
        if margin < 0.02:
            failures.append(f"'{query}' margin {margin:.3f} too small")
    return failures


def push(pushgateway: str, ok: bool, seconds: float) -> None:
    payload = (
        f"embed_canary_success {int(ok)}\n"
        f"embed_canary_duration_seconds {seconds:.3f}\n"
        f"embed_canary_last_run_timestamp_seconds {time.time():.0f}\n"
    ).encode()
    req = urllib.request.Request(
        f"{pushgateway}/metrics/job/embedding-canary", data=payload, method="PUT"
    )
    urllib.request.urlopen(req, timeout=5).close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--timeout", type=float, default=10)
    ap.add_argument("--pushgateway", default=None)
    args = ap.parse_args()

    started = time.perf_counter()
    try:
        failures = run(args.url.rstrip("/"), args.timeout)
    except Exception as exc:
        failures = [f"request failed: {exc!r}"]
    elapsed = time.perf_counter() - started

    ok = not failures
    print(
        json.dumps(
            {
                "canary": "ok" if ok else "FAILED",
                "seconds": round(elapsed, 3),
                "failures": failures,
            },
            ensure_ascii=False,
        )
    )
    if args.pushgateway:
        push(args.pushgateway, ok, elapsed)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
