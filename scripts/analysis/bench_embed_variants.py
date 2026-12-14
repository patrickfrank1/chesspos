"""Microbenchmark: single-stream vs dual-stream vs flash-attention embedding."""

from __future__ import annotations

import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from src.modeling.varlen import FLASH_AVAILABLE, NATIVE_VARLEN_AVAILABLE
from src.search.embedder import CheckpointEmbedder
from src.search.pgn import scan_pgn
from segment_worker import tokenize_record


def _segments(path: str, count: int) -> list[np.ndarray]:
    scan = scan_pgn(path)
    segments: list[np.ndarray] = []
    for record in scan.records:
        game, _ = tokenize_record(record)
        segments.extend(game)
        if len(segments) >= count:
            break
    return segments[:count]


def _timed(run, *, repeats: int = 5) -> dict:
    run()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        started = time.perf_counter()
        run()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - started)
    median = statistics.median(times)
    return {
        "seconds_median": median,
        "seconds_min": min(times),
        "positions_per_second": len(run_positions) / median,
    }


def _run_stream(embedder, chunk, stream):
    with torch.cuda.stream(stream):
        result = embedder.embed(chunk)
    stream.synchronize()
    return result


def main() -> int:
    checkpoint = "data/models/foundation_64d_allmotifs/best_step16000.pt"
    segments = _segments("/workspace/bench60k/LumbrasGigabase_OTB_20k.pgn", 4096)
    single = CheckpointEmbedder(checkpoint, device="cuda", batch_size=4096)
    single_2048 = CheckpointEmbedder(checkpoint, device="cuda", batch_size=2048)
    dual_a = CheckpointEmbedder(checkpoint, device="cuda", batch_size=2048)
    dual_b = CheckpointEmbedder(checkpoint, device="cuda", batch_size=2048)
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()

    global run_positions
    run_positions = segments

    single_out = single.embed(segments)

    def run_single():
        return single.embed(segments)

    def run_single_2048():
        return single_2048.embed(segments)

    def run_dual():
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(_run_stream, dual_a, segments[:2048], stream_a)
            second = pool.submit(_run_stream, dual_b, segments[2048:], stream_b)
            return first.result(), second.result()

    def run_dual_checked():
        left, right = run_dual()
        return np.vstack([left, right])

    results = {
        "flash_available": FLASH_AVAILABLE,
        "native_varlen_available": NATIVE_VARLEN_AVAILABLE,
        "positions": len(segments),
        "single_4096": _timed(run_single),
        "single_2048": _timed(run_single_2048),
        "dual_2x2048": _timed(run_dual),
    }
    dual_out = run_dual_checked()
    results["dual_max_abs_diff"] = float(np.max(np.abs(dual_out - single_out)))
    results["single_2048_max_abs_diff"] = float(
        np.max(np.abs(single_2048.embed(segments) - single_out))
    )
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
