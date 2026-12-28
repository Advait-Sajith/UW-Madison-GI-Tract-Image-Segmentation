"""Probe the ORIGINAL src.dataset cache. Run before training or reading PNGs.

Place this file in src/, restart the kernel, set up the project path and run

    from src.uw_probe import probe
    results = probe()    # or probe(df) if you already have the folds DataFrame

No CUDA, W&B login, model, epochs or full cache are needed. The optional
import check executes the project's import-time code, never its main().
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter, process_time
import hashlib
import os
import shutil
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from src import config, dataset


def _show_environment():
    print(f"OpenCV {cv2.__version__} ({cv2.getNumThreads()} threads), "
          f"torch {torch.__version__} ({torch.get_num_threads()} threads), "
          f"CPU affinity {len(getattr(os, 'sched_getaffinity', lambda _: [])(0)) or 'N/A'}")
    for name in ('src.dataset', 'src.config', 'scripts.train', 'scripts.ablation'):
        path = getattr(sys.modules.get(name), '__file__', None)
        if path and Path(path).is_file():
            print(f"  {name}  {path}  file sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]}")
    print("  train root", config.TRAIN)


def probe(df=None, fold=0, n=256, workers=16, check_imports=True, seed=73):
    """Use two disjoint, matched samples, plus a third for the optional import test.

    Rates use elapsed wall time around the whole pool. CPU/wall is the average
    number of CPU cores used by this process, including any background threads.
    'First' means first access by this probe only. No cache eviction is assumed.
    """
    if df is None:
        df = pd.read_csv(config.TRAIN_FOLDS)
    train = (df.loc[df["fold"] != fold].sort_values(["case", "day", "slice_num"])
             .drop_duplicates("rel_path").reset_index(drop=True))
    _show_environment()
    loaded = any(k in sys.modules for k in ("scripts.train", "scripts.ablation"))
    if loaded and check_imports:
        print("Scripts already imported. Restart and run this cell first to compare imports.")
    compare = check_imports and not loaded
    groups = 3 if compare else 2
    row_bytes = int(config.IMG_HEIGHT) * int(config.IMG_WIDTH) * 2
    limit = 192 * 2**20
    if Path("/dev/shm").exists():
        free = shutil.disk_usage("/dev/shm").free
        print(f"/dev/shm free {free/2**30:.2f} GiB")
        limit = min(limit, free // 2)
    n = min(n, len(train)//groups, limit//row_bytes)
    if n < 1:
        raise ValueError("Insufficient rows or shared memory for a probe. Release previous loaders.")
    print(f"Fold {fold}, {len(train)} unique training paths, "
          f"full uint16 cache {len(train)*row_bytes/2**30:.2f} GiB, "
          f"{n} images per sample, {workers} pool threads.")
    # Draw nearby slices in groups, then randomize which group member each
    # measurement sees. Sorting within each group matches UWDataset.
    rng = np.random.default_rng(seed)
    indices = np.sort(rng.choice(len(train), groups*n, replace=False)).reshape(n, groups)
    indices = np.take_along_axis(indices, rng.random(indices.shape).argsort(axis=1), axis=1)
    paths = [[Path(config.TRAIN) / x for x in train.iloc[idx]["rel_path"]] for idx in indices.T]
    for name, sample in zip("ABC", paths):
        print(f"  {name} paths sha256 {hashlib.sha256(chr(10).join(map(str,sample)).encode()).hexdigest()[:12]}")
    start = perf_counter()
    cache = torch.empty((n, config.IMG_HEIGHT, config.IMG_WIDTH),
                        dtype=torch.uint16, device="cpu").share_memory_()
    print(f"Sample allocation + share_memory_ {perf_counter()-start:.3f} s (excluded from rates)")
    target = cache.numpy()
    rows = []

    def bench(label, fn, count=workers):
        w0, c0 = perf_counter(), process_time()
        with ThreadPoolExecutor(max_workers=count) as pool:
            result = list(pool.map(fn, range(n)))
        elapsed, cpu = perf_counter()-w0, process_time()-c0
        rows.append(dict(test=label, workers=count, seconds=elapsed,
                         images_per_s=n/elapsed, cpu_per_wall=cpu/elapsed))
        print(f"{label:<32} {elapsed:7.3f} s  {n/elapsed:8.1f} img/s  "
              f"CPU/wall {cpu/elapsed:5.2f}", flush=True)
        return result

    def original(group):
        # Use the actual bound method and the same sorted, ASCII-encoded paths.
        ds = dataset.UWDataset(train.iloc[indices[:, group]], config.TRAIN, to_cache=False)
        ds.cache = cache
        return ds.caching

    original_a = original(0)
    bench("A original first", original_a)
    bench("A original repeat", original_a)
    b = paths[1]
    blobs = bench("B open/read/close first", lambda i: b[i].read_bytes())
    print(f"  B PNGs {sum(map(len,blobs))/2**20:.1f} MiB total")
    del blobs
    blobs = bench("B open/read/close repeat", lambda i: b[i].read_bytes())

    def ram(i, numpy_write=False):
        t0 = perf_counter()
        img = cv2.imdecode(np.frombuffer(blobs[i], np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"Cannot decode {b[i]}")
        t1 = perf_counter()
        img = cv2.resize(img, (config.IMG_WIDTH, config.IMG_HEIGHT), interpolation=cv2.INTER_LINEAR)
        t2 = perf_counter()
        if numpy_write:
            target[i] = img
        else:
            cache[i] = torch.from_numpy(img.astype(np.uint16))

        return t1 - t0, t2 - t1, perf_counter() - t2

    timings = bench("B RAM decode+resize+torch", ram)
    print("  Concurrent worker times (ms, include waits, do not add for throughput)")
    for label, times in zip(("decode", "resize", "cast+store"), np.array(timings).T):
        p50, p95 = np.percentile(times * 1000, [50, 95])
        print(f"    {label:<12} median {p50:8.2f}   p95 {p95:8.2f}")
    bench("B RAM decode+resize+NumPy", lambda i: ram(i, True))
    bench("B RAM torch, smaller pool", ram, min(4, workers))
    previous = cv2.getNumThreads()
    if previous > 1:
        try:
            cv2.setNumThreads(1)
            bench("B RAM torch, OpenCV=1", ram)
        finally:
            cv2.setNumThreads(previous)

    if compare:
        bench("A original before imports", original_a)
        try:
            from scripts import train as train_script, ablation  # noqa: F401
        except Exception as exc:
            print(f"Import check failed: {type(exc).__name__}: {exc}")
        else:
            _show_environment()
            bench("A original after imports", original_a)
            bench("B RAM torch after imports", ram)
            original_c = original(2)
            bench("C original first after imports", original_c)
            bench("C original repeat", original_c)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = probe()
