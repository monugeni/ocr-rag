#!/usr/bin/env python3
"""Compute page OCR for a job list on any machine (e.g. a bigger LAN box),
then apply the results on the server with reocr_pages.py --results.

    reocr_pages.py ... --export-jobs jobs.jsonl          # on the server
    ocr_jobs.py jobs.jsonl results.jsonl --workers 4 \\
        --threads 4 --path-map /btrfs/ocr-rag/data/uploads=/local/uploads
    reocr_pages.py ... --results results.jsonl           # on the server

Resumable: jobs whose key is already in results.jsonl are skipped. Each
worker is a separate process with its own docTR model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def _init(threads: int) -> None:
    os.environ["OCR_RAG_DOCTR_THREADS"] = str(threads)
    # Do not set OMP_THREAD_LIMIT here: it also caps torch (docTR) to one
    # thread. Tesseract sets it for its own subprocess.


def _run(job: dict, path: str, dpi: int) -> dict:
    import page_ocr
    try:
        res = page_ocr.ocr_page(path, int(job["page_num"]), dpi, job["engine"])
        return {"key": job["key"], "result": res}
    except Exception as exc:  # noqa: BLE001
        return {"key": job["key"], "error": str(exc)[:500]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("results")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2, help="torch threads per worker")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    args = ap.parse_args()

    maps = [m.split("=", 1) for m in args.path_map]
    done = set()
    if Path(args.results).exists():
        for line in open(args.results):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "result" in r:
                done.add(r["key"])
    jobs = [json.loads(l) for l in open(args.jobs) if l.strip()]
    todo = [j for j in jobs if j["key"] not in done]
    print(f"jobs {len(jobs)}, done {len(done)}, to run {len(todo)}", flush=True)
    t0 = time.time()
    n = 0
    with open(args.results, "a") as out, ProcessPoolExecutor(
            max(1, args.workers), initializer=_init, initargs=(args.threads,)) as ex:
        futs = []
        for j in todo:
            path = j["path"]
            for old, new in maps:
                if path.startswith(old):
                    path = new + path[len(old):]
            futs.append(ex.submit(_run, j, path, args.dpi))
        for f in as_completed(futs):
            r = f.result()
            out.write(json.dumps(r) + "\n")
            out.flush()
            n += 1
            if n % 25 == 0 or "error" in r:
                el = time.time() - t0
                print(f"[{n}/{len(todo)}] {el:.0f}s, {el / n:.1f}s/job"
                      + (f" ERROR {r['key']}: {r['error']}" if "error" in r else ""), flush=True)
    print(f"Done: {n} jobs in {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
