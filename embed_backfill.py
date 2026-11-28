#!/usr/bin/env python3
"""Backfill semantic-search embeddings for documents that have none.

Loads the model once, embeds one document at a time and commits after each,
so live MCP readers are never blocked for long and an interrupted run resumes
where it stopped (documents that already have embeddings are skipped).

    python3 embed_backfill.py --db /btrfs/ocr-rag/data/docs.db \
        --folder "J281 - Tender documents" [--folder ...] [--all] [--threads 2]

--folder matches the folder and all its sub-folders. --all embeds every
folder (largest gaps last is not attempted; order is folder name, doc id).
Use --redo to recompute documents that already have embeddings.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from ingest import compute_embeddings, init_db  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--folder", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--doc-id", type=int, action="append", default=[])
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    args = ap.parse_args()
    if not (args.folder or args.all or args.doc_id):
        ap.error("give --folder, --doc-id or --all")

    import torch
    torch.set_num_threads(max(1, args.threads))

    conn = init_db(args.db)
    if args.all:
        rows = conn.execute("SELECT id, project, title FROM documents ORDER BY project, id").fetchall()
    else:
        rows = []
        for f in args.folder:
            rows += conn.execute(
                "SELECT id, project, title FROM documents "
                "WHERE project = ? OR project LIKE ? ESCAPE '\\' ORDER BY project, id",
                (f, f.replace("%", r"\%").replace("_", r"\_") + "/%"),
            ).fetchall()
        for i in args.doc_id:
            rows += conn.execute("SELECT id, project, title FROM documents WHERE id = ?", (i,)).fetchall()

    t0 = time.time()
    done = skipped = 0
    for n, d in enumerate(rows, 1):
        have = conn.execute(
            "SELECT COUNT(*) FROM page_embeddings pe JOIN pages p ON p.id = pe.page_id "
            "WHERE p.doc_id = ?", (d["id"],)).fetchone()[0]
        if have and not args.redo:
            skipped += 1
            continue
        print(f"[{n}/{len(rows)}] doc {d['id']} {d['project']} :: {d['title'][:70]}", flush=True)
        compute_embeddings(conn, d["id"], args.model)
        done += 1
    print(f"Done: embedded {done} docs, skipped {skipped}, {time.time() - t0:.0f}s", flush=True)
    conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
