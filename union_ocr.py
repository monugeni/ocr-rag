#!/usr/bin/env python3
"""Add back the earlier Tesseract OCR lines on pages that were re-OCR'd with
docTR, so no word that the page had before is lost.

O-009 replaced each drawing page's Tesseract [OCR] block with docTR's. docTR
reads digits and notes better but skips some text Tesseract caught (rotated
margin notes, faint stamps): 44 % of the old OCR word types were no longer on
those pages. This keeps the docTR lines and appends every old Tesseract line
that still adds words (the >= 40 %-new-words rule used since O-007).

    union_ocr.py --db docs.db --old-db docs.db.before-o009-20261129.bak \\
        [--since "2026-11-29 07:10:00"] [--dry-run]

Doc ids and page ids do not change; the page's ocr chunks and their embeddings
are rebuilt through reocr_pages.apply_result; page_ocr_runs.ocr_text then holds
the combined lines (engine recorded as docTR). Re-running is harmless.
"""
from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import page_ocr  # noqa: E402
import reocr_pages as rp  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--old-db", required=True)
    ap.add_argument("--since", default="2026-11-29 07:10:00")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    conn = rp.connect(args.db)
    conn.execute(f"ATTACH 'file:{args.old_db}?mode=ro' AS old")
    rows = conn.execute(
        """SELECT r.page_id, r.doc_id, r.page_num, r.reason, r.dpi, r.mean_conf, r.words, r.file_sha256,
                  r.ocr_text AS new_text, o.ocr_text AS old_text
           FROM page_ocr_runs r JOIN old.page_ocr_runs o ON o.page_id = r.page_id
           WHERE r.status = 'done' AND r.ran_at >= ? AND o.status = 'done'""", (args.since,)).fetchall()
    embedder = rp.Embedder()
    t0 = time.time()
    changed = added_lines = 0
    for n, r in enumerate(rows, 1):
        new_lines = [l for l in (r["new_text"] or "").split("\n") if l.strip()]
        old_lines = [l for l in (r["old_text"] or "").split("\n") if l.strip()]
        if not old_lines:
            continue
        page = conn.execute("SELECT content FROM pages WHERE id = ?", (r["page_id"],)).fetchone()
        base = page_ocr.strip_ocr_block(page["content"] or "")
        with_new, _ = page_ocr.merge_ocr_text(base, new_lines, "sequence")
        _, extra = page_ocr.merge_ocr_text(with_new, old_lines, "new_words")
        extra_lines = [l for l in extra.split("\n") if l.strip()] if extra else []
        if not extra_lines:
            continue
        combined = new_lines + extra_lines
        changed += 1
        added_lines += len(extra_lines)
        if args.dry_run:
            continue
        res = {"lines": combined, "text": "\n".join(combined), "mean_conf": r["mean_conf"],
               "words": r["words"], "dpi": r["dpi"], "seconds": 0.0, "engine": "doctr"}
        task = {"page_id": r["page_id"], "reason": r["reason"], "geometry": None,
                "doc": {"id": r["doc_id"]}, "page_num": r["page_num"]}
        rp.apply_result(conn, task, res, r["file_sha256"], embedder)
        if n % 200 == 0:
            print(f"[{n}/{len(rows)}] {time.time() - t0:.0f}s pages changed {changed}", flush=True)
    print(f"{'Would change' if args.dry_run else 'Changed'} {changed} of {len(rows)} pages, "
          f"{added_lines} Tesseract lines added back, {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
