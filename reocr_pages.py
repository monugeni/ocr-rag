#!/usr/bin/env python3
"""Re-OCR drawing, scanned and image pages already in the index (backfill).

Selects pages the upload path would now OCR (see page_ocr.ocr_reason:
drawing pages, image files, pages with < 200 chars of text, large-format
sheets, scanned pages), renders each at >= 300 dpi, runs local tesseract and
appends only the new words to the page text. Then it replaces the page's
[OCR] chunks (chunks + chunks_fts via triggers; pages_fts via triggers) and,
if the document already has embeddings, embeds the new chunks.

Doc ids and page ids never change. Existing digital text is never replaced.
Progress is kept in table page_ocr_runs, so a stopped run resumes; pages done
before are skipped unless --redo. Identical source files (same sha256) are
OCR'd once and the result applied to every copy.

    python3 reocr_pages.py --db /btrfs/ocr-rag/data/docs.db \
        --folder "J281 - Tender documents" [--folder ...] [--all] \
        [--doc-id N] [--workers 2] [--dpi 300] [--limit N] [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import page_ocr  # noqa: E402

PROGRESS_DDL = """
CREATE TABLE IF NOT EXISTS page_ocr_runs (
    page_id      INTEGER PRIMARY KEY,
    doc_id       INTEGER NOT NULL,
    page_num     INTEGER NOT NULL,
    reason       TEXT,
    status       TEXT NOT NULL,
    dpi          INTEGER,
    seconds      REAL,
    words        INTEGER,
    mean_conf    REAL,
    chars_before INTEGER,
    chars_after  INTEGER,
    added_chars  INTEGER,
    file_sha256  TEXT,
    ocr_text     TEXT,
    error        TEXT,
    ran_at       DATETIME DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_page_ocr_runs_sha ON page_ocr_runs(file_sha256, page_num);
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def connect(db: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db, timeout=600.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=600000")
    conn.executescript(PROGRESS_DDL)
    return conn


def select_docs(conn, args):
    if args.all:
        return conn.execute(
            "SELECT id, project, filename, pdf_path FROM documents ORDER BY project, id").fetchall()
    rows, seen = [], set()
    for f in args.folder:
        like = f.replace("%", r"\%").replace("_", r"\_") + "/%"
        for r in conn.execute(
                "SELECT id, project, filename, pdf_path FROM documents "
                "WHERE project = ? OR project LIKE ? ESCAPE '\\' ORDER BY project, id", (f, like)):
            if r["id"] not in seen:
                seen.add(r["id"]); rows.append(r)
    for i in args.doc_id:
        for r in conn.execute("SELECT id, project, filename, pdf_path FROM documents WHERE id = ?", (i,)):
            if r["id"] not in seen:
                seen.add(r["id"]); rows.append(r)
    return rows


def plan_pages(conn, docs, args):
    """Return list of task dicts, plus per-reason counts and skipped counts."""
    if args.redo_before:
        done = {r[0] for r in conn.execute(
            "SELECT page_id FROM page_ocr_runs WHERE status = 'done' AND ran_at >= ?",
            (args.redo_before,))}
    else:
        done = {r[0] for r in conn.execute("SELECT page_id FROM page_ocr_runs WHERE status = 'done'")}
    tasks, missing = [], []
    reasons = Counter()
    already = 0
    for d in docs:
        src = Path(d["pdf_path"] or "")
        if not src.exists():
            missing.append(d)
            continue
        if not page_ocr.can_ocr(src):
            continue
        is_img = page_ocr.is_image_file(src)
        geom = page_ocr.page_geometry(src)
        for p in conn.execute(
                "SELECT id, page_num, page_type, content FROM pages WHERE doc_id = ? ORDER BY page_num",
                (d["id"],)):
            own = page_ocr.strip_ocr_block(p["content"] or "")
            reason = page_ocr.ocr_reason(p["page_type"], len(own.strip()), is_img,
                                         geom.get(p["page_num"]))
            if not reason:
                continue
            if p["id"] in done and not args.redo:
                already += 1
                continue
            engine = "doctr" if page_ocr.doctr_wanted(p["page_type"], len(own.strip()), is_img,
                                                      geom.get(p["page_num"])) else "tesseract"
            if args.only_doctr and engine != "doctr":
                continue
            reasons[reason] += 1
            tasks.append({"doc": d, "src": src, "page_id": p["id"],
                          "page_num": p["page_num"], "reason": reason,
                          "geometry": geom.get(p["page_num"]), "engine": engine})
    return tasks, reasons, already, missing


def embed_chunks(model, rows):
    import numpy as np
    inputs = [f"Breadcrumb: {r['breadcrumb']}\n\n{r['text']}".strip() if r["breadcrumb"] else r["text"]
              for r in rows]
    return [e.astype(np.float32).tobytes() for e in model.encode(inputs)]


class Embedder:
    def __init__(self, name="all-MiniLM-L6-v2", threads=1):
        self.name, self.threads, self.model = name, threads, None

    def get(self):
        if self.model is None:
            import torch
            torch.set_num_threads(self.threads)
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.name)
        return self.model


def apply_result(conn, task, res, sha, embedder):
    page = conn.execute("SELECT id, doc_id, page_num, content, breadcrumb, page_type FROM pages WHERE id = ?",
                        (task["page_id"],)).fetchone()
    if page is None:
        return {"status": "page_gone"}
    before = page["content"] or ""
    content, added = page_ocr.merge_ocr_text(
        before, res["lines"], "sequence" if res.get("engine") == "doctr" else "new_words")

    new_chunks = page_ocr.ocr_chunk_dicts(
        added, page["page_num"], page["breadcrumb"] or "",
        {"reason": task["reason"], "dpi": res["dpi"], "mean_conf": res["mean_conf"],
         "engine": "doctr fast_base+crnn_vgg16_bn tiles" if res.get("engine") == "doctr"
         else "tesseract psm3", "run": "reocr_pages"})
    # Always embed: documents that had no text before OCR have no embeddings
    # yet, and a later full-document embed replaces these rows (no duplicates).
    # Encode before writing so the SQLite write lock is held only briefly.
    vecs = embed_chunks(embedder.get(), new_chunks) if new_chunks else []

    old_ids = [r[0] for r in conn.execute(
        "SELECT id FROM chunks WHERE page_id = ? AND chunk_type = ? "
        "AND json_extract(metadata, '$.source') = ?",
        (page["id"], page_ocr.CHUNK_TYPE, page_ocr.CHUNK_SOURCE))]
    if old_ids:
        ph = ",".join("?" * len(old_ids))
        conn.execute(f"DELETE FROM page_embeddings WHERE chunk_id IN ({ph})", old_ids)
        conn.execute(f"DELETE FROM chunks WHERE id IN ({ph})", old_ids)
    if content != before:
        conn.execute("UPDATE pages SET content = ?, char_count = ? WHERE id = ?",
                     (content, len(content), page["id"]))
    own = len(page_ocr.strip_ocr_block(before).strip())
    if res.get("engine") != "doctr" and page_ocr.ocr_text_page(
            page["page_type"], own, res["mean_conf"], res["text"], task.get("geometry")):
        conn.execute("UPDATE pages SET page_type = 'text' WHERE id = ?", (page["id"],))

    inserted = []
    if new_chunks:
        base_idx = conn.execute("SELECT COALESCE(MAX(chunk_index), 0) FROM chunks WHERE doc_id = ?",
                                (page["doc_id"],)).fetchone()[0]
        for i, ch in enumerate(new_chunks, 1):
            cur = conn.execute(
                """INSERT INTO chunks (doc_id, page_id, chunk_index, page_start, page_end,
                       breadcrumb, text, chunk_type, heading_id, confidence, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, 0.0, ?)""",
                (page["doc_id"], page["id"], base_idx + i, ch["page_start"], ch["page_end"],
                 ch["breadcrumb"], ch["text"], ch["chunk_type"],
                 json.dumps(ch["metadata"], ensure_ascii=False)))
            inserted.append({"id": cur.lastrowid, "chunk_index": base_idx + i, **ch})
    for ch, vec in zip(inserted, vecs):
        conn.execute(
            "INSERT INTO page_embeddings (page_id, chunk_id, chunk_index, chunk_text, breadcrumb, "
            "chunk_type, embedding, model, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (page["id"], ch["id"], ch["chunk_index"], ch["text"], ch["breadcrumb"],
             ch["chunk_type"], vec, embedder.name, json.dumps(ch["metadata"], ensure_ascii=False)))

    conn.execute(
        """INSERT OR REPLACE INTO page_ocr_runs (page_id, doc_id, page_num, reason, status, dpi,
               seconds, words, mean_conf, chars_before, chars_after, added_chars, file_sha256,
               ocr_text, error, ran_at)
           VALUES (?, ?, ?, ?, 'done', ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, CURRENT_TIMESTAMP)""",
        (page["id"], page["doc_id"], page["page_num"], task["reason"], res["dpi"], res["seconds"],
         res["words"], res["mean_conf"], len(before), len(content), len(added), sha, res["text"]))
    conn.commit()
    return {"status": "done", "added": len(added), "chunks": len(inserted)}


def record_error(conn, task, sha, err):
    conn.execute(
        """INSERT OR REPLACE INTO page_ocr_runs (page_id, doc_id, page_num, reason, status,
               file_sha256, error, ran_at)
           VALUES (?, ?, ?, ?, 'error', ?, ?, CURRENT_TIMESTAMP)""",
        (task["page_id"], task["doc"]["id"], task["page_num"], task["reason"], sha, str(err)[:500]))
    conn.commit()


def note_docs(conn, doc_ids, dpi):
    for doc_id in doc_ids:
        n = conn.execute("SELECT COUNT(*) FROM page_ocr_runs WHERE doc_id = ? AND status = 'done'",
                         (doc_id,)).fetchone()[0]
        conn.execute(
            "INSERT INTO corrections (doc_id, category, action, payload, created_by) "
            "VALUES (?, 'content', 'page_ocr', ?, 'reocr_pages')",
            (doc_id, json.dumps({"pages_ocrd": n, "dpi": dpi, "engine": "tesseract psm3"})))
    conn.commit()


def reclassify_done_pages(conn, docs, dry_run=False):
    """Apply page_ocr.ocr_text_page to pages already OCR'd (page_ocr_runs),
    using the stored OCR text and confidence: scanned text pages classed
    'drawing' become 'text'. One corrections row per changed document."""
    import fitz  # PyMuPDF; page size only (large sheets never change)
    changed = {}
    for d in docs:
        rows = conn.execute(
            """SELECT p.id, p.page_num, p.page_type, p.content, r.mean_conf, r.ocr_text
               FROM pages p JOIN page_ocr_runs r ON r.page_id = p.id AND r.status = 'done'
               WHERE p.doc_id = ? AND p.page_type = 'drawing'""", (d["id"],)).fetchall()
        if not rows:
            continue
        sizes = {}
        src = Path(d["pdf_path"] or "")
        if src.suffix.lower() == ".pdf" and src.exists():
            try:
                with fitz.open(str(src)) as pdf:
                    for i, pg in enumerate(pdf, start=1):
                        sizes[i] = {"width": pg.rect.width, "height": pg.rect.height}
            except Exception:  # noqa: BLE001
                pass
        pages = [r for r in rows if page_ocr.ocr_text_page(
            r["page_type"], len(page_ocr.strip_ocr_block(r["content"] or "").strip()),
            r["mean_conf"], r["ocr_text"] or "", sizes.get(r["page_num"]))]
        if not pages:
            continue
        changed[d["id"]] = [r["page_num"] for r in pages]
        if dry_run:
            continue
        conn.executemany("UPDATE pages SET page_type = 'text' WHERE id = ?", [(r["id"],) for r in pages])
        conn.execute(
            "INSERT INTO corrections (doc_id, category, action, payload, created_by) "
            "VALUES (?, 'page', 'reclassify_page', ?, 'reocr_pages')",
            (d["id"], json.dumps({"pages": changed[d["id"]], "from": "drawing", "to": "text",
                                  "rule": "page_ocr.ocr_text_page"})))
        conn.commit()
    return changed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--folder", action="append", default=[])
    ap.add_argument("--doc-id", type=int, action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--redo-before", metavar="UTC_TIME",
                    help="redo pages whose last run is older than this (page_ocr_runs.ran_at, "
                         "UTC 'YYYY-MM-DD HH:MM:SS'); newer pages are skipped, so restarts resume")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--export-jobs", metavar="FILE",
                    help="write the unique OCR jobs (JSONL) for ocr_jobs.py and stop")
    ap.add_argument("--results", metavar="FILE",
                    help="apply OCR results computed by ocr_jobs.py instead of running OCR")
    ap.add_argument("--only-doctr", action="store_true",
                    help="only pages the router sends to docTR (needs OCR_RAG_OCR_ROUTER=1)")
    ap.add_argument("--reclassify-only", action="store_true",
                    help="no OCR: turn already-OCR'd scanned text pages from 'drawing' into 'text'")
    args = ap.parse_args()
    if not (args.folder or args.doc_id or args.all):
        ap.error("give --folder, --doc-id or --all")
    dpi = max(300, args.dpi)

    conn = connect(args.db)
    docs = select_docs(conn, args)
    if args.reclassify_only:
        changed = reclassify_done_pages(conn, docs, dry_run=args.dry_run)
        print(f"{'Would reclassify' if args.dry_run else 'Reclassified'} "
              f"{sum(len(v) for v in changed.values())} pages in {len(changed)} docs "
              f"(drawing -> text)", flush=True)
        return 0
    tasks, reasons, already, missing = plan_pages(conn, docs, args)
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"Docs: {len(docs)}  pages to OCR: {len(tasks)}  already done: {already}  "
          f"missing source files: {len(missing)}", flush=True)
    print("By reason:", dict(reasons), flush=True)
    for d in missing:
        print(f"  MISSING source: doc {d['id']} {d['pdf_path']}", flush=True)
    if args.dry_run or not tasks:
        return 0

    # Group identical work: same file content + page number -> one OCR.
    sha_cache: dict[str, str] = {}
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for t in tasks:
        key_path = str(t["src"])
        if key_path not in sha_cache:
            sha_cache[key_path] = sha256_file(t["src"])
        t["sha"] = sha_cache[key_path]
        groups[(t["sha"], t["page_num"], t["engine"])].append(t)
    print(f"Unique (file, page) OCR jobs: {len(groups)}", flush=True)
    if args.export_jobs:
        with open(args.export_jobs, "w") as f:
            for (sha, pnum, eng), ts in groups.items():
                f.write(json.dumps({"key": f"{sha}|{pnum}|{eng}", "path": str(ts[0]["src"]),
                                    "page_num": pnum, "engine": eng}) + "\n")
        print(f"Wrote {len(groups)} jobs to {args.export_jobs}", flush=True)
        return 0
    precomputed = None
    if args.results:
        precomputed = {}
        for line in open(args.results):
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if "result" in r:
                precomputed[r["key"]] = r["result"]
        missing = [k for k in groups if f"{k[0]}|{k[1]}|{k[2]}" not in precomputed]
        print(f"Results loaded: {len(precomputed)}; jobs without a result (skipped): {len(missing)}",
              flush=True)
        for k in missing:
            groups.pop(k)

    embedder = Embedder()
    touched_docs = set()
    t0 = time.time()
    n_done = n_err = n_added = 0
    keys = list(groups.keys())
    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        pending = {}
        it = iter(keys)

        def submit_next():
            key = next(it, None)
            if key is None:
                return False
            first = groups[key][0]
            if precomputed is not None:
                pending[ex.submit(lambda r: r, precomputed[f"{key[0]}|{key[1]}|{key[2]}"])] = key
            else:
                pending[ex.submit(page_ocr.ocr_page, first["src"], first["page_num"], dpi,
                                  first["engine"])] = key
            return True

        for _ in range(max(1, args.workers) * 2):
            if not submit_next():
                break
        while pending:
            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                key = pending.pop(fut)
                try:
                    res = fut.result()
                except Exception as exc:  # noqa: BLE001
                    res = None
                    err = exc
                for t in groups[key]:
                    if res is None:
                        record_error(conn, t, t["sha"], err)
                        n_err += 1
                        print(f"  ERROR doc {t['doc']['id']} p{t['page_num']}: {err}", flush=True)
                        continue
                    out = apply_result(conn, t, res, t["sha"], embedder)
                    touched_docs.add(t["doc"]["id"])
                    n_done += 1
                    n_added += 1 if out.get("added") else 0
                    print(f"  [{n_done + n_err}/{len(tasks)}] doc {t['doc']['id']} p{t['page_num']} "
                          f"{t['reason']}/{res.get('engine')} {res['seconds']}s words={res['words']} "
                          f"conf={res['mean_conf']} added={out.get('added', 0)} "
                          f"chunks={out.get('chunks', 0)}", flush=True)
                submit_next()
    note_docs(conn, sorted(touched_docs), dpi)
    el = time.time() - t0
    print(f"Done: {n_done} pages OCR'd ({n_added} gained text), {n_err} errors, "
          f"{len(touched_docs)} docs, {el:.0f}s, {el / max(1, len(groups)):.1f}s per unique page",
          flush=True)
    conn.close()
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
