#!/usr/bin/env python3
"""Re-process existing PDFs with headings v2 (bookmarks, SECTION join, filter),
in place: same document ids and page ids, OCR text kept, no re-OCR.

Two steps, so the heavy work can run on another LAN machine:

  build  (any machine, read-only snapshot of docs.db, same image/code):
      for every PDF document, run fast_pipeline with headings v2 OFF and ON;
      when the headings differ, write a bundle <doc_id>.json with the new
      sections, page texts/breadcrumbs, chunks and their embeddings (base text
      only). page_type stays as in the database.
      Breadcrumb-root corrections (corrections.action = 'breadcrumb_root') are
      re-applied.

  apply  (server, production docs.db):
      per bundle: merge the stored OCR text of each page from the live
      page_ocr_runs (same merge rule as when it was OCR'd; OCR chunks embedded
      here), then one short transaction: replace that document's sections,
      chunks and embeddings, update its pages in place (content, breadcrumb,
      section_id), add a corrections row. A bundle is skipped if the document
      changed since the snapshot (ingested_at or page count differ).

    reprocess_headings.py build --db SNAPSHOT --out DIR [--path-map OLD=NEW] \\
        [--folder F ...] [--workers 8]
    reprocess_headings.py apply --db docs.db --bundles DIR [--folder-order F ...]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sqlite3
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

V2_SWITCHES = ("OCR_RAG_HEADINGS_BOOKMARKS", "OCR_RAG_HEADINGS_SECTION_JOIN", "OCR_RAG_HEADINGS_FILTER")
MODEL = "all-MiniLM-L6-v2"


def _pipeline(pdf: Path, v2: bool):
    from fast_pipeline import run_fast_pipeline
    for k in V2_SWITCHES:
        os.environ[k] = "1" if v2 else "0"
    with tempfile.TemporaryDirectory(prefix="o011-") as td:
        return run_fast_pipeline(pdf, Path(td), ocr=False)


def _heading_key(art) -> list:
    return [(h.page_num, h.level, h.text) for h in art.headings]


_MODEL = None


def _encode(texts):
    global _MODEL
    if _MODEL is None:
        import torch
        torch.set_num_threads(int(os.environ.get("O011_TORCH_THREADS", "2")))
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(MODEL)
    import numpy as np
    vecs = _MODEL.encode(texts, batch_size=64) if texts else []
    return [base64.b64encode(np.asarray(v, dtype=np.float32).tobytes()).decode() for v in vecs]


def _fix_root(bc: str, fixes: list[tuple[str, str]]) -> str:
    for old, new in fixes:
        if bc == old:
            return new
        if bc.startswith(old + " > "):
            return new + bc[len(old):]
    return bc


def build_one(doc: dict, db: str, path_map: list[tuple[str, str]], out_dir: str,
              list_only: bool = False, assume_changed: bool = False) -> dict:
    import page_ocr
    from ingest import _page_type_from_fast_chunks  # noqa: F401  (kept for parity checks)
    src = doc["pdf_path"]
    for old, new in path_map:
        if src.startswith(old):
            src = new + src[len(old):]
    pdf = Path(src)
    if not pdf.exists():
        return {"doc_id": doc["id"], "status": "missing_source"}
    t0 = time.time()
    try:
        off = None if assume_changed else _pipeline(pdf, False)
        on = _pipeline(pdf, True)
    except Exception as exc:  # noqa: BLE001
        return {"doc_id": doc["id"], "status": "pipeline_error", "error": str(exc)[:300]}
    if off is not None and _heading_key(off) == _heading_key(on):
        return {"doc_id": doc["id"], "status": "unchanged", "seconds": round(time.time() - t0, 1)}
    if list_only:
        return {"doc_id": doc["id"], "status": "changed", "seconds": round(time.time() - t0, 1),
                "headings": [len(off.headings), len(on.headings)],
                "notes": [w for w in on.warnings if "headings_v2" in str(w)]}

    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    db_pages = {r["page_num"]: r for r in conn.execute(
        "SELECT id, page_num, page_type FROM pages WHERE doc_id = ?", (doc["id"],))}
    new_pages = {int(p["page_num"]): p for p in on.pages}
    if set(db_pages) != set(new_pages):
        conn.close()
        return {"doc_id": doc["id"], "status": "page_mismatch",
                "db_pages": len(db_pages), "new_pages": len(new_pages)}
    fixes = [(json.loads(r["payload"])["old_root"], json.loads(r["payload"])["new_root"])
             for r in conn.execute("SELECT payload FROM corrections WHERE doc_id = ? AND action = 'breadcrumb_root'",
                                   (doc["id"],))]
    conn.close()

    root = on.document_context.breadcrumb_root
    meta_common = {
        "source": "fast_pipeline",
        "document_title": on.document_title,
        "document_context": asdict(on.document_context),
        "extractor": on.extractor,
        "warnings": on.warnings,
    }
    chunks = []
    for c in on.chunks:
        d = asdict(c)
        chunks.append({
            "page_start": d["page_start"], "page_end": d["page_end"],
            "chunk_index": d.get("chunk_id"), "breadcrumb": _fix_root(d["breadcrumb"] or "", fixes),
            "text": d["text"], "chunk_type": d.get("chunk_type") or "text",
            "heading_id": d.get("heading_id"), "confidence": float(d.get("confidence") or 0.0),
            "metadata": meta_common,
        })
    # Base text only: the stored OCR text is merged at apply time from the live
    # page_ocr_runs, so OCR applied after this snapshot is not lost.
    pages = [{"page_num": num, "content": new_pages[num].get("content") or "",
              "breadcrumb": _fix_root(new_pages[num].get("breadcrumb") or root, fixes)}
             for num in sorted(new_pages)]
    sections = [{
        "heading": s["heading"], "level": s["level"],
        "page_num": s.get("page_num") or s.get("page_start") or 1,
        "breadcrumb": _fix_root(s.get("breadcrumb") or "", fixes),
    } for s in on.sections]

    inputs = [f"Breadcrumb: {c['breadcrumb']}\n\n{c['text']}".strip() if c["breadcrumb"] else c["text"]
              for c in chunks]
    embs = _encode(inputs)
    for c, e in zip(chunks, embs):
        c["emb"] = e
    bundle = {
        "doc_id": doc["id"], "project": doc["project"], "filename": doc["filename"],
        "ingested_at": doc["ingested_at"], "total_pages": len(pages),
        "headings_before": len(off.headings) if off else None, "headings_after": len(on.headings),
        "v2_notes": [w for w in on.warnings if "headings_v2" in str(w)],
        "metadata_patch": {"heading_count": len(on.headings), "chunk_count": len(on.chunks),
                           "warnings": on.warnings, "headings_v2": True},
        "sections": sections, "pages": pages, "chunks": chunks,
    }
    Path(out_dir, f"{doc['id']}.json").write_text(json.dumps(bundle))
    return {"doc_id": doc["id"], "status": "bundle", "seconds": round(time.time() - t0, 1),
            "headings": [len(off.headings) if off else None, len(on.headings)], "chunks": len(chunks),
            "notes": bundle["v2_notes"]}


def cmd_build(args) -> int:
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    q = "SELECT id, project, filename, pdf_path, ingested_at FROM documents WHERE lower(pdf_path) LIKE '%.pdf'"
    docs = [dict(r) for r in conn.execute(q + " ORDER BY project, id")]
    conn.close()
    if args.folder:
        docs = [d for d in docs if any(d["project"] == f or d["project"].startswith(f + "/") for f in args.folder)]
    if args.doc_id:
        docs = [d for d in docs if d["id"] in set(args.doc_id)]
    if args.changed_from:
        changed = set()
        for line in Path(args.changed_from).read_text().splitlines():
            r = json.loads(line)
            if r.get("status") == "changed":
                changed.add(r["doc_id"])
        docs = [d for d in docs if d["id"] in changed]
    Path(args.out).mkdir(parents=True, exist_ok=True)
    done = {int(p.stem) for p in Path(args.out).glob("*.json")}
    log_path = Path(args.out) / "build_log.jsonl"
    seen = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            try:
                seen.add(json.loads(line)["doc_id"])
            except (ValueError, KeyError):
                pass
    todo = [d for d in docs if d["id"] not in done and d["id"] not in seen]
    maps = [m.split("=", 1) for m in args.path_map]
    print(f"docs {len(docs)}, already handled {len(docs) - len(todo)}, to build {len(todo)}", flush=True)
    t0 = time.time()
    stats = {}
    with open(log_path, "a") as log, ProcessPoolExecutor(max(1, args.workers)) as ex:
        futs = [ex.submit(build_one, d, args.db, maps, args.out, args.list_only, bool(args.changed_from))
                for d in todo]
        for n, f in enumerate(as_completed(futs), 1):
            r = f.result()
            log.write(json.dumps(r) + "\n")
            log.flush()
            stats[r["status"]] = stats.get(r["status"], 0) + 1
            if r["status"] not in ("unchanged",) or n % 50 == 0:
                print(f"[{n}/{len(todo)}] {time.time() - t0:.0f}s {r}", flush=True)
    print(f"Done in {time.time() - t0:.0f}s: {stats}", flush=True)
    return 0


def _insert_sections(cur, doc_id: int, sections: list[dict], last_page: int) -> dict[int, int]:
    """Same logic as ingest.ingest_document (parents from levels, page_end fill)."""
    stack, section_ids = [], {}
    for seq, s in enumerate(sections):
        while stack and stack[-1][0] >= s["level"]:
            stack.pop()
        parent_id = stack[-1][2] if stack else None
        bc = s.get("breadcrumb") or " > ".join([x[1] for x in stack] + [s["heading"]])
        cur.execute("""INSERT INTO sections (doc_id, heading, level, page_start, parent_id, breadcrumb, seq)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (doc_id, s["heading"], s["level"], s["page_num"], parent_id, bc, seq))
        sid = cur.lastrowid
        stack.append((s["level"], s["heading"], sid))
        section_ids[s["page_num"]] = sid
    rows = cur.execute("SELECT id, page_start FROM sections WHERE doc_id = ? ORDER BY seq", (doc_id,)).fetchall()
    for i, r in enumerate(rows):
        end = rows[i + 1][1] - 1 if i + 1 < len(rows) else last_page
        cur.execute("UPDATE sections SET page_end = ? WHERE id = ?", (max(end, r[1]), r[0]))
    return section_ids


def _live_ocr(conn, doc_id: int) -> dict:
    out = {}
    for r in conn.execute(
            """SELECT r.page_num, r.reason, r.dpi, r.mean_conf, r.ocr_text,
                      (SELECT json_extract(c.metadata, '$.engine') FROM chunks c
                        WHERE c.page_id = r.page_id AND c.chunk_type = 'ocr' LIMIT 1) AS engine
               FROM page_ocr_runs r WHERE r.doc_id = ? AND r.status = 'done'""", (doc_id,)):
        out[r[0]] = {"reason": r[1], "dpi": r[2], "mean_conf": r[3], "ocr_text": r[4], "engine": r[5]}
    return out


def merge_live_ocr(conn, b: dict) -> None:
    """Merge the stored OCR text of each page into the bundle's base text and
    add its 'ocr' chunks (embedded here, before any write)."""
    import page_ocr
    runs = _live_ocr(conn, b["doc_id"])
    new_chunks = []
    for p in b["pages"]:
        run = runs.get(p["page_num"])
        if not run or not run["ocr_text"]:
            continue
        mode = "sequence" if (run["engine"] or "").startswith("doctr") else "new_words"
        p["content"], added = page_ocr.merge_ocr_text(p["content"], run["ocr_text"].split("\n"), mode)
        for oc in page_ocr.ocr_chunk_dicts(added, p["page_num"], p["breadcrumb"], {
                "reason": run["reason"], "dpi": run["dpi"], "mean_conf": run["mean_conf"],
                "engine": run["engine"] or "tesseract psm3", "run": "reprocess_headings"}):
            oc["chunk_index"], oc["heading_id"] = None, None
            new_chunks.append(oc)
    if new_chunks:
        inputs = [f"Breadcrumb: {c['breadcrumb']}\n\n{c['text']}".strip() if c["breadcrumb"] else c["text"]
                  for c in new_chunks]
        for c, e in zip(new_chunks, _encode(inputs)):
            c["emb"] = e
        b["chunks"].extend(new_chunks)


def apply_one(conn: sqlite3.Connection, b: dict) -> str:
    cur = conn.cursor()
    d = cur.execute("SELECT ingested_at, total_pages, metadata FROM documents WHERE id = ?", (b["doc_id"],)).fetchone()
    if d is None:
        return "doc_gone"
    if d[0] != b["ingested_at"]:
        return "doc_changed"
    pages = {r[1]: r[0] for r in cur.execute("SELECT id, page_num FROM pages WHERE doc_id = ?", (b["doc_id"],))}
    if set(pages) != {p["page_num"] for p in b["pages"]}:
        return "page_mismatch"
    merge_live_ocr(conn, b)
    cur.execute("BEGIN IMMEDIATE")
    try:
        cur.execute("DELETE FROM page_embeddings WHERE page_id IN (SELECT id FROM pages WHERE doc_id = ?)", (b["doc_id"],))
        cur.execute("DELETE FROM chunks WHERE doc_id = ?", (b["doc_id"],))
        cur.execute("UPDATE pages SET section_id = NULL WHERE doc_id = ?", (b["doc_id"],))
        cur.execute("DELETE FROM sections WHERE doc_id = ?", (b["doc_id"],))
        last = max(pages)
        section_ids = _insert_sections(cur, b["doc_id"], b["sections"], last)
        sec_id = None
        for p in sorted(b["pages"], key=lambda x: x["page_num"]):
            if p["page_num"] in section_ids:
                sec_id = section_ids[p["page_num"]]
            cur.execute("UPDATE pages SET content = ?, breadcrumb = ?, section_id = ?, char_count = ? WHERE id = ?",
                        (p["content"], p["breadcrumb"], sec_id, len(p["content"]), pages[p["page_num"]]))
        for idx, c in enumerate(b["chunks"], start=1):
            pid = pages.get(int(c["page_start"]))
            if pid is None or not (c["text"] or "").strip():
                continue
            meta = json.dumps(c["metadata"], ensure_ascii=False)
            ci = int(c.get("chunk_index") or idx)
            cur.execute("""INSERT INTO chunks (doc_id, page_id, chunk_index, page_start, page_end, breadcrumb,
                               text, chunk_type, heading_id, confidence, metadata)
                           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (b["doc_id"], pid, ci, c["page_start"], c["page_end"], c["breadcrumb"] or "",
                         c["text"].strip(), c["chunk_type"], c.get("heading_id"), c["confidence"], meta))
            cur.execute("""INSERT INTO page_embeddings (page_id, chunk_id, chunk_index, chunk_text, breadcrumb,
                               chunk_type, embedding, model, metadata) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (pid, cur.lastrowid, ci, c["text"].strip(), c["breadcrumb"] or "", c["chunk_type"],
                         base64.b64decode(c["emb"]), MODEL, meta))
        md = json.loads(d[2] or "{}")
        md.update(b["metadata_patch"])
        cur.execute("UPDATE documents SET metadata = ? WHERE id = ?", (json.dumps(md), b["doc_id"]))
        cur.execute("INSERT INTO corrections (doc_id, category, action, payload, created_by) "
                    "VALUES (?, 'document', 'headings_v2', ?, 'reprocess_headings')",
                    (b["doc_id"], json.dumps({"headings_before": b["headings_before"],
                                              "headings_after": b["headings_after"], "notes": b["v2_notes"]})))
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return "applied"


def cmd_apply(args) -> int:
    conn = sqlite3.connect(args.db, timeout=600, isolation_level=None)
    conn.execute("PRAGMA busy_timeout=600000")
    files = sorted(Path(args.bundles).glob("*.json"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    files = [f for f in files if f.stem.isdigit()]
    bundles = []
    for f in files:
        b = json.loads(f.read_text())
        bundles.append((f, b))

    def order(item):
        proj = item[1]["project"]
        for i, f in enumerate(args.folder_order):
            if proj == f or proj.startswith(f + "/"):
                return (i, item[1]["doc_id"])
        return (len(args.folder_order), item[1]["doc_id"])
    bundles.sort(key=order)
    stats = {}
    t0 = time.time()
    for n, (f, b) in enumerate(bundles, 1):
        r = apply_one(conn, b)
        stats[r] = stats.get(r, 0) + 1
        print(f"[{n}/{len(bundles)}] doc {b['doc_id']} {b['project'][:40]} headings "
              f"{b['headings_before']}->{b['headings_after']} {r}", flush=True)
    print(f"Done in {time.time() - t0:.0f}s: {stats}", flush=True)
    conn.close()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--db", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    b.add_argument("--folder", action="append", default=[])
    b.add_argument("--doc-id", type=int, action="append", default=[])
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--list-only", action="store_true",
                   help="only find documents whose headings change (log status 'changed'); no bundles")
    b.add_argument("--changed-from", metavar="BUILD_LOG",
                   help="build bundles only for documents logged 'changed' by a --list-only run "
                        "(skips the OFF pass)")
    a = sub.add_parser("apply")
    a.add_argument("--db", required=True)
    a.add_argument("--bundles", required=True)
    a.add_argument("--folder-order", action="append", default=[])
    args = ap.parse_args()
    return cmd_build(args) if args.cmd == "build" else cmd_apply(args)


if __name__ == "__main__":
    sys.exit(main())
