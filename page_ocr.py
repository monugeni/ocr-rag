"""Per-page OCR for drawings, scanned pages and image files.

Used by ingest_fast_pdf (new uploads) and reocr_pages.py (backfill), so both
paths decide and merge the same way.

Why this exists (2026-11-28, task O-007): the fast pipeline only OCRs when
OCR_RAG_FAST_PIPELINE_OCR is set, and then with ocrmypdf --skip-text, which
skips any page that has even a thin text layer. Drawings therefore kept only
their title-block strings, scanned pages stayed empty, and .tif files that went
down the PDF path got no text at all.

Rules:
- Pages are rendered at 300 dpi (OCR_RAG_PAGE_OCR_DPI) and read by local
  tesseract (psm 3). Nothing leaves the machine.
- Existing digital text is never replaced. OCR lines whose words are already
  in the page text are dropped; only new lines are appended after a line
  "[OCR]". Re-running replaces the previous [OCR] block, never stacks it.
- Words with no letter or digit are dropped (line noise from hatching).
  Low-confidence words are kept: on scanned TIFFs a confidence filter of 40
  dropped real grades and sizes (TP316L, A312, 219.1).
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path

OCR_MARKER = "[OCR]"
CHUNK_SOURCE = "page_ocr"
CHUNK_TYPE = "ocr"
IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
MIN_WORD_CONF = 0   # keep every word: a filter at 40 dropped real grades (TP316L, A312, 219.1) on scans
THIN_PAGE_CHARS = 200
LARGE_FORMAT_PT = 1180      # longer side >= ~A3 (420 mm = 1190 pt): drawing sheet
SCAN_IMAGE_COVERAGE = 0.4   # raster image covers >= 40% of the page ...
SCAN_MAX_CHARS_PER_A4 = 200 # ... and < 200 text chars per A4-equivalent area (O-008:
                            # full-page images that carry a good text layer are skipped)
A4_AREA_PT2 = 595.0 * 842.0
VECTOR_PATHS = 5000         # vector drawing: linework and outlined text, no raster
CHUNK_CHARS = 1200
TESSERACT_TIMEOUT_S = 1200

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")


def page_ocr_enabled() -> bool:
    """On by default; set OCR_RAG_PAGE_OCR=0 to turn off for uploads."""
    return os.environ.get("OCR_RAG_PAGE_OCR", "1").lower() not in {"0", "false", "no", "off"}


def page_ocr_dpi() -> int:
    try:
        return max(300, int(os.environ.get("OCR_RAG_PAGE_OCR_DPI", "300")))
    except ValueError:
        return 300


def page_ocr_workers() -> int:
    try:
        return max(1, int(os.environ.get("OCR_RAG_PAGE_OCR_WORKERS", "2")))
    except ValueError:
        return 2


def is_image_file(path) -> bool:
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def can_ocr(path) -> bool:
    """Only PDFs and image files have pages to render (not .xlsx/.docx)."""
    return Path(path).suffix.lower() == ".pdf" or is_image_file(path)


def page_geometry(pdf_path) -> dict[int, dict]:
    """page_num -> {width, height, image_coverage, paths} for a PDF (empty for images)."""
    out: dict[int, dict] = {}
    if is_image_file(pdf_path):
        return out
    try:
        import fitz  # PyMuPDF
    except ImportError:
        return out
    try:
        doc = fitz.open(str(pdf_path))
    except Exception:  # noqa: BLE001
        return out
    with doc:
        for i, page in enumerate(doc, start=1):
            rect = page.rect
            area = max(1.0, rect.width * rect.height)
            covered = 0.0
            try:
                for info in page.get_image_info():
                    bbox = fitz.Rect(info.get("bbox")) & rect
                    if not bbox.is_empty:
                        covered += bbox.width * bbox.height
            except Exception:  # noqa: BLE001
                pass
            try:
                paths = len(page.get_cdrawings())
            except Exception:  # noqa: BLE001
                paths = 0
            out[i] = {
                "width": rect.width,
                "height": rect.height,
                "image_coverage": min(1.0, covered / area),
                "paths": paths,
            }
    return out


def ocr_reason(page_type: str | None, text_chars: int,
               source_is_image: bool = False, geometry: dict | None = None) -> str | None:
    """Why this page needs OCR, or None if it does not.

    text_chars: length of the page's own (non-OCR) text.
    """
    if source_is_image:
        return "image_file"
    if (page_type or "") == "drawing":
        return "drawing"
    if text_chars < THIN_PAGE_CHARS:
        return "thin_text"
    if geometry:
        if max(geometry.get("width", 0), geometry.get("height", 0)) >= LARGE_FORMAT_PT:
            return "large_format"
        area = max(1.0, geometry.get("width", 0) * geometry.get("height", 0))
        per_a4 = text_chars / (area / A4_AREA_PT2)
        if (geometry.get("image_coverage", 0) >= SCAN_IMAGE_COVERAGE
                and per_a4 < SCAN_MAX_CHARS_PER_A4):
            return "scanned"
        if geometry.get("paths", 0) >= VECTOR_PATHS:
            return "vector_drawing"
    return None


def ocr_text_page(page_type: str | None, own_chars: int, mean_conf: float,
                  ocr_text: str, geometry: dict | None = None) -> bool:
    """True if a page classed 'drawing' only because it had no text layer is,
    by its OCR, really a scanned TEXT page (so it should be page_type 'text').

    classify_page() calls any page under 60 chars a drawing, so every scanned
    spec or contract page got the ranked_search drawing penalty. A real
    drawing's OCR is low-confidence fragments; a text page's is confident,
    word-like, multi-word lines. Large sheets are never reclassified.
    Measured 2026-11-29 on 6,272 such pages: 2,247 reclassify; drawing TIFFs
    (confidence 34-44) and vendor drawings stay drawings.
    """
    if (page_type or "") != "drawing" or own_chars >= 60:
        return False
    if geometry and max(geometry.get("width", 0), geometry.get("height", 0)) >= LARGE_FORMAT_PT:
        return False
    if (mean_conf or 0) < 80:
        return False
    words = (ocr_text or "").split()
    if len(words) < 40:
        return False
    lines = [ln for ln in ocr_text.split("\n") if ln.strip()]
    per_line = len(words) / max(1, len(lines))
    wordlike = sum(1 for w in words if re.fullmatch(r"[A-Za-z][a-z]{2,}[.,;:]?", w)) / len(words)
    return (per_line >= 5 and wordlike >= 0.45) or (per_line >= 4 and wordlike >= 0.6)


def render_page(src, page_num: int, dpi: int, work_dir) -> tuple[Path, int]:
    """Render one page to a grayscale PNG at >= dpi. Returns (png, dpi used)."""
    src = Path(src)
    work_dir = Path(work_dir)
    out = work_dir / f"p{page_num}.png"
    if is_image_file(src):
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None  # large drawings are legitimate here
        with Image.open(src) as im:
            im.seek(page_num - 1)
            native = im.info.get("dpi", (0, 0))[0] or 0
            img = im.convert("L")
            used = int(round(native)) if native else dpi
            if native and native < dpi:
                scale = dpi / native
                img = img.resize((int(img.width * scale), int(img.height * scale)))
                used = dpi
            img.save(out)
        return out, used
    stem = work_dir / f"p{page_num}"
    subprocess.run(
        ["pdftoppm", "-r", str(dpi), "-gray", "-png", "-f", str(page_num),
         "-l", str(page_num), "-singlefile", str(src), str(stem)],
        check=True, capture_output=True, timeout=600,
    )
    return out, dpi


def tesseract_lines(png, dpi: int) -> tuple[list[str], float, int]:
    """OCR a PNG. Returns (lines, mean word confidence, kept word count)."""
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    res = subprocess.run(
        ["tesseract", str(png), "stdout", "-l", "eng", "--psm", "3",
         "--dpi", str(dpi), "tsv"],
        capture_output=True, text=True, env=env, timeout=TESSERACT_TIMEOUT_S,
    )
    if res.returncode != 0:
        raise RuntimeError(f"tesseract failed: {res.stderr.strip()[:300]}")
    lines: dict[tuple, list[str]] = {}
    order: list[tuple] = []
    confs: list[float] = []
    for row in res.stdout.splitlines()[1:]:
        parts = row.split("\t")
        if len(parts) < 12 or parts[0] != "5":
            continue
        word = parts[11].strip()
        try:
            conf = float(parts[10])
        except ValueError:
            continue
        if not word or conf < MIN_WORD_CONF or not any(ch.isalnum() for ch in word):
            continue
        key = (int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]))
        if key not in lines:
            lines[key] = []
            order.append(key)
        lines[key].append(word)
        confs.append(conf)
    out = []
    for key in order:
        line = " ".join(lines[key]).strip()
        if sum(ch.isalnum() for ch in line) >= 3:
            out.append(line)
    mean = sum(confs) / len(confs) if confs else 0.0
    return out, mean, len(confs)


def ocr_page(src, page_num: int, dpi: int | None = None, engine: str = "tesseract") -> dict:
    """Render + OCR one page. Pure: touches no database.

    engine: "tesseract" (default) or "doctr" (tiled docTR, for drawings)."""
    dpi = dpi or page_ocr_dpi()
    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix="page-ocr-"))
    try:
        if engine == "doctr":
            png, used = render_page_doctr(src, page_num, dpi, work)
            lines, conf, words = doctr_lines(png)
        else:
            png, used = render_page(src, page_num, dpi, work)
            lines, conf, words = tesseract_lines(png, used)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    return {
        "page_num": page_num,
        "lines": lines,
        "text": "\n".join(lines),
        "mean_conf": round(conf, 1),
        "words": words,
        "dpi": used,
        "engine": engine,
        "seconds": round(time.time() - t0, 1),
    }


# ---------------------------------------------------------------------------
# docTR router (O-009): drawings, large sheets, vector drawings and image files
# ---------------------------------------------------------------------------
# Bench O-008 (office/2026-11-28-pdf-tools-bench, 4.3): on the J281 drawings
# docTR fast_base + crnn_vgg16_bn on 1,800-px tiles found 26/32 exact digit
# strings vs Tesseract 10/32. Ordinary scanned pages stay on Tesseract
# (faster, as accurate). Off unless OCR_RAG_OCR_ROUTER is set.

DOCTR_TILE = 1800
DOCTR_OVERLAP = 300
DOCTR_WHOLE_MAX = 3600   # pages up to this many px on the long side go in one piece

_DOCTR = None
_DOCTR_INIT_LOCK = threading.Lock()   # guards model creation
_DOCTR_LOCK = threading.Lock()        # serialises inference (upload threads share one model)


def ocr_router_enabled() -> bool:
    return os.environ.get("OCR_RAG_OCR_ROUTER", "").lower() in {"1", "true", "yes", "on"}


def doctr_wanted(page_type: str | None, own_chars: int, source_is_image: bool = False,
                 geometry: dict | None = None) -> bool:
    """docTR for image files, large sheets, vector drawings and image-only
    drawing pages; Tesseract for everything else. Only when the router is on."""
    if not ocr_router_enabled():
        return False
    if source_is_image:
        return True
    if geometry:
        if max(geometry.get("width", 0), geometry.get("height", 0)) >= LARGE_FORMAT_PT:
            return True
        if geometry.get("paths", 0) >= VECTOR_PATHS:
            return True
    return (page_type or "") == "drawing" and own_chars < THIN_PAGE_CHARS


def _doctr_model():
    global _DOCTR
    if _DOCTR is None:
        with _DOCTR_INIT_LOCK:
            if _DOCTR is None:
                import torch
                from doctr.models import ocr_predictor
                torch.set_num_threads(int(os.environ.get("OCR_RAG_DOCTR_THREADS", "2")))
                _DOCTR = ocr_predictor(det_arch="fast_base", reco_arch="crnn_vgg16_bn",
                                       pretrained=True, assume_straight_pages=True)
    return _DOCTR, _DOCTR_LOCK


def _tiles(h: int, w: int, size: int = DOCTR_TILE, ovl: int = DOCTR_OVERLAP):
    """Overlapping tiles and each tile's core box: a word is kept only by the
    tile whose core holds its centre, so overlaps give no duplicates."""
    step = size - ovl
    xs = list(range(0, max(1, w - ovl), step))
    ys = list(range(0, max(1, h - ovl), step))
    for y in ys:
        for x in xs:
            core = (x + (ovl / 2 if x > 0 else 0), y + (ovl / 2 if y > 0 else 0),
                    x + size - ovl / 2 if x != xs[-1] else w,
                    y + size - ovl / 2 if y != ys[-1] else h)
            yield x, y, core


def render_page_doctr(src, page_num: int, dpi: int, work_dir) -> tuple[Path, int]:
    """Grayscale page image at exactly `dpi` for docTR. PDFs are rendered with
    PyMuPDF and images are scaled to `dpi`: that is how the O-008 bench fed
    docTR (26/32 exact digit strings); pdftoppm renders gave 24/32."""
    src = Path(src)
    out = Path(work_dir) / f"d{page_num}.png"
    if is_image_file(src):
        # Same route as the bench: wrap the image in a PDF, render with PyMuPDF.
        src = image_to_pdf(src, work_dir)
    import fitz
    with fitz.open(str(src)) as doc:
        pm = doc[page_num - 1].get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
        pm.save(str(out))
    return out, dpi


def doctr_items(png) -> list[tuple]:
    """docTR words of a page image: (x0, y0, x1, y1, text, conf, block_key, line_key)
    in page pixels. Large pages are read in overlapping tiles; a word is kept only
    by the tile whose core holds its centre."""
    import numpy as np
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(png) as im:
        img = np.asarray(im.convert("L"))
    h, w = img.shape[:2]
    model, lock = _doctr_model()
    if max(h, w) <= DOCTR_WHOLE_MAX:
        boxes = [(0, 0, (0, 0, w, h), img)]
    else:
        boxes = [(x, y, core, img[y:y + DOCTR_TILE, x:x + DOCTR_TILE])
                 for x, y, core in _tiles(h, w)]
    items = []
    for ti, (ox, oy, core, tile) in enumerate(boxes):
        th, tw = tile.shape[:2]
        with lock:
            res = model([np.stack([tile] * 3, axis=-1)])
        for bi, blk in enumerate(res.pages[0].blocks):
            for li, ln in enumerate(blk.lines):
                for wd in ln.words:
                    (x0, y0), (x1, y1) = wd.geometry
                    cx, cy = ox + (x0 + x1) / 2 * tw, oy + (y0 + y1) / 2 * th
                    if not (core[0] <= cx < core[2] and core[1] <= cy < core[3]):
                        continue
                    if not any(ch.isalnum() for ch in wd.value):
                        continue
                    items.append((ox + x0 * tw, oy + y0 * th, ox + x1 * tw, oy + y1 * th,
                                  wd.value, float(wd.confidence) * 100, (ti, bi), (ti, bi, li)))
    return items


def group_rows(items, ytol: float = 0.6) -> list[str]:
    """Page-wide text rows: words whose vertical centres are within ytol of the
    word height, left to right (the O-008 bench grouping, 26/32 on drawings)."""
    items = sorted(items, key=lambda t: ((t[1] + t[3]) / 2, t[0]))
    rows, cur, cy, ch = [], [], None, None
    for it in items:
        yc, hh = (it[1] + it[3]) / 2, max(1.0, it[3] - it[1])
        if cur and abs(yc - cy) <= ytol * max(ch, hh):
            cur.append(it)
        else:
            if cur:
                rows.append(cur)
            cur, cy, ch = [it], yc, hh
    if cur:
        rows.append(cur)
    return [" ".join(t[4] for t in sorted(r, key=lambda t: t[0])) for r in rows]


def group_blocks(items) -> list[str]:
    """docTR's own blocks and lines, blocks ordered top-down then left-right."""
    blocks: dict = {}
    for it in items:
        b = blocks.setdefault(it[6], {"y": it[1], "x": it[0], "lines": {}})
        b["y"], b["x"] = min(b["y"], it[1]), min(b["x"], it[0])
        b["lines"].setdefault(it[7], []).append(it)
    out = []
    for b in sorted(blocks.values(), key=lambda b: (round(b["y"] / 40), b["x"])):
        for ln in b["lines"].values():
            out.append(" ".join(t[4] for t in sorted(ln, key=lambda t: t[0])))
    return out


def doctr_lines(png, group: str | None = None) -> tuple[list[str], float, int]:
    """OCR a page image with docTR -> (lines, mean confidence 0-100, word count).
    group: 'rows' (default, page-wide rows) or 'blocks' (docTR blocks);
    env OCR_RAG_DOCTR_GROUP overrides."""
    items = doctr_items(png)
    group = group or os.environ.get("OCR_RAG_DOCTR_GROUP", "rows")
    lines = group_blocks(items) if group == "blocks" else group_rows(items)
    out = [ln for ln in lines if sum(ch.isalnum() for ch in ln) >= 2]
    confs = [it[5] for it in items]
    mean = sum(confs) / len(confs) if confs else 0.0
    return out, mean, len(confs)


def strip_ocr_block(content: str) -> str:
    """Page text without a previously appended [OCR] block."""
    if content.startswith(OCR_MARKER + "\n") or content == OCR_MARKER:
        return ""
    idx = content.find("\n" + OCR_MARKER + "\n")
    if idx < 0 and content.endswith("\n" + OCR_MARKER):
        idx = len(content) - len(OCR_MARKER) - 1
    return content[:idx].rstrip() if idx >= 0 else content


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def merge_ocr_text(existing: str, ocr_lines: list[str], mode: str = "new_words") -> tuple[str, str]:
    """Append OCR lines that add words the page text lacks.

    mode "new_words" (Tesseract): keep a line if >= 40 % of its words are new.
    mode "sequence" (docTR drawings): keep a line unless its whole word
    sequence already appears contiguously in the page text, so part numbers
    and notes whose single words occur elsewhere (title blocks) survive.

    Returns (new page content, appended text). The appended text is "" when
    OCR found nothing new; then the content is the existing text unchanged
    (minus any older [OCR] block).
    """
    base = strip_ocr_block(existing or "")
    base_toks = _tokens(base)
    have = set(base_toks)
    base_seq = " " + " ".join(base_toks) + " "
    added: list[str] = []
    seen: set[str] = set()
    for line in ocr_lines:
        toks = _tokens(line)
        if not toks:
            continue
        if mode == "sequence":
            if " " + " ".join(toks) + " " in base_seq:
                continue
        else:
            new = [t for t in toks if t not in have]
            if len(new) / len(toks) < 0.4:
                continue
        key = " ".join(toks)
        if key in seen:
            continue
        seen.add(key)
        added.append(line)
    if not added:
        return base, ""
    block = "\n".join(added)
    content = (base.rstrip() + "\n\n" if base.strip() else "") + OCR_MARKER + "\n" + block
    return content, block


def ocr_chunk_dicts(added: str, page_num: int, breadcrumb: str,
                    meta: dict | None = None) -> list[dict]:
    """Split appended OCR text into chunk dicts (ingest_document format)."""
    chunks: list[dict] = []
    buf: list[str] = []
    size = 0
    lines = added.split("\n") if added else []
    for line in lines:
        if buf and size + len(line) > CHUNK_CHARS:
            chunks.append("\n".join(buf))
            buf, size = [], 0
        buf.append(line)
        size += len(line) + 1
    if buf:
        chunks.append("\n".join(buf))
    metadata = {"source": CHUNK_SOURCE, **(meta or {})}
    return [
        {
            "page_start": page_num,
            "page_end": page_num,
            "breadcrumb": breadcrumb or "",
            "text": text,
            "chunk_type": CHUNK_TYPE,
            "confidence": 0.0,
            "metadata": metadata,
        }
        for text in chunks if text.strip()
    ]


def image_to_pdf(image_path, out_dir) -> Path:
    """Wrap an image file (all frames) in a PDF so the PDF tools can open it.

    The PDF has no text layer; page_ocr supplies the text.
    """
    from PIL import Image, ImageSequence
    Image.MAX_IMAGE_PIXELS = None
    out = Path(out_dir) / (Path(image_path).stem + ".pdf")
    with Image.open(image_path) as im:
        dpi = im.info.get("dpi", (300, 300))[0] or 300
        frames = [f.convert("L") for f in ImageSequence.Iterator(im)]
    frames[0].save(out, "PDF", resolution=float(dpi), save_all=True,
                   append_images=frames[1:])
    return out
