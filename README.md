# OCR-RAG: Document Retrieval Agent

A pipeline for ingesting large engineering PDFs (tenders, specifications, etc.) into a searchable SQLite FTS5 database, exposed via an MCP server for LLM-powered retrieval.

## What This Does

1. **PDF Splitting** — Large PDFs (1000+ pages) are split into logical sections using a PDF splitter
2. **OCR & Extraction** — [Marker](https://github.com/VikParuchuri/marker) converts each PDF into structured JSON with OCR, layout detection, and section hierarchy
3. **Table Enhancement** — pdfplumber extracts accurate tables to replace Marker's table output where possible
4. **Ingestion** — Extracted content is stored page-by-page in SQLite with FTS5 full-text search, section breadcrumbs, and LLM-extracted metadata
5. **MCP Server** — An MCP server provides search, navigation, and re-extraction tools for LLM agents
6. **Web Chat** — The built-in web chat now answers by using that same MCP tool surface instead of a separate private retrieval path

## Current Status

- PDF splitter working — splits large tenders into logical parts by section boundaries
- Marker OCR pipeline set up (marker-pdf v1.10.2 with surya-ocr)
- Ingestion script (`ingest.py`) complete — Marker JSON parsing, pdfplumber table enhancement, LLM metadata extraction via Anthropic API
- MCP server (`mcp_server.py`) complete — full-text search, section search, page navigation, re-extraction fallbacks
- Tested with a 1567-page tender document split into 36 parts

## Prerequisites

- Python 3.10+
- [marker-pdf](https://pypi.org/project/marker-pdf/) (`pip install marker-pdf`)
- An `ANTHROPIC_API_KEY` environment variable (for LLM metadata extraction and MCP-backed web chat)

## LLM provider (Anthropic / Grok A/B)

Both the folder chat and the document checker default to Anthropic but can run on
**Grok (xAI)** instead, for cost/quality A/B comparison. Grok is OpenAI-compatible
and reuses the same MCP tools, source tracking and finding schema.

| Surface | Switch | Default model | Grok model env |
|---------|--------|---------------|----------------|
| Folder chat | `OCR_RAG_CHAT_PROVIDER=anthropic\|grok` | `claude-sonnet-4-6` (`ANTHROPIC_CHAT_MODEL`) | `GROK_CHAT_MODEL` (`grok-4.3`) |
| Doc checker | `CHECKER_PROVIDER=anthropic\|grok`, or per-run `metadata.provider` | `claude-opus-4-8` (`CHECKER_MODEL`) | `CHECKER_GROK_MODEL` (`grok-4.3`) |

Grok needs `XAI_API_KEY` (or `GROK_API_KEY`); `XAI_BASE_URL` defaults to
`https://api.x.ai/v1`. The checker reads `metadata.provider` per run first, so you
can launch one run on Anthropic and one on Grok against the same documents.

Grok reasoning + caching are wired to match the Anthropic path for a fair A/B:
`reasoning_effort` is set to `medium` for the chat, mirrors the checker's `effort`
(`low|medium|high|xhigh|max` → grok `low|medium|high`) for the deep checking pass,
and `none` for the no-thinking verify/plan passes. xAI's automatic prompt caching
is engaged via a per-conversation `x-grok-conv-id` header (sticky routing), and
cached tokens flow into the usage totals.

## Setup

```bash
./setup.sh
```

Or manually:
```bash
pip install -r requirements.txt
pip install marker-pdf
```

## Commands

### 1. Split a large PDF

Use the PDF splitter to break a large document into sections.

### 2. Run Marker OCR

**Single file:**
```bash
marker_single input.pdf --output_format json --output_dir output/
```

**Batch (folder of PDFs):**
```bash
# Use --workers 1 to avoid excessive RAM usage (each worker loads ~4-6GB of ML models)
marker samples/split_output --workers 1 --output_format json --output_dir samples/split_output
```

> **Note:** With `--workers 2`, Marker loads 5 ML models (layout, recognition, table, detection, OCR error) per worker process. This can easily consume 10-12GB+ of RAM. Use `--workers 1` for machines with limited memory.

### 3. Ingest into SQLite

```bash
# Ingest a project folder
python ingest.py --project samples/split_output --db docs.db

# Ingest a single PDF
python ingest.py --pdf input.pdf --db docs.db --project-name MyProject

# Skip LLM metadata extraction
python ingest.py --project samples/split_output --db docs.db --skip-llm
```

### 4. Start the MCP Server

```bash
python mcp_server.py --db docs.db --port 8200
```

The HTTP MCP endpoint is OAuth-protected by default. It reuses the existing
BYOM authorization server at `https://oauth.esteem.co.in`, validates public
bearer tokens through BYOM's introspection endpoint, and requires the `imap`
scope currently issued by BYOM. No BYOM signing secret is copied into OCR-RAG.

For isolated local development only, OAuth can be disabled explicitly:

```bash
OCR_RAG_MCP_OAUTH_ENABLED=0 python mcp_server.py --db docs.db --port 8200
```

### 5. Start the Web App

```bash
python web.py --db docs.db --port 8201 --mcp-port 8200
```

The web UI chat uses the same MCP tools exposed on the local MCP server, so the in-app assistant and external MCP clients investigate folder documents through the same interface.

## Page OCR (drawings, scans, image files)

`ingest_fast_pdf` OCRs a page with local tesseract (psm 3, 300 dpi) when it
is an image file (.tif/.tiff/.png/.jpg), is classed `drawing`, has under 200
characters of text, is a large sheet (longer side >= ~A3), is mostly a raster
image with little text, or has >= 5000 vector paths. The rules live in
`page_ocr.py`. OCR never replaces digital text: only lines with new words are
appended after an `[OCR]` line and stored as `ocr` chunks.

| Variable | Default | Meaning |
|---|---|---|
| `OCR_RAG_PAGE_OCR` | `1` | `0` turns page OCR off for uploads |
| `OCR_RAG_PAGE_OCR_DPI` | `300` | render resolution (minimum 300) |
| `OCR_RAG_PAGE_OCR_WORKERS` | `2` | parallel tesseract processes per upload |

Backfill existing documents (resumable; progress in table `page_ocr_runs`):

```bash
docker run --rm --cpus 2 --network none -v /btrfs/ocr-rag:/btrfs/ocr-rag \
  --entrypoint python3 ocr-rag-ocr-rag reocr_pages.py \
  --db /btrfs/ocr-rag/data/docs.db --folder "J281 - Tender documents" [--dry-run]
```

Embeddings for semantic_search (resumable, one document per commit):

```bash
docker run --rm --cpus 1 --network none -v /btrfs/ocr-rag:/btrfs/ocr-rag \
  --entrypoint python3 ocr-rag-ocr-rag embed_backfill.py \
  --db /btrfs/ocr-rag/data/docs.db --all --threads 1
```

### OCR router (docTR) — O-009

`OCR_RAG_OCR_ROUTER=1` (set in docker-compose.yml) sends image files, sheets >= A3, vector drawings (>= 5000 paths)
and image-only drawing pages to docTR 1.2 (fast_base + crnn_vgg16_bn, weights baked into the image, CPU). Large pages
are read in 1,800 px tiles at 300 dpi (PyMuPDF render), words grouped in page-wide rows. Everything else stays on
Tesseract. For docTR results the merge keeps a line unless its word sequence is already on the page. `0` = Tesseract only.
Bench O-008 drawings: 26/32 exact digit strings (Tesseract 10/32).

Backfill on another LAN machine, apply on the server:

```bash
reocr_pages.py --db docs.db --all --only-doctr --export-jobs jobs.jsonl          # server, router on
ocr_jobs.py jobs.jsonl results.jsonl --workers 4 --threads 3 --path-map OLD=NEW  # any machine, same image
reocr_pages.py --db docs.db --all --only-doctr --results results.jsonl           # server
union_ocr.py --db docs.db --old-db <backup before the docTR run>                  # add back Tesseract lines docTR missed
```

### Headings v2 — O-011

`fast_pipeline.apply_headings_v2`: PDF bookmarks (`OCR_RAG_HEADINGS_BOOKMARKS`), SECTION/PART title join
(`OCR_RAG_HEADINGS_SECTION_JOIN`), bare-label / repeated-heading filter (`OCR_RAG_HEADINGS_FILTER`); each "0" = off,
all off = the old pipeline. Bench: E1 breadcrumbs 0 -> 105/129, E2 18 -> 65/65, H1 unchanged.

Re-process existing PDFs in place (doc and page ids kept, OCR text re-merged, no re-OCR):

```bash
reprocess_headings.py build --db SNAPSHOT --out bundles --list-only ...        # which docs change (v2 off vs on)
reprocess_headings.py build --db SNAPSHOT --out bundles --changed-from bundles/build_log.jsonl --path-map OLD=NEW
reprocess_headings.py apply --db docs.db --bundles bundles --folder-order "Codes and Standards"
```

## MCP OAuth configuration

External clients connect to the public OCR-RAG MCP URL and discover BYOM from
`/.well-known/oauth-protected-resource`. Missing or invalid credentials receive
a `401` response with an OAuth resource-metadata challenge. The normal BYOM
authorization-code + PKCE login is then used to obtain the bearer token.

| Environment variable | Default | Purpose |
|---|---|---|
| `OCR_RAG_MCP_OAUTH_ENABLED` | `1` | Enforce OAuth on MCP HTTP requests |
| `OCR_RAG_OAUTH_ISSUER` | `https://oauth.esteem.co.in` | Existing BYOM authorization server |
| `OCR_RAG_OAUTH_INTROSPECTION_URL` | `<issuer>/introspect` | BYOM token-validation endpoint |
| `OCR_RAG_OAUTH_TOKEN_AUDIENCE` | `https://byom.esteem.co.in` | Audience used by current BYOM access tokens |
| `OCR_RAG_OAUTH_REQUIRED_SCOPE` | `imap` | Scope required on an accepted BYOM token |
| `OCR_RAG_MCP_RESOURCE_URL` | derived from request | Canonical public OCR-RAG MCP resource URL |
| `OCR_RAG_INTERNAL_MCP_TOKEN` | random per process | Optional fixed credential for trusted localhost components |

When Nginx or another reverse proxy terminates TLS, preserve the
`Authorization` header and send `X-Forwarded-Proto` and `X-Forwarded-Host`.
Set `OCR_RAG_MCP_RESOURCE_URL` explicitly if those headers are unavailable.
OAuth authenticates access to the shared company knowledge base; it does not
create separate per-user document stores.

### Administrator authorization

The web session and MCP bearer subject are checked against the `is_admin`
column in `data/checks.db`. Authorization is enforced server-side with a fresh
database lookup on every management request; hiding controls in the browser is
only a usability measure.

Administrators can create, rename, and delete folders; list/manage documents;
upload or discard source files; start, retry, or cancel ingestion; manage jobs
and quality flags; and call document-correction MCP tools. Other authenticated
users retain read-only knowledge access through Ask, Check, History, search,
and cited document/page views.

Grant, revoke, or list administrators from the application directory:

```bash
./venv/bin/python -m docchecker.adminctl grant alice@esteem.co.in
./venv/bin/python -m docchecker.adminctl revoke alice@esteem.co.in
./venv/bin/python -m docchecker.adminctl list
```

## MCP Server Tools

| Tool | Description |
|------|-------------|
| `list_projects` | List all projects |
| `list_documents` | List documents in a project |
| `get_document_info` | Full metadata for a document |
| `get_toc` | Section tree for a document |
| `search_pages` | Full-text keyword search |
| `search_sections` | Search section headings |
| `get_page` | Get full page content with context |
| `get_adjacent` | Get next/previous page |
| `reextract_page` | Re-extract page from original PDF via pdfplumber |
| `reextract_table` | Re-extract table from original PDF via pdfplumber |

## Architecture

```
PDF ──► PDF Splitter ──► Marker (OCR/JSON) ──► ingest.py ──► SQLite (FTS5)
                                                                  │
                                                           MCP Server ──► LLM Agent
```
