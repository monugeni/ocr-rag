FROM python:3.12-slim

# Same system deps deploy.sh installs on the prod box
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils ghostscript qpdf \
    ocrmypdf tesseract-ocr tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# ponytail: app lives at /btrfs/ocr-rag inside the container too — the DB and
# docchecker store absolute paths, so mirroring the prod path avoids any migration.
WORKDIR /btrfs/ocr-rag
# Semantic search (semantic_search tool + ingest embeddings). The old systemd venv
# had these; the first Docker image (2026-08-07) dropped them, so semantic_search
# failed with "numpy is required". CPU-only torch wheel: no CUDA on this host.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
    torch==2.12.0+cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# Bake the embedding model into the image so the container needs no network at
# query time (HF_HUB_OFFLINE below). all-MiniLM-L6-v2 runs locally on CPU.
ENV HF_HOME=/opt/hf
RUN python3 -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
# docTR OCR for drawings, large sheets and TIFFs (OCR_RAG_OCR_ROUTER, O-009).
# Weights for fast_base + crnn_vgg16_bn are baked in; nothing is fetched at
# runtime. opencv headless: the slim image has no libGL.
ENV DOCTR_CACHE_DIR=/opt/doctr
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.12.0+cpu "torchvision<1" python-doctr==1.2.0 && \
    pip uninstall -y opencv-python >/dev/null 2>&1 || true && \
    pip install --no-cache-dir opencv-python-headless && \
    python3 -c "from doctr.models import ocr_predictor; ocr_predictor(det_arch='fast_base', reco_arch='crnn_vgg16_bn', pretrained=True)"
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY . .

# docchecker defaults its worker python to <app>/venv/bin/python; no venv here
ENV OCR_RAG_PYTHON=/usr/local/bin/python3

EXPOSE 8200 8201
CMD ["python3", "web.py", "--db", "/btrfs/ocr-rag/data/docs.db", \
     "--port", "8201", "--mcp-port", "8200", \
     "--uploads-dir", "/btrfs/ocr-rag/data/uploads"]
