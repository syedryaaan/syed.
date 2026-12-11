# RAG Assignment — Image-to-Text Pipeline

A complete, end-to-end Retrieval-Augmented Generation (RAG) assistant built over an **image-only scanned PDF** (`data/meridian_ops_handbook_scanned.pdf`, 8 pages, 0 embedded text characters). Implements every required indexing, hybrid retrieval, grounded generation, and evaluation step.

---

## Pipeline Architecture (Steps 0–8)

### Indexing (Build Once)
1. **Load & Extract (`src/step1_ocr.py`)**: Renders each scanned PDF page to PNG at 200 DPI (`pymupdf`) and extracts text via **Tesseract OCR** (`pytesseract`), verifying `0` embedded PDF characters and retaining `page_number` metadata.
2. **Clean (`src/step2_clean.py`)**: Applies all five required cleaning operations while preserving `page_number` metadata:
   - **Text Normalization**: Unicode NFKC, smart quotes, em/en-dashes, soft-hyphen repair.
   - **Header & Footer Removal**: Detects and strips recurring top/bottom document banners across pages.
   - **Page Number Removal**: Strips body page-number labels (`Page X of Y`) from text while keeping `page_number` in metadata.
   - **Whitespace Cleaning**: Collapses extra spaces and rejoins OCR-wrapped lines within paragraphs.
   - **Duplicate Text Removal**: Removes repeated compliance notices and duplicated boilerplate lines.
3. **Chunk (`src/step3_chunk.py`)**: **Semantic Chunking** using Sentence Transformer (`all-MiniLM-L6-v2`) sentence embeddings and cosine-similarity breakpoints with heading awareness (`min_chars=280`, `max_chars=900`).
4. **Embed (`src/step4_embed.py`)**: Encodes all semantic chunks into L2-normalized 384-dimensional dense vectors using **`all-MiniLM-L6-v2`**.
5. **Vector Store (`src/step5_store.py`)**: Persists chunks, embeddings, and `page_number` metadata in **ChromaDB** (`cosine` distance).

### Query Time (Every Question)
6. **Retrieve (`src/step6_retrieve.py`)**: **Hybrid Search RAG** combining **BM25** keyword search (`rank-bm25`) and **dense vector search** (`ChromaDB`), merged with **Reciprocal Rank Fusion (RRF, $k=60$)** to return **Top $K = 3$** chunks.
7. **Generate Answer (`src/step7_generate.py`)**: Uses the configured LLM (`claude-haiku-5.5` via Anthropic SDK) with strict context-only grounding, `[Page X]` citations, and explicit refusal when the answer is not in the retrieved document.

### Evaluation
8. **Evaluate (`src/step8_evaluate.py`)**: Compares **Pipeline A (Naive RAG baseline: plain top-3 dense search)** against **Pipeline B (Required pipeline: Steps 1–7)** across `golden_test_set.csv` (12 answerable real-problem questions + 3 out-of-scope refusal questions) and writes `results.csv`.

---

## Project Structure

```text
.
├── main.py                              # End-to-end CLI runner (Steps 0–8 + Demo mode)
├── golden_test_set.csv                  # 15 evaluation questions (12 answerable + 3 to refuse)
├── results.csv                          # Per-question evaluation results (Naive RAG vs Required)
├── terminal_output.txt                  # Complete terminal output (STEP 0 to RUN COMPLETE)
├── requirements.txt                     # Pinned Python dependencies
├── data/
│   └── meridian_ops_handbook_scanned.pdf # Generated 8-page image-only scanned PDF
└── src/
    ├── config.py                        # Paths, model names, chunking & retrieval parameters
    ├── pdf_generator.py                 # Generates the image-only scanned PDF
    ├── step1_ocr.py                     # Step 1: PDF -> PNG -> Tesseract OCR
    ├── step2_clean.py                   # Step 2: 5-stage OCR text cleaning
    ├── step3_chunk.py                   # Step 3: Semantic chunking
    ├── step4_embed.py                   # Step 4: SBERT embeddings
    ├── step5_store.py                   # Step 5: ChromaDB persistence
    ├── step6_retrieve.py                # Step 6: Dense baseline + Hybrid BM25/Dense/RRF
    ├── step7_generate.py                # Step 7: Context-only cited/refusal LLM generation
    └── step8_evaluate.py                # Step 8: Golden test set evaluation & metrics
```

---

## Prerequisites & Setup

- **Python**: 3.13+
- **System OCR**: Tesseract (`brew install tesseract` on macOS)
- **LLM Environment Variables**: `ANTHROPIC_AUTH_TOKEN` (or `ANTHROPIC_API_KEY`), `ANTHROPIC_BASE_URL`, `ANTHROPIC_MODEL`

Create and populate the virtual environment:
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

---

## How to Run (Terminal Commands)

Activate the virtual environment once (or prefix commands with `.venv/bin/python`):
```bash
source .venv/bin/activate
```

### 1. Full Pipeline Run (Steps 0–8, writes `results.csv` and `terminal_output.txt`)
```bash
.venv/bin/python main.py --save-terminal-log
```
Specify your name / roll number in STEP 0:
```bash
.venv/bin/python main.py --student "Your Name (Roll No)" --save-terminal-log
```

### 2. Live Demo Mode (Fresh start + 3 demo questions + 1 live instructor question)
Interactive prompt for the instructor's question:
```bash
.venv/bin/python main.py --demo --skip-eval
```
Or supply the instructor's question via CLI:
```bash
.venv/bin/python main.py --instructor-question "How quickly must we report a leaked mcs_live_ API key?" --skip-eval
```

### 3. View Specific Steps from Saved Terminal Output
Print **all** steps (`STEP 0` to `RUN COMPLETE`):
```bash
cat terminal_output.txt
```
Print **STEP 6 & STEP 7** only (Retrieve & Answers):
```bash
sed -n '61,88p' terminal_output.txt
```
Print **STEP 8 & RUN COMPLETE** only (Evaluation tables & Summary):
```bash
sed -n '90,134p' terminal_output.txt
```

### 4. Regenerate the Scanned Image-Only PDF
```bash
.venv/bin/python -m src.pdf_generator
```

---

## Evaluation Summary (`K = 3`)

Results from `terminal_output.txt` / `results.csv` over `golden_test_set.csv` (12 answerable + 3 out-of-scope):

| Pipeline | Hit Rate @ 3 | MRR | Answer Correctness | Faithfulness | Refusal Rate | Wrongly Refused (In-Scope) | Avg Time / Question |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naive RAG** (Dense Top-3) | 1.000 | 1.000 | 0.904 | 0.991 | 1.000 | 0 | 2.26 s |
| **Required** (Hybrid BM25 + Dense + RRF) | 1.000 | 0.958 | 0.881 | 0.943 | 1.000 | 0 | 2.51 s |

> Note: On exact-code troubleshooting query `G6` (`ERR-503-POOL-EXHAUSTED` + `pg_stat_activity`), Hybrid BM25 + Dense + RRF improved Answer Correctness from `0.55` (Naive Dense) to `0.97` by surfacing both the Page 3 error distinction and the Page 4 database inspection & failover chunks together.
