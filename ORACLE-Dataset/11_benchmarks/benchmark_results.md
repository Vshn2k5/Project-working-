# ORACLE-Dataset Scalability & Storage Efficiency Benchmark

- **Source PDF:** `kerala_orange_book_2026.pdf` (358 pages)
- **Un-executed Stages (Explicitly Marked):** Live LLM Extraction (`remote LLM deferred`), Live AuraDB Persistence (`authorization boundary`), OCR (`Tesseract/OCRmyPDF not installed locally`).

| Pages | Audit (s) | Baseline Chunks | Optimized Chunks | Char Saved | Embed Pass 1 (s) | Embed Cached Pass 2 (s) | Cache Hit Rate |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.212 | 21 | 12 | 3373 | 1.2447 | 0.0143 | 1.0 |
| 25 | 0.7117 | 55 | 32 | 9563 | 3.0584 | 0.0365 | 1.0 |
| 50 | 1.3025 | 112 | 75 | 9635 | 6.4119 | 0.0984 | 1.0 |
| 100 | 3.2395 | 231 | 165 | 9778 | 23.4098 | 0.1739 | 1.0 |
| 200 | 6.0961 | 516 | 371 | 10120 | 38.8645 | 0.507 | 1.0 |
| 358 | 9.8232 | 893 | 649 | 10930 | 52.829 | 1.0546 | 1.0 |
