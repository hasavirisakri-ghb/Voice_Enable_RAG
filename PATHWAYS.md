# Voice-Enabled RAG System: Architecture & Implementation Specification

> **Team MissingMesh** | Hacker House Goa 2026 — Task 2  
> **Target SLA**: < 200 ms End-to-End Voice-to-Voice Latency  
> **Dataset**: `ai4bharat/MSMARCO-XI` (Multilingual Indic)

---

## 1. System Overview & Latency Budget

This system implements a low-latency, voice-in to voice-out Retrieval-Augmented Generation (RAG) pipeline optimized for Indic languages and English.

```
 [User Voice]
      │
      ▼ (Streaming WebSocket)
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │ 1. STT: Sarvam Saaras v3 (Partial Transcripts live)                         (~50 ms)   │
 └────────────────────────────────────────────────────────────────────────────────────────┘
      │
      ▼
 ┌────────────────────────────────────────────────────────────────────────────────────────┐
 │ SYNCHRONOUS IN-MEMORY FAST PATH (Total Sync Time: ~111 ms)                             │
 ├────────────────────────────────────────────────────────────────────────────────────────┤
 │ 2. Preprocessing & Tier-1 Guard : Unicode NFC + Regex Injection Filter      (~1 ms)    │
 │ 3. Query Vectorization          : FastEmbed ONNX (multilingual-e5-small)    (~3 ms)    │
 │ 4. Dense Retrieval & T2 Guard   : RAM Qdrant (HNSW + INT8 SQ, >0.65 gate)   (~6 ms)    │
 │ 5. Context Hydration            : Parent passage KV lookup (200-300 words)  (~1 ms)    │
 │ 6. LLM Generation Engine        : Groq LPU (llama-3-8b-instant) TTFT        (~65 ms)   │
 │ 7. Sentence Buffer & TTS Stream : 4-6 word buffer + Sarvam Bulbul           (~35 ms)   │
 └────────────────────────────────────────────────────────────────────────────────────────┘
      │
      ▼
 [Audio Output Begins Playing] ──► Cumulative E2E: ~161 ms (P50) / ~182 ms (P100) ✅
      │
      └─► [Async Background Worker]: Telemetry, P50/P70/P100 logging, & Safety Auditing
```

### End-to-End Latency Budget Breakdown

| Pipeline Stage | Engine / Component | Execution Mode | Latency Budget |
| :--- | :--- | :--- | :--- |
| **1. Speech-to-Text (STT)** | Sarvam Saaras v3 | Streaming WebSocket | **~50 ms** |
| **2. Preprocessing & T1 Guard** | Unicode NFC + Regex Sanitizer | Deterministic In-Memory | **~1 ms** |
| **3. Query Vectorization** | FastEmbed ONNX (`multilingual-e5-small`) | In-Process CPU | **~3 ms** |
| **4. Vector Retrieval & T2 Guard** | Qdrant In-Memory HNSW (INT8 SQ) | In-RAM Dense Lookup | **~6 ms** |
| **5. Context Hydration** | In-Memory Parent Cache | RAM Key-Value Lookup | **~1 ms** |
| **6. LLM TTFT & First Buffer** | Groq LPU (`llama-3-8b-instant`) | LPU SRAM Architecture | **~65 ms** |
| **7. Audio Synthesis Streaming** | Sarvam Bulbul (4-word sentence buffer) | Streaming Raw PCM | **~35 ms** |
| **Cumulative Voice-to-Ear** | **Complete Pipeline** | **Real-Time Streaming** | **~161 ms (P50)** |

---

## 2. Core Architecture Modules

### 2.1. Data Ingestion & Loading
* **Library**: `polars` for fast multi-threaded Parquet parsing.
* **Corpus**: `ai4bharat/MSMARCO-XI` shards (14 Indic languages + English).
* **Ingestion Strategy**:
  1. Extract `Translated_passages` and `English_passages` from Parquet files.
  2. Normalize text using Unicode NFC.
  3. Pre-build vector index and persist as a binary snapshot (`data/qdrant_snapshot.bin`).
  4. On application boot, restore the snapshot directly into RAM in **< 1.8 seconds**.

### 2.2. Hierarchical Chunking (Parent-Child + Semantic Split)
* **Parent Passage**: Full original passage (200–300 words) stored in an in-memory key-value map for LLM context hydration.
* **Child Micro-Chunks**: 40–60 words segmented along Indic sentence boundaries (`।` Purna Viram, `॥` Danda, `?`, `!`) using linguistic tokenization.
* **Metadata Tagging**: Each child chunk is tagged with `parent_id`, `lang` (`hi`, `ta`, `te`, `en`, etc.), and `passage_id`.

```
┌─────────────────────────────────────────────────────────────┐
│                       PARENT PASSAGE                        │
│          (200–300 words: Hydrated for LLM context)          │
│                                                             │
│  ┌───────────────┐  ┌───────────────┐  ┌─────────────────┐  │
│  │  CHILD CHUNK  │  │  CHILD CHUNK  │  │   CHILD CHUNK   │  │
│  │ (40–60 words) │  │ (40–60 words) │  │  (40–60 words)  │  │
│  │ (HNSW Index)  │  │ (HNSW Index)  │  │  (HNSW Index)   │  │
│  └───────────────┘  └───────────────┘  └─────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

### 2.3. Embedding & In-Memory Vector DB
* **Embedding Model**: `intfloat/multilingual-e5-small` (384 dimensions) via **FastEmbed** with ONNX runtime on CPU (bypassing PyTorch interpreter overhead).
* **Vector Store**: **Qdrant** running in RAM (`:memory:` / RAM-resident HNSW).
* **Index Configuration**:
  * Distance: `Cosine`
  * HNSW parameters: `m=16`, `ef_construct=100`
  * Scalar Quantization: `INT8` (reduces memory footprint by 4x while maintaining retrieval accuracy).

### 2.4. Dual-Path Guardrails & Groundedness
* **Tier 1 (Instant Fast Guard - <1 ms)**: In-memory regex patterns detecting prompt injection, instruction override, and explicit toxicity.
* **Tier 2 (Groundedness Filter - 0 ms added)**: Vector similarity gate. If the top retrieved chunk score is `< 0.65`, immediately return a polite refusal response without calling the LLM.
* **Async Deep Audit (Background Task)**: Non-blocking classification and hallucination scoring running after speech playback begins.

### 2.5. Orchestration Harness & Resilience
* **Async Engine**: Pure Python `asyncio` event-driven loop (no LangChain / LlamaIndex overhead).
* **Pydantic Validation**: Structured schema parsing on all internal data contracts.
* **Multi-Provider Circuit Breakers**:
  * *Primary LLM*: Groq LPU `llama-3-8b-instant` (~65 ms TTFT). Fallback: Together AI / OpenAI.
  * *Primary STT/TTS*: Sarvam Saaras v3 / Bulbul (~50 ms / ~35 ms). Fallback: ElevenLabs / Cartesia.
* **Dual Execution Modes**:
  * `DEV_MODE=true`: Uses local audio WAV files and a sample 1,000-record index for instant offline testing.
  * `PROD_MODE=true`: Full 14-language RAM index with live WebSocket audio streams.

### 2.6. Streaming Audio IO & Sentence Buffering
* **Micro-buffering**: LLM token stream is piped into a 4–6 word sentence buffer.
* **Boundary Flushing**: Flushes on Indic delimiters (`।`, `.`, `?`, `!`) or 5-word limits to trigger TTS audio playback before the LLM finishes generating the full response.

---

## 3. Project Directory Layout

```
Voice_Enable_RAG/
├── data/
│   ├── raw/                      # Downloaded MSMARCO-XI parquet shards
│   └── qdrant_snapshot.bin       # Pre-computed RAM vector snapshot
├── src/
│   ├── __init__.py
│   ├── config.py                 # App settings, API keys, thresholds
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── loader.py             # Polars parquet reader & processor
│   │   └── chunker.py            # Hierarchical & Indic semantic chunker
│   ├── indexing/
│   │   ├── __init__.py
│   │   ├── embedder.py           # FastEmbed ONNX engine
│   │   └── vector_store.py       # Qdrant in-memory HNSW + INT8 SQ
│   ├── guardrails/
│   │   ├── __init__.py
│   │   ├── tier1_fast.py         # Regex prompt injection & safety
│   │   └── tier2_grounded.py     # Cosine similarity gate
│   ├── llm/
│   │   ├── __init__.py
│   │   ├── groq_client.py        # Groq LPU streaming client
│   │   └── prompts.py            # Multilingual grounded prompt templates
│   ├── audio/
│   │   ├── __init__.py
│   │   ├── stt_stream.py         # Sarvam Saaras WebSocket STT
│   │   ├── tts_stream.py         # Sarvam Bulbul streaming TTS
│   │   └── sentence_buffer.py    # 4-6 word chunking buffer
│   └── pipeline/
│       ├── __init__.py
│       ├── orchestrator.py       # Asyncio event harness & circuit breaker
│       └── schemas.py            # Pydantic data models
├── benchmarks/
│   ├── benchmark_latency.py      # Automated P50/P70/P100 latency profiler
│   └── test_queries.json         # 500+ Indic evaluation queries
├── tests/
│   ├── test_chunker.py
│   ├── test_retrieval.py
│   └── test_end_to_end.py
├── PATHWAYS.md                   # This specification file
├── requirements.txt              # Core dependencies
├── main.py                       # CLI / WebSocket application entrypoint
└── README.md                     # Setup and execution guide
```

---

## 4. Dependencies (`requirements.txt`)

```
# Core Low-Latency Framework
fastembed>=0.3.0          # ONNX multilingual-e5-small embedding
qdrant-client>=1.9.0      # In-memory HNSW vector database
groq>=0.9.0               # Groq LPU streaming client
pydantic>=2.0             # Data validation and schemas
websockets>=12.0          # Real-time audio streaming
aiohttp>=3.9              # Async HTTP networking

# Data Ingestion & Indic NLP
polars>=1.0.0             # High-performance Parquet ingestion
pyarrow>=16.0.0           # Parquet engine support
indic-nlp-library>=0.91   # Indic sentence segmentation

# Audio & Hardware IO
sounddevice>=0.4.6        # Live microphone and speaker playback
numpy>=1.26.0             # Audio PCM buffer processing

# Optional / Backups
elevenlabs>=1.0.0         # Fallback STT/TTS provider
cartesia>=1.0.0           # Fallback low-latency TTS
rich>=13.0.0              # Console status and latency tables
```

---

## 5. Implementation Roadmap

| Phase | Deliverable | Action Items |
| :--- | :--- | :--- |
| **Phase 1 (Days 1–2)** | **Data Ingestion & Chunking** | Fetch `MSMARCO-XI` shards via Polars; build Hierarchical chunker with Indic sentence segmentation. |
| **Phase 2 (Days 3–4)** | **FastEmbed & Qdrant Snapshot** | Set up ONNX embedder; index chunks in Qdrant with INT8 SQ; export/load disk snapshot. |
| **Phase 3 (Days 5–6)** | **STT, Groq LPU & Prompting** | Wire Sarvam Saaras WebSocket; connect Groq LPU `llama-3-8b-instant`; configure Indic grounding prompts. |
| **Phase 4 (Days 7–8)** | **Async Harness, Guardrails & TTS**| Build custom `asyncio` loop; add Tier-1/Tier-2 guardrails; connect Sarvam Bulbul with 4-word sentence buffer. |
| **Phase 5 (Days 9–10)**| **Benchmarking & Submission** | Run automated 500-query benchmark; verify P50 < 165ms, P100 < 200ms; record demo and submit. |
