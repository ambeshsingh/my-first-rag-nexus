# Nexus Company Enterprise RAG — Feature Architecture & Technical Reference

This document provides a comprehensive, feature-by-feature breakdown of the **Nexus Company Enterprise RAG** pipeline—explaining what each capability is, the problem it solves, how it works internally, and where it is implemented in the codebase.

---

## Architecture Pipeline Overview

```mermaid
flowchart TD
    GCS["1. GCS PDFs (20 Files)"] --> Loader["2. Persona Tagger & PyPDFLoader"]
    Loader --> Chunker["3. Recursive Splitter (1000 / 200)"]
    Chunker --> Chroma[("4. ChromaDB + Vertex AI text-embedding-005")]

    Query["User Question + Persona"] --> Memory["5. Multi-Turn Query Reformulator"]
    Memory --> RBAC["6. Pre-Retrieval RBAC Filter ($in)"]

    subgraph Stage1["Stage 1: High-Recall Hybrid Retrieval"]
        RBAC --> MMR["7. Dense Chroma MMR (60%)"]
        RBAC --> BM25["8. Persona-Filtered BM25 (40%)"]
        MMR & BM25 --> RRF["9. Reciprocal Rank Fusion (RRF)"]
    end

    RRF --> Rerank["10. FlashRank Cross-Encoder Reranker"]
    Rerank --> Grounded["11. Grounded Gemini Synthesis + Citations"]
    Grounded --> UI["12. Streamlit UI & Diagnostics"]

    PipelineEval["13. Native + Ragas Evaluation Suites"] -.->|"Hit@5, MRR, RBAC, Faithfulness, Context Precision/Recall"| Stage1
```

---

## 1. GCS Document Ingestion & Automated Persona Metadata Tagging
**Implementation:** [`src/document_loader/gcs_file_loader.py`](src/document_loader/gcs_file_loader.py) (`gcs_file_loader`, `get_document_persona`, `DOCUMENT_PERSONA_MAP`)

Automated ingestion is the entry point of the RAG system that converts raw enterprise PDFs stored in cloud object storage into structured, access-labeled LangChain `Document` objects. Using `GCSDirectoryLoader` configured with `PyPDFLoader`, the loader pulls all 20 company documents directly from Google Cloud Storage (`gs://amby-open-ragbench-bucket/nexus_long_pdfs/`) and iterates through every loaded page. Via `get_document_persona()`, it inspects each PDF filename against `DOCUMENT_PERSONA_MAP` and automatically stamps `metadata["persona"]` (defaulting to `"employee"` if unrestricted) and `metadata["filename"]` onto every page before splitting. This guarantees that sensitivity classifications (such as `executive`, `engineering`, `hr`, `sales`, `security`, and `finance`) are permanently coupled to the document content from the moment it enters the pipeline.

---

## 2. Structure-Aware Recursive Chunking & JSONL Artifact Export
**Implementation:** [`src/document_chunker/recursive_text_splitter.py`](src/document_chunker/recursive_text_splitter.py) (`recursive_text_splitter`, `upload_chunks_to_gcs`)

Recursive chunking breaks multi-page PDF documents into retrieval-sized passages without arbitrarily slicing mid-sentence or losing structural boundaries. Implemented with LangChain's `RecursiveCharacterTextSplitter`, it splits documents hierarchically along natural text delimiters (`["\n\n", "\n", ".", " "]`) using `chunk_size=1000` characters and `chunk_overlap=200` characters, generating 83 indexed chunks across the current corpus while automatically preserving page numbers, filenames, and persona metadata on every chunk. The 200-character overlap preserves context across adjacent chunk boundaries so facts near the end of one section remain connected to the start of the next. Additionally, `upload_chunks_to_gcs()` can serialize every chunk (`chunk_id`, `text`, `metadata`, `doc_title`) into JSON Lines format and persist it back to GCS (`nexus_chunks/chunks.jsonl`) for inspection and pipeline reproducibility.

---

## 3. Persistent Dense Vector Store with Vertex AI Embeddings
**Implementation:** [`src/document_embedder/chroma_store.py`](src/document_embedder/chroma_store.py) (`get_or_create_vector_store`, `create_vector_store`, `load_vector_store`, `get_embedding_model`)

The dense vector store converts text chunks into high-dimensional numerical representations and persists them locally on disk so retrieval runs without re-ingesting documents on every execution. Using Google Vertex AI's `text-embedding-005` model (`VertexAIEmbeddings`), `create_vector_store()` computes semantic embeddings for each chunk with deterministic IDs (`chunk_00000`, `chunk_00001`, …) and writes them alongside chunk text and metadata into a persistent ChromaDB database (`./chroma_db`, collection `nexus_rag_docs`). Through `get_or_create_vector_store(force_reindex=...)`, the pipeline checks if a populated Chroma store already exists on disk and loads it immediately—completely skipping GCS downloads, PDF parsing, and embedding API calls during normal queries, while allowing full rebuilds whenever `--reindex` is explicitly passed.

---

## 4. Role-Based Access Control (RBAC) via Pre-Retrieval Metadata Filtering
**Implementation:** [`src/document_retriever/rag_retriever.py`](src/document_retriever/rag_retriever.py) (`PERSONA_PERMISSIONS`, `get_advanced_retriever`, `get_bm25_retriever`) & [`src/document_embedder/chroma_store.py`](src/document_embedder/chroma_store.py) (`query_similar_chunks`)

Pre-Retrieval Metadata Filtering enforces strict enterprise authorization boundaries at the database and index level before any similarity scoring or LLM synthesis occurs. `PERSONA_PERMISSIONS` defines a seven-role hierarchy (`employee`, `hr`, `engineering`, `security`, `sales`, `finance`, `executive`) mapping each user identity to its allowed document categories. When a query executes, ChromaDB receives a `{"persona": {"$in": allowed}}` filter so unauthorized chunks (such as confidential executive compensation tables or client SOWs) are excluded *before* vector distance ranking, and the BM25 index is built solely over the authorized chunk subset. Unlike fragile prompt-based guardrails, this prevents unauthorized data from ever entering the LLM context window—making the system immune to prompt-injection attacks and ensuring all top-$k$ slots are filled with permitted content (verified at 100.0% compliance with zero leakage in evaluations).

---

## 5. Maximal Marginal Relevance (MMR) Diversity Search
**Implementation:** [`src/document_retriever/rag_retriever.py`](src/document_retriever/rag_retriever.py) (`get_advanced_retriever`) & [`src/document_embedder/chroma_store.py`](src/document_embedder/chroma_store.py) (`query_similar_chunks`)

Maximal Marginal Relevance (MMR) is a vector selection strategy that prevents search results from being crowded by redundant, nearly identical chunks from the same document page. Standard cosine similarity search often returns multiple overlapping chunks that state the same fact slightly differently, starving the LLM of complementary information elsewhere in the corpus. Configured with `search_type="mmr"`, `fetch_k=25`, `k=5`, and `lambda_mult=0.7` (in `rag_retriever.py`), the retriever first pulls a wider candidate pool of 25 semantically closest authorized chunks and iteratively chooses the final $k$ chunks that maximize relevance to the query while penalizing similarity to chunks already selected—yielding broader coverage across relevant policy clauses and specifications.

---

## 6. Persona-Filtered Sparse Keyword Search (BM25)
**Implementation:** [`src/document_retriever/rag_retriever.py`](src/document_retriever/rag_retriever.py) (`get_bm25_retriever`, `get_all_documents_from_vector_store`)

BM25 (Best Matching 25) is a statistical lexical ranking algorithm that scores documents based on exact term frequency and inverse document frequency (TF-IDF) rather than dense semantic meaning. While neural embeddings excel at conceptual paraphrasing, they can sometimes blur exact identifiers such as internal project codenames (`Project Aegis`, `Project Titan`, `Project Orion`), acronyms (`SLA`, `GDPR`, `DSAR`, `SOW`, `SDLC`), or specific numeric thresholds (`50,000 events`, `$25,000`). To power lexical matching without re-fetching PDFs from GCS, `get_all_documents_from_vector_store()` reads stored chunks directly from local ChromaDB via `.get()`, and `get_bm25_retriever()` filters those records against `PERSONA_PERMISSIONS` before constructing an RBAC-compliant `BM25Retriever` (`rank_bm25`) scoped strictly to the caller's role.

---

## 7. Hybrid Search with Reciprocal Rank Fusion (RRF)
**Implementation:** [`src/document_retriever/rag_retriever.py`](src/document_retriever/rag_retriever.py) (`get_hybrid_retriever`)

Hybrid Search unifies dense semantic retrieval and sparse lexical keyword matching so queries benefit simultaneously from conceptual understanding and exact-term precision. Implemented via LangChain's `EnsembleRetriever`, `get_hybrid_retriever()` runs the RBAC-filtered Chroma MMR retriever (weighted `0.6`) and the RBAC-filtered BM25 retriever (weighted `0.4`) in parallel against the user query, then fuses their ranked result lists using Reciprocal Rank Fusion (RRF). Because RRF operates purely on document ranks ($1 / (k + \text{rank})$) rather than incompatible raw cosine distances and BM25 scores, chunks that rank well across both legs naturally rise to the top without brittle score-calibration tuning.

---

## 8. Two-Stage Cross-Encoder Reranking with FlashRank
**Implementation:** [`src/document_retriever/rag_retriever.py`](src/document_retriever/rag_retriever.py) (`rerank_documents`, `get_cross_encoder_ranker`, `ask_question_conversational`)

Cross-Encoder Reranking adds a high-precision Stage 2 neural filter on top of Stage 1 Hybrid Search to form an industry-standard **Retrieve & Rerank** architecture. Whereas Stage 1 bi-encoders (`text-embedding-005`) encode the query and each document separately, FlashRank's ONNX cross-encoder (`ms-marco-TinyBERT-L-2-v2`, cached persistently in `.cache/flashrank/`) processes the query and each candidate chunk together (`[CLS] query [SEP] chunk [SEP]`), applying full token-to-token cross-attention to judge true contextual relevance. Under `search_mode="rerank"` (the default mode), Stage 1 casts a wide high-recall net (`initial_k=15`), and `rerank_documents()` scores all candidates on CPU in milliseconds, attaches `rerank_score`, `stage1_rank`, and `stage2_rank` metadata for diagnostics, and passes only the cleanest `top_k=5` chunks to Gemini—achieving `1.000` Faithfulness and `0.979` Context Precision in Ragas evaluation.

---

## 9. Multi-Turn Conversational Memory & Contextual Query Reformulation
**Implementation:** [`src/document_retriever/rag_retriever.py`](src/document_retriever/rag_retriever.py) (`reformulate_query`, `ask_question_conversational`) & [`app.py`](app.py)

Multi-Turn Conversational Memory allows users to ask natural follow-up questions with pronouns or implicit references (for example, *"What is the peak events per second SLA for **it**?"* after discussing Project Aegis) without breaking retrieval. In a stateless RAG pipeline, searching Chroma or BM25 for `"it"` yields irrelevant matches. Before retrieval runs, `reformulate_query()` inspects up to the last 6 messages from `chat_history` (skipping the LLM call on Turn 1 when history is empty) and prompts Gemini to rewrite ambiguous follow-ups into self-contained standalone search queries (e.g., *"What is the peak events per second SLA for Project Aegis?"*). This reformulated query drives both Stage 1 Hybrid retrieval and Stage 2 FlashRank reranking, while the original question is answered conversationally.

---

## 10. Strictly Grounded Answer Synthesis & Source Citations
**Implementation:** [`src/document_retriever/rag_retriever.py`](src/document_retriever/rag_retriever.py) (`format_documents_with_citations`, `build_rag_chain`, `get_llm`)

Grounded synthesis constrains the generative model to produce verifiable, auditable answers backed exclusively by the retrieved document excerpts. First, `format_documents_with_citations()` wraps every retrieved chunk in a structured header containing excerpt index, persona role tag, source PDF filename, page number, and FlashRank score (when available). Next, `build_rag_chain()` binds those formatted excerpts to `gemini-3.5-flash` at `temperature=0.0` (via `ChatVertexAI` or `ChatGoogleGenerativeAI` when a Gemini API key is set) with strict system instructions: never fabricate or extrapolate facts, cite every claim using `[Source: filename.pdf, Page: X]`, and explicitly state `"Based on the available documents, I do not have enough information to answer this question."` whenever the authorized context does not support an answer.

---

## 11. Interactive Streamlit Web UI with Live Persona Switching & Diagnostics
**Implementation:** [`app.py`](app.py)

The Streamlit web application provides an interactive browser interface (`streamlit run app.py`) for exploring multi-turn RAG behavior, RBAC isolation, and retrieval diagnostics in real time. Using `@st.cache_resource`, it loads the persistent ChromaDB store once into memory and stores conversation turns in `st.session_state.messages`. A sidebar control panel lets users switch live between all 7 RBAC personas (displaying permitted document categories and automatically clearing chat history upon role change to prevent cross-persona context leakage), toggle between `Two-Stage Rerank (FlashRank)`, `Hybrid Search (Dense MMR + BM25)`, and `Dense MMR Only`, and tune `Final Context Chunks (Top-K)` and `Stage 1 Candidate Pool` sliders. Beneath every assistant reply, an expandable **View Retrieval & Rerank Diagnostics** drawer exposes the rewritten standalone search query, Stage 1 $\to$ Stage 2 rank shifts, FlashRank relevance scores, and chunk previews.

---

## 12. Native Enterprise Evaluation & RBAC Security Benchmark Suite (Option A)
**Implementation:** [`src/evaluation/evaluate_rag.py`](src/evaluation/evaluate_rag.py), [`data/eval_dataset.json`](data/eval_dataset.json), & [`evaluation_report.md`](evaluation_report.md)

The native evaluation suite provides automated, end-to-end benchmarking of retrieval accuracy, answer groundedness, latency, and access-control security across all three retrieval strategies (`mmr`, `hybrid`, `rerank`). Evaluating 8 curated golden enterprise test cases (`EVAL-01` through `EVAL-08`), `run_benchmark()` calculates **Hit Rate @ 5** (`100.0%` across all modes) and **Mean Reciprocal Rank (MRR)** (`1.000` for Rerank and MMR, `0.938` for Hybrid), uses Gemini as an automated JSON-auditing faithfulness judge (`88.8%` for Rerank and MMR), and profiles average end-to-end latency (`3.37s` for Rerank). Crucially, `evaluate_rbac_security()` actively probes restricted questions using unauthorized personas (such as an `employee` requesting executive bonus structures or Project Aegis specs) to verify `100.0%` compliance (`6/6` tests passed with zero leaked chunks) and exports `evaluation_report.md` and `data/eval_results.json`.

---

## 13. Standardized Ragas v2 Evaluation Suite on Vertex AI (Option B)
**Implementation:** [`src/evaluation/evaluate_ragas.py`](src/evaluation/evaluate_ragas.py), [`data/eval_dataset.json`](data/eval_dataset.json), & [`ragas_report.md`](ragas_report.md)

The Ragas evaluation suite brings standardized, claim-level RAG benchmarking into the pipeline while running completely on Google Cloud Vertex AI with zero OpenAI credentials. Using `ragas` (`0.4.4`) v2 collection metrics (`Faithfulness`, `AnswerRelevancy`, `ContextPrecision`, `ContextRecall`), `build_ragas_judges()` binds `llm_factory("gemini-3.5-flash", provider="google")` and `GoogleEmbeddings(model="text-embedding-005")` via `google.genai.Client(vertexai=True, ...)`. Evaluating each response against verbatim-grounded `reference` answers in `data/eval_dataset.json` under bounded async concurrency (`asyncio.Semaphore`), it decomposes answers into atomic statements for NLI verification and scores chunk ranking quality—demonstrating that Two-Stage FlashRank Rerank achieves `1.000` Faithfulness, `0.979` Context Precision, `0.917` Context Recall, and the fastest latency (`3.26s`), persisted to `ragas_report.md` and `data/ragas_results.json`.
