# Nexus Enterprise RAG — Ragas Evaluation Report

**Date:** 2026-12-01 14:07:25
**Judge LLM:** `gemini-3.5-flash` (Vertex AI, `temperature=0.0`)
**Judge Embeddings:** `text-embedding-005` (Vertex AI)

---

## 📊 Ragas Comparative Scorecard

| Retrieval Strategy | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Avg RAG Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dense MMR Only** | 0.969 | 0.694 | 0.937 | 1.000 | 4.36s |
| **Hybrid Search (MMR + BM25)** | 0.979 | 0.820 | 0.906 | 1.000 | 4.15s |
| **Two-Stage Rerank (FlashRank)** | 1.000 | 0.697 | 0.979 | 0.917 | 3.26s |

---

## 🔍 Per-Question Breakdown (Two-Stage Rerank)

| ID | Persona | Target Document | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| `EVAL-01` | `engineering` | `Project_Aegis_Functional_Spec.pdf` | 1.000 | 0.984 | 1.000 | 1.000 |
| `EVAL-02` | `engineering` | `Project_Titan_Migration_Plan.pdf` | 1.000 | 0.000 | 1.000 | 1.000 |
| `EVAL-03` | `executive` | `Compensation_and_Bonus_Structure.pdf` | 1.000 | 0.858 | 0.833 | 1.000 |
| `EVAL-04` | `employee` | `Parental_Leave_Policy.pdf` | 1.000 | 0.899 | 1.000 | 1.000 |
| `EVAL-05` | `security` | `Data_Privacy_and_GDPR_Compliance.pdf` | 1.000 | 0.000 | 1.000 | 0.333 |
| `EVAL-06` | `finance` | `Procurement_and_Vendor_Policy.pdf` | 1.000 | 0.975 | 1.000 | 1.000 |
| `EVAL-07` | `sales` | `Project_Orion_Client_SOW.pdf` | 1.000 | 0.996 | 1.000 | 1.000 |
| `EVAL-08` | `employee` | `AI_and_LLM_Usage_Policy.pdf` | 1.000 | 0.867 | 1.000 | 1.000 |

---

## 📝 Metric Definitions
- **Faithfulness**: Fraction of atomic claims in the generated response strictly supported by retrieved chunks.
- **Answer Relevancy**: Semantic alignment (cosine similarity) between generated synthetic questions and the original prompt.
- **Context Precision**: Signal-to-noise ranking quality — whether ground-truth-relevant chunks appear at top ranks.
- **Context Recall**: Coverage of the ground-truth `reference` statements within the retrieved chunks.
