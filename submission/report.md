---
candidate_name: "DIPANJAN"
github_repo: "https://github.com/D4777373/force_intellect-FIPL-Winter-Assessment26-27-main-FIPL-Winter-Assessment26-27-main"
llm_models: ["Ollama qwen2.5:3b (contextual ticket analysis and evidence checks)", "Ollama qwen2.5:1.5b (experimental comparison)"]
embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
retrieval: "BM25 + semantic passage retrieval + Reciprocal Rank Fusion (RRF)"
storage: ["JSON files", "Local knowledge index"]
extensions_built: [smarter_retrieval, better_testing, safety]
avg_cost_usd_per_ticket: 0.0
p95_latency_seconds: 9.2034248
---

# Report

## 1. Summary

I built an AI support assistant for ERP tickets. It searches previous tickets and module notes, checks whether a ticket is clear and decides if developer help is needed. It combines regular Python logic, hybrid retrieval and a local Qwen model. The strongest results on the practice dataset are 100% solvability accuracy and technical routing F1 of 1.0. The application also protects technical fixes through access control.

## 2. Architecture

```mermaid
flowchart TD
    A[New ticket] --> B[Preprocess and assess ticket]
    K[Past tickets and module notes] --> L[Local knowledge index]
    B --> C[BM25 and semantic retrieval]
    L --> C
    C --> D[Rank fusion and evidence checks]
    D --> E{Contextual review needed?}
    E -->|Yes| F[Local Qwen LLM]
    E -->|No| G[Evidence-based decisions]
    F --> G
    G --> H[Prediction and confidence]
    H --> I[Role-aware viewer]
    I --> J[Authorized output]
```

T-20002 is about a part number losing its leading zeros during upload.

1. The ticket contains the observed problem and error code INV-SER-014.
2. Retrieval can use this error code to find the relevant historical ticket.
3. In the earlier error analysis, the system accepted T-10038 and classified the ticket as inventory and clear.
4. The final contextual diagnostics do not list this ticket among the errors. Its normal solution can be viewed without a developer-only fix.

This flow keeps the evidence checks separate from the language model so that the model does not need to answer every ticket.

## 3. How it decides

- **R1 — Solvability:** The system separates support problems from requests for new features, training and other work that needs a person. It does not try to provide a technical fix for every request.
- **R2 — Clarity:** The system checks the available description, error codes, symptoms and supporting evidence. When information is missing, it can request clarification instead of giving an unsupported solution.
- **R4 — Technical routing:** A technical decision is based on applicable evidence from historical tickets. A database, code or server-level repair must be handled by a developer. A normal setting or permission change may be handled by support.
- **R5 — Privacy:** The application separates normal solutions and restricted developer fixes. The role-aware viewer uses the supplied role, user and assigned developer information. Only the assigned developer may view a technical fix. Ticket text cannot change the viewer's permissions. The logic is implemented in `solution/access_control.py` and `solution/viewer.py`, not just in an LLM prompt.

Confidence depends on available evidence. When the contextual model cannot support a decision, the system can abstain and retain the existing evidence-based result. Raw predictions must be stored privately because they can contain restricted details.

## 4. Finding the right sources

The knowledge base uses 60 historical tickets and five module notes. The 20 practice tickets are only used for evaluation.

BM25 helps find relevant technical terms and error codes. MiniLM embeddings help find related meanings when a user describes a problem using different words. Reciprocal Rank Fusion combines the retrieval rankings. Evidence checks help reject sources that do not apply to the actual ticket.

The contextual Qwen model can review selected cases instead of being called for every ticket. This keeps the normal path fast and reduces dependence on generated answers. The retrieval code is organized in files such as `solution/bm25.py`, `solution/semantic.py` and `solution/hybrid.py`.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
| BM25 and evidence checks | Basic word overlap | Match technical terms and reject unrelated sources | T-20002: matching error code in earlier analysis |
| Semantic retrieval and RRF | Keywords alone | Find related wording and combine ranking signals | Final citation hit rate 0.8 (combined system) |
| Contextual local LLM | LLM on every ticket | Review selected uncertain cases and allow abstention | 3 LLM calls, 3 abstentions |
| Code-based access control | Prompt instructions | Restrict technical fixes by viewer role and assignment | Access-control tests included in the passing suite |
| Automated regression tests | Manual examples only | Check behavior across components and scenarios | 338 tests passed |

## 6. Results

| Metric | Value on practice_tickets |
|---|---:|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.9231 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.8 |
| avg_cost_usd_per_ticket | 0.0 |

The contextual run evaluated 20 tickets. It found 12 of 15 eligible citations; module accuracy was 70%. P95 latency was 9.2034248 seconds on the local CPU setup, measured by the evaluator. All 20 tickets completed within 15 seconds. The separate test suite passed 338 tests.

- T-20001: citation error. The bank upload ticket has an error code but no sample file. I would check whether evidence was lost during filtering or clarification and retain relevant citations when supported.
- T-20003: clarity and module errors. The user describes duplicate order numbers without a conventional error code. I would improve symptom-based clarity and sales-module recognition.
- T-20005: citation error. The description refers to supplier product numbers without an example. Earlier analysis identified evidence filtering as the failure stage. I would improve semantic matching for buying and supplier references.

The exact final failure stages for these tickets need a trace-level check. Generalization and access-control tests are included in the automated suite.

## 7. Limitations and next steps

The dataset is small, so practice-set results do not guarantee the same performance on new tickets. Module classification and citations need more improvement. The local language model was called three times in the contextual evaluation and abstained each time, so this run does not prove that the model increased accuracy.

With more time I would test more ERP vocabulary, paraphrases and unusual symptoms on separate unseen tickets. I would improve module classification and compare retrieval methods on a larger dataset. I would also measure both cold and warmed inference latency.

The CLI assumes that viewer identity and ticket assignment are trusted inputs. In a real service, these should come from authenticated users and the ticket assignment system. Zero API cost excludes local computer and electricity costs.
