# FIPL — Verified evaluation evidence

Reference notes only. Not the assessed submission/report.md. The formal report must be authored independently. Sources: supplied terminal outputs and screenshots, 18 December 2026.

## Evaluation metadata

- Candidate: DIPANJAN
- Repository URL supplied by candidate: https://github.com/D4777373/force_intellect-FIPL-Winter-Assessment26-27-main-FIPL-Winter-Assessment26-27-main
- Dataset: practice_tickets.json
- Sample size: 20
- Schema version: 1.0
- Production release tag: production-release-v1
- Python environment previously reported: Python 3.10.12, Linux, CPU inference

## Exact official metrics

Source: experiments/contextual_metrics.json and contextual_diagnostics.json; same values as previously supplied submission/metrics.json.

| Key | Value |
|---|---:|
| solvability_accuracy | 1.0 |
| clarity_f1 | 0.9231 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.8 |
| avg_cost_usd_per_ticket | 0.0 |

## Additional diagnostics (contextual experiment)

| Diagnostic | Recorded value |
|---|---:|
| Module accuracy | 0.7 |
| Module labels available | 20 |
| Citation-eligible tickets | 15 |
| Citation hits | 12 |
| Schema-valid predictions | 20 |
| Fallback predictions | 0 |
| Average latency (ms) | 1266.8201 |
| Median latency (ms) | 6.3043 |
| P95 latency (ms) | 9203.4248 |
| P95 latency (seconds) | 9.2034248 |
| Maximum latency (ms) | 10186.5743 |
| Within 15 seconds (%) | 100.0 |
| Latency target met | true |
| Evaluation latency (ms) | 25376.1507 |

These are the recorded contextual experiment timings, not a new production benchmark. Confirm the appropriate final production P95 from its corresponding run rather than substituting the test suite runtime.

## Confusion matrices

| Task | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| Clarity | 6 | 1 | 0 | 13 |
| Technical routing | 4 | 0 | 0 | 16 |

## Contextual pipeline counters

| Counter | Recorded value |
|---|---:|
| processed | 20 |
| grounded_preserved | 12 |
| restricted_preserved | 4 |
| llm_calls | 3 |
| abstained | 3 |
| irrelevant_technical_filtered | 1 |
| manual_preserved | 1 |
| agent attempted | 3 |
| agent abstained | 3 |

The recorded run attempted three LLM calls and abstained on all three. These counters alone do not establish a causal gain in official metrics from the LLM.

## Errors listed by contextual diagnostics

| Ticket | Recorded error categories |
|---|---|
| T-20001 | citation |
| T-20003 | clarity, module |
| T-20005 | citation |
| T-20007 | module |
| T-20008 | citation |
| T-20012 | module |
| T-20015 | module |
| T-20017 | module |
| T-20019 | module |

The diagnostic identifies categories, not exact causes or corrective actions. Inspect the corresponding gold and predicted records before drawing conclusions. Keep restricted prediction content private.

## Model and implementation evidence

| Item | Observed value / location |
|---|---|
| Default contextual LLM | qwen2.5:3b, Ollama |
| Smaller experimental LLM | qwen2.5:1.5b |
| Embedding model | sentence-transformers/all-MiniLM-L6-v2 |
| Retrieval | BM25, semantic retrieval, RRF |
| Production file | solution/production.py |
| Contextual pipeline file | solution/pipeline_contextual.py |
| Contextual agent file | solution/contextual_agent.py |
| Access control file | solution/access_control.py |
| Viewer file | solution/viewer.py |
| Metric calculation file | solution/metrics.py |

## Test evidence

Command: python -m pytest -q

Recorded output: 338 passed in 19.17s

The test suite runtime is not a per-ticket latency measurement.

## Evidence files observed in private_outputs/

- cold_predictions.jsonl
- offline_predictions.jsonl
- practice_inputs.jsonl
- practice_predictions.jsonl
- security_inputs.jsonl
- security_predictions.jsonl
- smoke_inputs.jsonl
- smoke_predictions.jsonl
- test_predictions.jsonl

Keep these private. Their filenames establish existence, not the contents or results of every run.

## Local commands for inspection

```bash
cat submission/metrics.json
cat experiments/contextual_metrics.json
cat experiments/contextual_diagnostics.json
python -m pytest -q
python validation/validate_submission.py --submission submission/ --predictions private_outputs/practice_predictions.jsonl
```

## Submission constraints (from the supplied company template)

- Exactly two files inside submission/: report.md and metrics.json.
- Write report.md independently, without AI drafting, rewriting or editing.
- Keep all seven original headings, section limits, and the total limit of 1,200 words.
- One Mermaid diagram in Section 2; no images in the formal report.
- Remove template comments.
- Official metric values must match generated metrics.json.
- Official validator must pass.
