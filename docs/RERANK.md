# RERANK.md — learned candidate scorer

Status: **Phase 0 + Phase 1 implemented** (2026-07-15). Model at `datasets/reranker/model.json`.

## The problem

The reranker (`engine/generation/rerank.py`) picked bad candidates because the heuristic
score `length + cleanliness + cosine(query, candidate)` is a poor proxy for quality:

- `_length_bonus` gave a hard −0.30 to anything outside `[RERANK_MIN_LEN, RERANK_MAX_LEN]`,
  so the longest = most substantive candidate was punished for being long.
- `cosine(query, candidate)` is noisy on short text and rewarded generic echo replies.

Live example (query `так`): the substantive candidate scored +0.126 (len −0.30) and lost to
an empty `будь ласка!🙏😊` (+0.666). Hand-tuned weights don't rank candidates — train it.

## Implemented

- **Phase 0** (fallback when no model): `_length_bonus` no longer punishes long text (only
  too-short −0.3, over-max soft `RERANK_LONG_PENALTY=-0.05`); `sim` × `RERANK_SIM_WEIGHT=0.5`.
- **Phase 1**: `parsing/preference/train_reranker.py` — pure-Python logistic regression
  (no numpy/sklearn), weights stored as JSON. Inference is a dot product over 8 features, so
  the engine gains no heavy deps.
- **Shared feature extractor** `engine.generation.rerank.features` (8 features:
  good/bad-centroid cosine, query cosine, len, emoji, unique-ratio, url, hashtag) is imported
  by both the trainer and `pick_best`, guaranteeing train/serve parity.
- `pick_best` loads the model → `P(good)`, argmax; falls back to the Phase-0 heuristic when
  `RERANK_MODEL_FILE` is absent.
- Parity: serve `query = target.text`; training uses the last context line's text. Reply is
  normalized with `strip_speaker_prefix` on both paths. Centroids/mean/std are computed on the
  train split only.

## First result (n=116, good=75)

- `train_auc=0.957 test_auc=0.711`; weights `good_sim=+2.25 bad_sim=-2.96 query_sim=+0.26
  len=+0.12` — the model learned a **positive** length weight, reversing the old −0.30 penalty.
- Top-1 on the live example (`так`): the substantive candidate scores `p=0.720`, above the
  generic `будь ласка!` at `p=0.631` — it fixes the exact failure we started from.

## Acceptance measured — learned v1 underperforms (do not ship as default)

Harvested 16 real candidate sets (3 candidates each) from `grades.jsonl` contexts, labeled the
intended winner (`datasets/reranker/eval.jsonl`), measured top-1 agreement:

| ranker | top-1 agreement |
|--------|-----------------|
| learned v1 | 4/16 = 0.25 |
| Phase-0 heuristic | 6/16 = 0.38 |
| random (3-way) | ~0.33 |

The learned model scores **below random and below the heuristic** — `AUC=0.71` on absolute
good/bad labels did NOT transfer to picking the better candidate among same-model samples
(the distribution-mismatch the design flagged). So the learned reranker is **gated behind
`RERANK_LEARNED=False`**; serve uses Phase-0 by default. Caveats: labels are an LLM-judge proxy
(not the persona's own taste), n=16 is small, and candidates are all mediocre (generator ceiling).

**The real fix is the training signal, not more of the same labels.** Absolute good/bad can't
teach "which of these N is better." Train on **within-context pairwise preference**
(winner > losers) harvested exactly like `datasets/reranker/eval.jsonl`. Until there's enough of
that, the heuristic stays the default.

## Data & training

- Labels: `datasets/labeled/grades.jsonl` (human good/bad from `parsing.labeling.grade`).
  Optional future source: `llm.successful_dialogs` flywheel scores (same `_combined` logic as
  `parsing/preference/build_orpo.py`).
- Retrain: `python -m parsing.preference.train_reranker` (needs Ollama + `bge-m3`). Cheap, CPU,
  seconds. Re-run after grading more — this is the flywheel.

## Capture (the pairwise flywheel)

The right training signal is **within-context pairwise** (which of these N candidates is best
*for this context*), not absolute good/bad — see the acceptance result above. That data is
produced live:

1. **Capture** — with `RERANK_CAPTURE=true`, `reply.generate_reply` appends every multi-candidate
   turn to `RERANK_CAPTURE_FILE` (`datasets/reranker/pending.jsonl`):
   `{key, prompt, query, candidates, picked}`. `prompt` is exactly what the model saw (post
   thread-focus + parent-hint, plus the persona prime), so features at label time match serve.
   `key` = sha1(prompt + candidates) for dedup. Write is best-effort (try/except, never blocks a
   reply) and only fires when there is more than one candidate.
2. **Label** (planned) — a `grade`-style TUI over `pending.jsonl`: show context + numbered
   candidates, pick the winner (or skip), append `{context, query, winner, losers}` pairs.
3. **Train pairwise** (planned) — `train_reranker` pairwise mode: logistic on
   `features(winner) − features(loser)`, directly optimizing "winner ranks above loser". Same
   feature model, correct loss.

`datasets/reranker/eval.jsonl` (16 hand-labeled sets) is the current acceptance set for this loop.

## Caveats & next steps

- Labels are absolute good/bad and "good" is mostly real human text; the reranker discriminates
  among same-model samples at serve time — a different distribution. High AUC ≠ picks the better
  candidate.
- **Acceptance = top-1 agreement on ~15-20 real candidate sets** (harvest from rerank DEBUG
  logs), not AUC. AUC is modest here due to thin data.
- Phase 2 (a full cross-encoder trained on `build_orpo` pairs) is stronger but needs a GPU —
  blocked on 8GB like ORPO (see ROADMAP). ORPO fixes the generator; the reranker fixes the
  selector — complementary.

## Related constraint — RAG few-shot

RAG (past good replies injected as few-shot) is a *different* use of `bge-m3`, and it stays OFF
on the Gemma-3-4B persona: stacking exemplars in the live tagged format blurs the turn boundary and
degenerates output (single-char "Н"), worst under jailbreak prompts. See the RAG constraint in
`ROADMAP.md`. The reranker does not depend on RAG — it only scores already-generated candidates.
