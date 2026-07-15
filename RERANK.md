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

## Data & training

- Labels: `datasets/labeled/grades.jsonl` (human good/bad from `parsing.labeling.grade`).
  Optional future source: `llm.successful_dialogs` flywheel scores (same `_combined` logic as
  `parsing/preference/build_orpo.py`).
- Retrain: `python -m parsing.preference.train_reranker` (needs Ollama + `bge-m3`). Cheap, CPU,
  seconds. Re-run after grading more — this is the flywheel.

## Caveats & next steps

- Labels are absolute good/bad and "good" is mostly real human text; the reranker discriminates
  among same-model samples at serve time — a different distribution. High AUC ≠ picks the better
  candidate.
- **Acceptance = top-1 agreement on ~15-20 real candidate sets** (harvest from rerank DEBUG
  logs), not AUC. AUC is modest here due to thin data.
- Phase 2 (a full cross-encoder trained on `build_orpo` pairs) is stronger but needs a GPU —
  blocked on 8GB like ORPO (see ROADMAP). ORPO fixes the generator; the reranker fixes the
  selector — complementary.
