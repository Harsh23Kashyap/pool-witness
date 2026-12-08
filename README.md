# Pool Witness

Pool Witness makes a candidate-filtering failure inspectable: a small similarity-ranked pool can discard every pair that satisfies the original constraints, even when a feasible pair exists in the full target.

This independent companion is motivated by *Example-Driven Intent Synthesis for Constrained Data Bundle Retrieval: Focused Text Snippet Extraction and Beyond* (arXiv:2605.19246v6). The app uses invented numeric vectors, fixed original bounds and exact pair enumeration. It is a diagnostic study, not a reproduction of the source's text models or full pipeline.

## Findings

Across 48 authored cases at two candidate budgets (96 cells), similarity filtering loses all feasible pairs in five cells. A constraint-aware reserve reduces that to two at the same pool sizes. The reserve lowers optimum quality in 13 of the 91 cells where both pools remain feasible. All five similarity losses occur in the authored opposed-ranking regime. The extension does not guarantee feasibility or dominate quality.

The full target is feasible in all 96 cells. Objective-only selection is valid in 24 cells and satisfies 174 of 288 feature constraints. These are finite authored examples, not estimates of natural failure prevalence or language quality. Equal candidate counts do not imply equal total computation: the reserve scans all features, and the diagnostic oracle searches the full target.

## Use the app

Open a saved case, choose a candidate budget and pool, then inspect retained and omitted tuples. Load the saved choice or the full-pool optimum, or select any two tuples for a browser calculation against all three original bounds. Pair ledger enumerates and filters candidate pairs; Cohort exposes both feasibility rescues and quality regressions. JSON exports include the complete input case, all method receipts, selected pair and artifact hashes. CSV exports follow the active pair filter.

The first lost-feasible case is case 38, budget 20. Its full-pool optimum is pair 12 + 17, quality 170; both tuples are omitted by similarity filtering. The reserve finds pair 8 + 11, quality 63. The original default remains prospectively fixed at case 1, budget 20.

## Validate and serve

The offline scientific checks and build need Python 3.12 or later, with no external Python dependencies:

```sh
python3 code/check_study.py
python3 code/check_controls.py
python3 build.py
python3 -m http.server 8000 --directory website
```

Open http://localhost:8000. The page SHA-checks its fetched payload before displaying results. Google Fonts have local fallbacks. Saved study values are replayed; manual pair checks and the pair ledger are browser calculations, with no model inference.

To rerun the primary study without replacing saved outputs, use a separate directory containing `code/` and `study/`, plus empty `results/` and `analysis/` directories. Run `python3 code/run_study.py`, then `python3 code/run_study.py --replay`; compare both files with the published `results/study.json`. The runner refuses to overwrite an existing output. Inputs, generator and protocol must retain their sealed hashes.

The optional source-function probe needs NumPy 2.4.4 (`requirements-source.txt`):

```sh
python3 code/check_source_ranking.py
```

This executes only reviewed, AST-isolated numeric ranking functions from the pinned MIT-licensed source file, not the full upstream package or a model. Its selected IDs and ordering agree in all 96 case/budget probes.

## Evidence and limits

`study/` holds the prospective protocol, complete inputs and seal. `results/` holds full receipts, exact replay, independent validation, invariance controls and source probes. The independent SQLite checker verifies 122,688 pair evaluations, all pools, original bounds, margins, optimal tie sets and summaries. Six planted corruptions are rejected. Six hand-calculated answers, 96 row-order and 288 feature-unit invariances pass. The scientific replay is byte-identical. Timing is retained as local engineering metadata; it is not a production or paper-runtime comparison.

Read `FINDINGS.md`, `SOURCES.md`, `QUALITY.md` and `NOTICE.md` for exact scientific and verification scope. No CPLEX, topic model, text corpus, source relaxation loop, SketchRefine, GPU, language model or participant study was run. No author endorsement, novelty or user benefit is established.
