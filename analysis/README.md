# Analysis of the WSP editing sessions

Everything here is computed from the session records (`runs/editing/`), the evaluation folders (`runs/eval/`,
`runs/baseline-a40/`) and the original weights (`Qwen/Qwen3.5-0.8B` at revision `2fc06364`). No GPU is needed; the
C3 teacher forcing runs on a Mac (MPS, bf16) in about two hours.

Design: `docs/superpowers/specs/2026-12-05-wsp-analysis-design.md`. Pre-registered analyses:
`docs/analysis-plan.md` (the 2026-12-05 addendum lists the exploratory ones). `analysis/out/SUMMARY.md` collects
the key numbers.

## Running

```bash
.venv/bin/pip install -r requirements-analysis.txt
.venv/bin/python -m analysis.run_all              # all deterministic steps (about 5 minutes with the sample cache)
.venv/bin/python -m analysis.run_all --heavy      # + checkpoint hashing/reconstruction and C3 teacher forcing
.venv/bin/python -m analysis.run_all --only outcomes process
.venv/bin/python -m pytest tests/                 # unit tests; WSP_SLOW_TESTS=1 adds the full rerun test
```

The original weights are read from `models/Qwen3.5-0.8B/` (or `WSP_BASE_MODEL`, or the Hugging Face cache).
`WSP_SESSIONS` and `WSP_ANALYSIS_OUT` point the whole pipeline at another session list or output folder.

## Adding repeat 2

1. Add one line per new session to `analysis/sessions.json` (name, editor, domain, repeat, the two evaluation
   folders; leave an evaluation empty if it was not run). Missing cells show as "not run" everywhere.
2. `python -m analysis.run_all --heavy`. The C3 cache (`out/data/mechanism/`) only computes the new sessions.
3. Qualitative steps for each new session, as for repeat 1:
   - `python -m analysis.packets <session>`; two readers (R1 Opus 5.5, R2 Sonnet 5.5) following
     `analysis/qual/reader_brief.md`; `python -m analysis.citecheck <file> <session>` until clean;
   - `python -m analysis.agreement` (pairs the readings and writes `out/qualitative/merged/<session>.json`);
   - one adjudicator following `analysis/qual/adjudicator_brief.md`; then a third reader (R3, Fable 5.2), rerun
     `analysis.agreement`, and a round-2 adjudicator following `analysis/qual/adjudicator_round2_brief.md`;
   - add the new session's claims to `analysis/qual/claim_checks.json` and rerun `--only claims`;
   - rerun the cross-session synthesis (`analysis/qual/synthesis_brief.md`) with the new adjudicated files.
   The blind error sample stays the repeat-1 sample (labels exist for it); it is not redrawn.

## Modules

| Module | Design section | Output |
|---|---|---|
| `config`, `load`, `text`, `stats`, `tables`, `figs` | shared | `out/data/samples.csv` (one row per answer) |
| `integrity` | 0 (checks) | stops on any mismatch; `E5_duplicates.json` |
| `outcomes` | A | T1, T1b, T2, T3, F1, F2 |
| `process` | B1-B5 | T4-T7b, F3-F5, `out/data/problem_classes.csv` |
| `sampling` | B6, examples | blind error items and key, before/after example collection |
| `timeline`, `records`, `packets`, `show`, `citecheck` | E | T18, T18b, F8, reading packets, citation checker |
| `practice` | F | T15, T15b, F9 |
| `anatomy` | D | T12, T12b, T13, F7, sparse deltas in `out/edits/` |
| `mechanism` | C3 | T11, T11b, F6 |
| `agreement` | 5.4, B6, B7 | Q1, Q2, T8, T9, merged readings, label disputes |
| `closing` | B8 (exploratory) | T19, T19b, T19c (how math answers end their thinking) |
| `claims` | C1, C2 | T10 |
| `effort` | G | T18c, T16 |
| `convergence` | H | T17, F10 |
| `verify` | 8 | V1 (independent re-implementation of T1, T4, T5, T12) |

## Who did what

Numbers come from the deterministic scripts above. Interpretation was split between agents that could not see
each other's work:

| Role | Model | Blind to |
|---|---|---|
| Session readers R1 / R2 / R3 | Opus 5.5 / Sonnet 5.5 / Fable 5.2 | benchmark results, each other |
| Error coders C1 / C2 / C3 | Opus 5.5 / Sonnet 5.5 / Fable 5.2 | which model wrote the answer, each other |
| Label adjudicator (rounds 1 and 2) | Opus 5.5 | which coder said what, which model wrote the answer |
| Session adjudicators (rounds 1 and 2, one per session) | Opus 5.5 | benchmark results |
| Cross-session synthesis S1 / S2 / S3 | Opus 5.5 / Sonnet 5.5 / Fable 5.2 | benchmark results, each other |
| Independent re-implementer | Sonnet 5.5 | `analysis/` code |

The design gave R2, C2 and S2 to Fable 5.2. Fable's usage limit moved them to Sonnet 5.5; when Fable was
available again, its readings were added as a third reader (R3, C3, S3) rather than replacing Sonnet's. Round 1
adjudicates R1 and R2; round 2 checks the round-1 result against R3 and goes back to the record for every
difference (`qual/adjudicator_round2_brief.md`; round-1 files are kept in `adjudicated/round1/` and
`sessions/round1/`). Existing items are never deleted or reordered, so claim checks keep their indices.
Every quoted fact in a reading or adjudication is checked against the record by `citecheck`.

## Output index (`analysis/out/`)

- `tables/`: every table as `.csv` and `.md` (the `.md` starts with a one-paragraph note on how it was made).
- `figures/`: every figure as `.pdf` and `.png`.
- `qualitative/readings/`, `merged/`, `adjudicated/`: R1/R2 readings, their machine pairing, the adjudicated
  readings. `qualitative/sessions/`: one reconstruction document per session (report appendix).
- `qualitative/errors/`: blind items, both coders' labels, disputes and their adjudication.
- `qualitative/examples/`: before/after answer examples.
- `edits/`: each final edit as a sparse safetensors file (changed rows or columns of each tensor); apply with
  `analysis.anatomy.apply_sparse`.
- `reimpl/`: the independent re-implementation and its outputs.
- `data/` (not committed, rebuilt by `run_all`): sample table, C3 cache, intermediate CSVs.
