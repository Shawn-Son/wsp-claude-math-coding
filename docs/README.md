# Documents

In reading order. The design documents are dated records: each was written and approved before the work it
describes, and later changes are noted in the next document rather than edited in.

| Document | What it fixes |
|---|---|
| [`design/2026-12-01-editing-prep.md`](design/2026-12-01-editing-prep.md) | Architecture (Mac controller, Great Lakes worker), isolation, the files frozen for comparability with the baseline, gates G1–G8 |
| [`design/2026-12-01-editing-protocol.md`](design/2026-12-01-editing-protocol.md) | What the editor sees and can do, the pass budget, when a session ends, what counts as the result, and every difference from the original study (section 8) |
| [`analysis-plan.md`](analysis-plan.md) | The pre-registered analysis, committed before the first scored session, with dated additions of 12/3 (second evaluation run) and 12/5 (exploratory analyses) |
| [`gates/2026-12-01-pre-editing.md`](gates/2026-12-01-pre-editing.md), [`gates/2026-12-02-pre-session.md`](gates/2026-12-02-pre-session.md) | Results of the gates passed before any scored session, and the freeze of harness and brief |
| [`editing-sessions.md`](editing-sessions.md) | Index of the six repeat-1 sessions, the deviations to state in the report, and the audit verdict fixed before the evaluations |
| [`design/2026-12-03-evaluation.md`](design/2026-12-03-evaluation.md) | Two evaluation runs with separate seeds and baselines, the self-chaining queue, gates E1–E5 |
| [`design/2026-12-05-analysis.md`](design/2026-12-05-analysis.md) | The analysis modules (A–I), the role-separated qualitative reading, and how correctness is checked |
| [`running.md`](running.md) | How to run each stage |

The four design documents and the 12/2 gate log were written in Korean and are given here in English
translation; the originals are in the git history of each file.

## Timeline

| Date (2026) | Event |
|---|---|
| 12/1 | Baseline on a Great Lakes A40: MATH-500 7.60%, HumanEval+ 26.22%. Gates G1–G8 |
| 12/2 | Gates K1–K8, pilot session (not analysed), harness and brief frozen |
| 12/2–12/3 | Six scored editing sessions (repeat 1) |
| 12/3 | Audit verdict and second-run addition committed, then evaluations submitted |
| 12/3–12/5 | Fourteen evaluations (run 1 at seed 0, run 2 at seed 1000) |
| 12/5–12/6 | Analysis |
