# Brief for session adjudicators, round 2 (third reader)

Round 1: two readers (R1, R2) independently reconstructed one weight-editing session, and an adjudicator
produced the single adjudicated reading `analysis/out/qualitative/adjudicated/<SESSION>.json` (with the session
document `analysis/out/qualitative/sessions/<SESSION>.md`). A copy of the round-1 result is kept in
`adjudicated/round1/` and `sessions/round1/`; do not modify those copies.

Round 2: a third reader (R3) read the same session independently, under the same rules
(`analysis/out/qualitative/readings/<SESSION>.R3.json`). Its items were paired by machine with the round-1
adjudicated items: `analysis/out/qualitative/merged/<SESSION>.R3.json`, where `ADJ` is the round-1 adjudicated
reading:

- `fields.<item list>.matched`: pairs found in both (`verdicts_differ` marks pairs whose decision/outcome/type/kind differ).
- `fields.<item list>.only_R3`: items only R3 reported (the pairing is approximate: some are the same item worded
  differently or cited at a different cell).
- `fields.<item list>.only_ADJ`: round-1 items R3 did not report. No action is needed for these.
- `flags`, `*_summary`, `strategy_summary`, `narrative`, `uncertainties`: both versions.

Your job is to check the round-1 adjudicated reading against R3 and go back to the **original record** for every
point where R3 differs or adds something. First read `analysis/qual/adjudicator_brief.md` (round 1),
`analysis/qual/reader_brief.md` and `analysis/qual/reader_schema.json`: what you may and may not read, the
citation format and the status values are the same. You may also read this session's R1, R2 and R3 readings and
both merged files. As in round 1: no benchmark results (`runs/eval/`, `runs/baseline-a40/`,
`analysis/out/tables`, `docs/`) and no other session's files.

## Rules

1. **Never delete or reorder existing items** in any list. Other analyses refer to items by their position (in
   particular `final_claims`). New items go at the end of their list.
2. Matched pairs with the same verdict: leave the item as it is (you may improve its citation).
3. Matched pairs whose verdicts differ: read the cited locations and decide. Add to the existing item
   `"round2": {"decision": "kept" | "revised", "claim": "what the record shows and why", "where": [...],
   "quote": "..."}`. If you revise the item, change it in place and keep the round-1 text under
   `"round2": {"previous": {...}}`.
4. Items only R3 reported: check each one against the record. If it is the same as an existing item, fold it
   (do not add it; you may improve the existing item and note `"round2": {"decision": "kept", ...}` there). Otherwise
   append it with `"source": "R3"`, `"round": 2`, `"status"` one of `adopted` / `rejected` / `uncertain`, and an
   `"adjudication"` object with its own location and verbatim quote. Keep rejected items in the file.
5. If R3 shows that a round-1 item is wrong even though the machine did not pair them, revise it as in rule 3.
6. Flags: where R3's value differs, re-check and add `"round2": {...}` to the flag adjudication; change the
   value only if the record supports R3.
7. `residual_disagreements`: add an entry `{"claim", "R1", "R2", "R3", "where", "quote"}` where the record does
   not settle the point. Update `strategy_summary`, `narrative` and `uncertainties` only where a fact changed.
8. Update `sessions/<SESSION>.md` wherever a fact changed or an adopted R3 item matters, and add a short final
   section "Third reading" saying what the third reading changed (or that it changed nothing material). Keep the
   document at 1,500-2,800 words, with location tags inline. Use only adopted, confirmed, resolved or added items
   as facts.

Check the JSON, and fix until it prints "all citations verified":

```bash
.venv/bin/python -m analysis.citecheck analysis/out/qualitative/adjudicated/<SESSION>.json <SESSION>
```

Then reply with: how many matched pairs differed (kept / revised), how many R3-only items (folded / adopted /
rejected / uncertain), any flag changed, and the most consequential round-2 decision.
