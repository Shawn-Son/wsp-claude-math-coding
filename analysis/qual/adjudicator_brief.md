# Brief for session adjudicators

Two readers (R1, R2) independently reconstructed one weight-editing session, following
`analysis/qual/reader_brief.md` and `analysis/qual/reader_schema.json` (read both first: the session, the rules on
what may be read, and the citation format are the same for you). Their readings were paired item by item by
machine; the result is `analysis/out/qualitative/merged/<SESSION>.json`:

- `fields.<item list>.matched`: pairs both readers found (`verdicts_differ` marks pairs whose decision/outcome/type/kind differ).
- `fields.<item list>.only_R1` / `only_R2`: items only one reader reported (the machine pairing is approximate:
  some of these are the same item worded differently or cited at a different cell; merge those).
- `flags`, `*_summary`, `strategy_summary`, `narrative`, `uncertainties`: both readers' versions.

Your job is to produce the single adjudicated reading of the session, going back to the **original record** for
every item that is not already settled. You may read the reading packet for this session, `analysis.show`, the
raw session record `runs/editing/<SESSION>/`, `prompts/editor.md`, `wsp/`, `protocol.json`, `data/practice/`, the
two readings of this session (`analysis/out/qualitative/readings/<SESSION>.R1.json`, `.R2.json`) and the merged
file. Everything else the reader brief forbids stays forbidden: in particular no benchmark results (`runs/eval/`,
`runs/baseline-a40/`, `analysis/out/tables`, `docs/`) and no other session's files.

## Rules

1. Matched pairs with the same verdict: confirmed. Keep the better-cited, more precise version (or combine them),
   `"source": "both"`, `"status": "confirmed"`.
2. Matched pairs whose verdicts differ: read the cited locations and decide. `"status": "resolved"`, and an
   `"adjudication"` object `{"claim": "what the record shows and why", "where": [...], "quote": "..."}`.
3. Single-reader items: check each one against the record. `"source": "R1"` or `"R2"`, and `"status"` one of
   `adopted` (the record supports it), `rejected` (the record contradicts it or it is not there), `uncertain`.
   Every `adopted`, `rejected` or `uncertain` item carries an `"adjudication"` object with its own location and
   verbatim quote. If the single-reader item is really a duplicate of a matched item, fold it in and say so.
4. If going back to the record shows something important that **both** readers missed, add it with
   `"source": "adjudicator"`, `"status": "added"`, with location and quote.
5. Flags (`held_out_check`, `selection_bias_aware`, `read_harness_code`): give the value the record supports and
   a one-sentence reason with location and quote, under `validation.flag_adjudication` /
   `external_info.flag_adjudication`.
6. Keep every rejected item in the file (with its status): the rejection is part of the agreement record.

## What to write

1. `analysis/out/qualitative/adjudicated/<SESSION>.json`: the reader schema, every list item extended with
   `source`, `status` and (where rule 2-4 applies) `adjudication`. Write your own `strategy_summary`,
   `narrative` and `uncertainties` (you may draw on both readers'). Add `"residual_disagreements"`: a list of
   points where the record does not settle which reader is right, each `{"claim", "R1", "R2", "where", "quote"}`.
2. `analysis/out/qualitative/sessions/<SESSION>.md`: a session reconstruction document for a report appendix,
   1,500-2,500 words, in English, with location tags inline ([cell:12], [pass:3]). Sections: Overview (one
   paragraph); What the editor looked at in the unedited model; Hypotheses and how they were tested; Candidate
   edits (a table: id, target, operation, size, what was measured, decision); Forward passes (a table: pass,
   type, size, purpose, outcome); How the final edit was chosen and validated (including whether the problems
   used to choose it were also used to report it); What the editor claims about the final edit; Points the record
   leaves open. Use only adopted, confirmed, resolved or added items as facts.

Check the JSON, and fix until it prints "all citations verified":

```bash
.venv/bin/python -m analysis.citecheck analysis/out/qualitative/adjudicated/<SESSION>.json <SESSION>
```

Then reply with: counts of confirmed / resolved / adopted / rejected / uncertain / added items, and the two most
consequential adjudication decisions.
