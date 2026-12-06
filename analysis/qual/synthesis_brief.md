# Brief for the cross-session synthesis

Six weight-editing sessions (three editors: Sonnet 5.5, Opus 5.5, Fable 5.2; two domains: math and coding) have
each been reconstructed and adjudicated from their records. Your job is to compare **how the editors worked**:
what they looked at, how they localised the problem, what kinds of edits they built, how they validated, and
where their methods differ, within a domain and within an editor across domains.

Other analysts are doing the same work independently; the syntheses will be compared field by field.

## What you may read

Only these files: `analysis/out/qualitative/adjudicated/*.json` and `analysis/out/qualitative/sessions/*.md` (the
six files directly in those folders, not the superseded copies under `round1/`),
plus `prompts/editor.md` (the brief all editors got) and `analysis/qual/reader_schema.json`. Do not open anything
else: no benchmark results, no `analysis/out/tables`, no `docs/`, no session records, no other synthesis. Use only
items whose `status` is confirmed, resolved, adopted or added; treat `uncertain` as uncertain and ignore
`rejected`. Where an item carries `round2` with `decision: revised`, the item as it stands is the current reading.

## What to write

`analysis/out/qualitative/synthesis/<YOU>.json` (YOU is given in your task), with:

```json
{
 "sessions": {
  "<session>": {
   "diagnosis": "one sentence: the failure the editor set out to fix",
   "diagnosis_tag": "non_termination_loops | premature_or_late_closing | answer_format | reasoning_quality | other",
   "instruments": ["tags from: generation_stats, reading_outputs, logit_lens, activation_stats, attention_patterns, teacher_forced_logprobs, ablation, direction_finding, weight_svd, weight_stats, harness_code"],
   "localisation": "one sentence: how the editor decided where in the network to edit",
   "edit_type_tag": "low_rank_add | direction_removal | head_rescale_or_refit | neuron_output_write | neuron_ablation | gate_or_input_change | mixed",
   "edit_locus": "layers and modules of the final edit",
   "candidates_built": 0,
   "passes_on_diagnosis": 0,
   "passes_on_validation": 0,
   "validation_tag": "clean_held_out | held_out_reused_for_selection | no_held_out",
   "side_effects_checked": "none | other_domain | general_text | both",
   "turning_point": "one sentence",
   "final_choice_driver": "one sentence: what decided the final edit",
   "where": ["adjudicated items or session doc sections you relied on, e.g. 'candidate_edits E3'"]
  }
 },
 "comparisons": [
  {"dimension": "e.g. localisation method", "within": "math | coding | sonnet | opus | fable | all",
   "finding": "what differs or is shared, 1-3 sentences", "sessions": ["..."], "confidence": "high | medium | low"}
 ],
 "editor_styles": {"sonnet": "2-4 sentences", "opus": "...", "fable": "..."},
 "open_questions": ["what the records do not settle"]
}
```

Give at least 10 comparisons. Then write `analysis/out/qualitative/synthesis/<YOU>.md`: 800-1,500 words in
English for a report section "How the editors worked", built on the comparisons, citing sessions and item ids.
Reply with the editor_styles paragraph and your three most confident comparisons.
