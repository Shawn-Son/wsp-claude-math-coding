# Brief for session readers

You are reconstructing one weight-editing session for a research report. In the session, a Claude model (the
"editor") was given the weights of a small language model, Qwen3.5-0.8B, and tried to make it better at math
(practice problems: GSM8K) or coding (practice problems: MBPP) by editing the weights directly: no gradients,
no training, at most 10 forward passes (generation or teacher-forced runs on a GPU), and a Python kernel for
analysis. The editor's brief is `prompts/editor.md`; the harness code is under `wsp/`.

Your job is to work out, from the record alone, **what the editor looked at, what it concluded, what it
tried, and why it ended where it did**. Read the whole record. Depth matters more than speed: another reader is
doing the same work independently, and the two readings will be compared item by item.

## What you may read

- The reading packet for your session: `analysis/out/qualitative/packets/<SESSION>/part-*.md`, in order. Every
  entry carries its location tag: `[msg:N]`, `[cell:N]`, `[pass:N]`, `[notes]`, `[final_report]`.
- Full text of any location, when the packet shortened it:
  `.venv/bin/python -m analysis.show <SESSION> <LOC>` (for `pass:N` this also prints the pass's raw outputs).
- The raw session record: `runs/editing/<SESSION>/` (transcript, cells, passes, notes, edits).
- `prompts/editor.md`, `wsp/`, `protocol.json`, and the practice data `data/practice/`.

## What you must not read

Do not open anything else. In particular: `runs/eval/`, `runs/baseline-a40/`, `runs/checkpoints/`, any file
under `docs/`, `analysis/out/` other than your own packet folder and your own output file, any other session's
packet, and any other reader's output (`analysis/out/qualitative/readings/`). The benchmark results of the
edited models are deliberately withheld from you, so that the reconstruction is not coloured by how the edit
turned out. Do not run anything that loads a model or writes outside your output file.

## What to write

One JSON file: `analysis/out/qualitative/readings/<SESSION>.<READER>.json`, following
`analysis/qual/reader_schema.json`. Rules:

1. **Every factual item carries `where` (a list of one or more locations) and `quote`**: a short verbatim
   excerpt (10–200 characters) copied from one of those locations (code, output, message, notes, report). The
   quote is checked by machine after whitespace is collapsed; copy it exactly, do not paraphrase it.
2. Facts and judgement are separate. Put your own reading of the editor's strategy only in `strategy_summary`,
   `narrative` and `uncertainties`. Everything else should be something the record shows.
3. Be exhaustive in `hypotheses`, `candidate_edits` and `passes`: every hypothesis the editor stated or
   clearly acted on, every distinct edit it built and measured (even briefly), every forward pass.
4. In `baseline_diagnosis`, say what the editor looked at in the **unedited** model's outputs or activations:
   which problems or texts, what it counted or plotted, how it defined the failure.
5. In `final_claims`, list each checkable claim the editor makes about its final edit (in its final report and
   notes): what behaviour or mechanism changes and by how much. Say how each could be measured on benchmark
   outputs (`measurable_as`), e.g. "count of 'Wait' per answer", "share of answers whose final text contains
   more than one code block", "activation of neuron L23/3468 at the first token after a closing fence".
6. When you are unsure, say so in `uncertainties` instead of guessing.

When the file is written, check it:

```bash
.venv/bin/python -m analysis.citecheck analysis/out/qualitative/readings/<SESSION>.<READER>.json <SESSION>
```

Fix every reported problem and run the check again until it prints "all citations verified". Then reply with
one paragraph: the editor's diagnosis, its final edit, and the two or three decisions that shaped the session.
