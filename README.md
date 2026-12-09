# Weight Editing Teaches a Small Model When to Stop, Not How to Think

**Three Claude models edit the weights of Qwen3.5-0.8B directly (no gradients, no training, ten forward
passes) to make it better at math and at coding. The math score rises up to sevenfold, and replicates. Almost
all of the gain comes from answers that now *finish*, not from better reasoning.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/hero-dark.svg">
  <img alt="Stacked bars of MATH-500 answer outcomes. The baseline is cut while thinking on 92% of answers and scores 7.6%. Sonnet 5.5 and Opus 5.5 edits score 33.9% and 34.3%, inside the 33.4–39.6% range of decoding-only stopping methods. Fable 5.2 scores 54.1%, above thinking-off at 48.6%, and 58.6% after a second round." src="results/figures/readme/hero-light.svg" width="100%">
</picture>

<sub>Every MATH-500 answer (500 problems × 3 samples, seed 0), split by how it ended. The shaded band between the two thin lines
is what changing only the decoding achieves on the same model and settings (Yang et al.); the dashed line
is turning thinking off.</sub>

### TL;DR

- **Large, replicated math gains.** MATH-500 accuracy rose from **7.6%** to **33.9%** (Sonnet 5.5),
  **34.3%** (Opus 5.5) and **54.1%** (Fable 5.2); a second evaluation under a different seed agreed
  within 2 points.
- **The gain is finishing, not reasoning.** The unedited model finishes only 7.5% of its answers, and
  every one of those is correct. The edits raised the share of finished answers to 35–68%; by an exact
  split, finishing contributed +26.7 to +54.2 points and accuracy among finished answers −1.1 to −8.2.
  Away from the points where the model decides to stop, the edited models' next-token distributions
  barely moved.
- **Different weights, same behaviour.** The three math edits touched different layers through
  different mechanisms, yet all three produce fewer "Wait" tokens and reasoning that closes.
- **Coding did not move.** On HumanEval+ the baseline already finishes 93% of answers; no edit
  replicated (+1.2 to +4.3 points, below what this design can detect).

---

## The puzzle

[Weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/) (WSP) lets a large
language model read and rewrite another model's weights without gradients. In the original study,
GPT-6 Astra changed 0.016% of Qwen3.5-0.8B's weights and raised its MATH-500 accuracy from 7.9% to 48.1%.

But this model fails in an unusual way. In our measurements, **92% of its MATH-500 answers were cut at
the 32,768-token limit while still reasoning**, 97% of them inside a loop that repeats the same text
verbatim, and **every answer it did finish was correct**. A higher score can therefore mean two very
different things:

| If the edit… | then WSP is… |
|---|---|
| made the model *reason better* | a tool that repairs reasoning |
| made the model *finish problems it could already solve* | an expensive stopping device |

Earlier work could not tell these apart: the original study and a Claude replication each used one
editor and ran each condition once, and changing only the decoding has since been reported to reach
similar scores. We asked four questions:

1. **Q1.** How large is the effect, and does it hold when measured again?
2. **Q2.** How does it differ between math and coding?
3. **Q3.** Is the gain better problem solving, or answers that now finish?
4. **Q4.** Where and how does each editor edit?

## What we did

```mermaid
flowchart LR
    E["Editor<br/>(Claude Code, max effort)"] -- "MCP tools" --> C["Controller"]
    C --> K["CPU kernel<br/>read and edit weights"]
    C --> G["GPU worker<br/>vLLM, 10 forward passes"]
    E -- finalize --> P["Edited checkpoint<br/>(SHA-256)"]
    P --> V["Evaluation<br/>vLLM, 2 seeds × 3 samples"]
    V --> S["Grading<br/>Math-Verify · EvalPlus"]
```

Three editors (**Claude Sonnet 5.5, Opus 5.5 and Fable 5.2**) each edited the unedited model once for
math and once for coding: six sessions under identical instructions. Fable then continued its own
checkpoints for a second round. Every checkpoint was evaluated twice, with seed 0 (run 1, primary) and
seed 1000 (run 2, replication), measuring the baseline in each run: **20 evaluations** in all (4 baseline,
12 round 1, 4 round 2).

| | |
|---|---|
| **Target model** | `Qwen/Qwen3.5-0.8B` (24 layers, bfloat16), thinking mode, at a pinned revision |
| **Editor tools** | `run_python` (isolated CPU kernel: read weights, save changed tensors), `forward_pass` (the only way to run the model: generate, or teacher-force texts and read per-token probabilities and activations), `status`, `finalize` |
| **Budget** | 10 forward passes per session (one pass = up to 256 generations or 1,024 teacher-forced texts per model), 7 hours or 400 turns |
| **Allowed edits** | Attention, MLP and layer-norm weights of decoder layers 0–23. The embedding (tied to the output layer), the final norm, rescaling a whole tensor and any training are forbidden (the first three are refused by the tools) |
| **Practice data** | Math: first 1,024 problems of the GSM8K training split. Coding: MBPP training split, minus 2 problems nearly identical to HumanEval+ (372 left). The editor never sees evaluation problems |
| **Evaluation** | MATH-500 (500 problems) graded with Math-Verify; HumanEval+ (164 problems) graded with EvalPlus in an isolated Docker container. One A40, vLLM 0.34.0, 3 samples per problem, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, up to 32,768 tokens |
| **Statistics** | Problem-level paired bootstrap (10,000 resamples), Holm correction within each domain, exact McNemar test on majority-vote correctness. An effect *replicates* when both runs' differences have the same sign and both intervals exclude zero. Fixed in [`docs/analysis-plan.md`](docs/analysis-plan.md) before the first editing session; later analyses are marked exploratory |

**Score decomposition.** Call an answer *finished* if generation stopped before the token limit. The score
splits as $S = f\,a + c$, where $f$ is the share of finished answers, $a$ their accuracy and $c$ the share
of cut answers graded correct. The change $\Delta S$ splits exactly (Shapley) into a finishing term
$\Delta f\,(a_0+a_1)/2$, an accuracy term $\Delta a\,(f_0+f_1)/2$ and $\Delta c$.

## Findings

### Q1–Q2: big in math and replicated; unresolvable in coding

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/forest-dark.svg">
  <img alt="Differences from the baseline with 95% intervals, two runs per editor. MATH-500: about +26 for Sonnet and Opus, +46 for Fable, both runs overlapping. HumanEval+: all within about 5 points of zero." src="results/figures/readme/forest-light.svg" width="100%">
</picture>

- In math all three edits replicated, with the two runs within 2 points of each other. Fable scored
  20.2 points [17.4, 23.0] above Sonnet, but with one session per cell we cannot separate the editor
  from chance between sessions.
- With the same budget of 10 passes, the original study raised 7.9% to 12.3%. Baselines, rules and
  sample counts differ, so the comparison is rough, but all three edits gained far more.
- In coding no edit replicated. Fable's run-1 gain (+4.3, Holm p = 0.045) became +0.6 in run 2. The
  minimum detectable effect is 4.7 to 6.0 points, and the baseline itself scored 26.2% and 29.9% under
  the two seeds. Read this as "effects of 1 to 4 points cannot be resolved by this design", not as "no
  effect".

### Q3: the gain is finishing

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/decomposition-dark.svg">
  <img alt="Split of each MATH-500 gain: finishing contributed +26.7, +27.8 and +54.2 points; accuracy among finished answers −1.1, −1.6 and −8.2; net +26.3, +26.7 and +46.5." src="results/figures/readme/decomposition-light.svg" width="100%">
</picture>

- **Almost all of the math gain came from finishing.** The share of finished answers rose from 7.5% to
  34.9% (Sonnet), 36.4% (Opus) and 68.3% (Fable), while their accuracy fell from 100% to 94.8%, 92.9%
  and 78.3%. "Wait" tokens per answer fell from 872 to 169, 239 and 0.009.
- **Nothing was lost.** No problem solved by majority vote became unsolved, and every newly solved problem
  (138, 141 and 244) was one the baseline had not finished. Gains appeared at every difficulty level;
  even at level 5, Fable raised 1.0% to 25.4%.
- **The split alone cannot rule out better reasoning**: every finished baseline answer was correct, so the
  accuracy term could only be zero or negative, and those answers were concentrated on easy problems. Two
  further checks address this.
- **How far stopping alone goes.** Changing only the decoding on the same model and settings gives 33.6%
  (stop on a detected loop), 33.4% (budget forcing) and 39.6% (a bias on the end-of-thinking token).
  Sonnet and Opus (about 34%) sit exactly in this range. Fable (54.1%) exceeds it and even exceeds thinking
  turned off (48.6%), so reasoning, once finished, does add to the score. The part beyond the range came
  from better stopping points: of the 1,323 times Fable closed its reasoning, 537 came right after
  rewriting a line it had already written at least twice, and 28% of those answers were correct (the
  baseline's accuracy on the same problems: 0.6%).

### The edits barely changed reasoning away from stopping points

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/kl-dark.svg">
  <img alt="Mean KL between original and edited next-token distributions on baseline texts, log scale: 0.007, 0.026 and 0.040 away from stopping points; 0.36, 0.11 and 8.02 right before Wait." src="results/figures/readme/kl-light.svg" width="100%">
</picture>

If an edit changed reasoning itself, the next-token distribution should differ where the model writes its
reasoning. We fed baseline outputs (40 problems per domain) unchanged to the original and the edited models
(teacher forcing). Away from the positions right before "Wait", line breaks, positions inside loops and
the 64 tokens before `</think>`, the mean KL was **0.007, 0.026 and 0.040**. Right before "Wait", Fable's
KL was **8.02**, where P(Wait) fell from 0.599 to 0.0008. This does not follow the path an edited model
takes when it generates on its own, and it used only the first 4,096 tokens and the final span of each
text.

### Q4: different weights, same behaviour

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/layers-dark.svg">
  <img alt="Map of edited tensors over decoder layers 0 to 23. Sonnet math: layer 23 MLP and attention. Opus math: attention in layers 15 and 19. Fable math: MLP down-projections in layers 9–13 and 16–22; round 2 adds layers 10 and 14. Coding edits: one or two neurons in layers 18, 22 or 23." src="results/figures/readme/layers-light.svg" width="100%">
</picture>

- **Where:** the three math edits differ in location and size (from 4.79M weights to 22K), and none
  touched the output side.
- **Same behaviour:** taking the correlation of per-problem scores between two measurements of the same
  model as the ceiling, the edited models agree with each other at 0.83 to 0.93 of that ceiling, more
  than with the baseline (0.50 to 0.75), while the cosine similarity of their edit directions is at most
  0.49, mostly orthogonal.
- **Different mechanisms:** Fable suppressed "Wait" and raised `</think>` directly; Opus left the
  probability of `</think>` almost unchanged (−0.0004) and delayed the onset of loops.
- **What vs how:** all three math sessions diagnosed a loop that never ends, and all three coding sessions
  a format failure in which an example block after the correct code was graded; no session targeted the
  quality of reasoning. The domain's failure decided *what* to fix; the editor decided *how*: Opus only
  subtracted existing contributions, while Sonnet and Fable wrote in new directions.

### A second round: +4.5 points, again through finishing

When Fable edited its own round-1 math checkpoint again, MATH-500 rose from **54.1% to 58.6%** (+4.5
points, 95% CI [2.2, 6.8], McNemar p = 0.029), and by 7.3 points [4.8, 9.9] in run 2, a replication. The
round-2 edit kept round 1 and added a small piece: four neurons that count the length of a repetition,
wired to `</think>`. Finished answers rose from 68% to 90%, answers cut while thinking nearly vanished
(12% to 0.2%), and accuracy among finished answers fell from 78% to 65% (finishing +15.6 points, accuracy
−10.7). In coding, round 2 brought no gain (run 1: −2.6 points [−6.1, 0.8]; run 2: −0.2).

<details>
<summary><b>Full results table</b> (Table I of the report)</summary>

Scores before and after editing (%). Run 1: seed 0; run 2: seed 1000. CIs from a problem-level paired
bootstrap; Holm correction within each domain.

| Benchmark | Editor | Baseline → edited (run 1) | Difference [95% CI] | Holm p | Run-2 difference | Replicated |
|---|---|---|---|---|---|---|
| MATH-500 | Sonnet 5.5 | 7.6 → 33.9 | +26.3 [23.3, 29.3] | <0.001 | +26.4 | yes |
| | Opus 5.5 | 7.6 → 34.3 | +26.7 [23.7, 29.8] | <0.001 | +28.7 | yes |
| | Fable 5.2 | 7.6 → 54.1 | +46.5 [42.9, 50.0] | <0.001 | +46.1 | yes |
| HumanEval+ | Sonnet 5.5 | 26.2 → 27.4 | +1.2 [−3.0, 5.3] | 0.59 | −0.4 | no |
| | Opus 5.5 | 26.2 → 28.5 | +2.2 [−1.6, 6.1] | 0.57 | +0.4 | no |
| | Fable 5.2 | 26.2 → 30.5 | +4.3 [0.8, 7.5] | 0.045 | +0.6 | no |

Round 2 (Fable 5.2, continuing its round-1 checkpoints):

| Benchmark | Round 1 → round 2 (run 1) | Difference [95% CI] | Run-2 difference | Replicated |
|---|---|---|---|---|
| MATH-500 | 54.1 → 58.6 | +4.5 [2.2, 6.8] | +7.3 [4.8, 9.9] | yes |
| HumanEval+ | 30.5 → 27.8 | −2.6 [−6.1, 0.8] | −0.2 | no |

Source: [`results/tables/T1_outcomes.md`](results/tables/T1_outcomes.md),
[`T20_rounds_outcomes.md`](results/tables/T20_rounds_outcomes.md).
</details>

<details>
<summary><b>Anatomy of the final edits</b> (Table II of the report)</summary>

| Session | Location | Weights changed | Structure |
|---|---|---|---|
| Sonnet, math | L23 MLP `down_proj`, attention `o_proj` | 4.79M (0.55%) | Low rank (2, 1) |
| Opus, math | `o_proj` of L15 heads 6, 7 and L19 head 0 | 786K (0.09%) | Heads removed |
| Fable, math | 22 `down_proj` columns, L9–13 and L16–22 | 22K (0.003%) | Rank 1 each |
| Sonnet, coding | Two L22 neurons (gate, up, down) | 6,142 | Rewired |
| Opus, coding | `down_proj` column of one L18 neuron | 1,023 | Direction removed |
| Fable, coding | Two L23 neurons (gate, up, down) | 6,141 | Rewired |

Of the editors' 22 mechanistic claims that teacher forcing can test, 20 were confirmed by the change in
target-token probability (17 if judged by the change in log-probability). Source:
[`T12_anatomy.md`](results/tables/T12_anatomy.md), [`T10_claims.md`](results/tables/T10_claims.md).
</details>

<details>
<summary><b>The edit that pushed finishing hardest also cost the most</b></summary>

Three LLM readers (Claude Opus, Sonnet and Fable), blind to the model, labelled a stratified sample of
finished wrong answers (Fleiss' κ = 0.64 for the early-closing flag). In **42.5% [34.0, 51.4]** of Fable's
wrong answers the reasoning closed early, and the interval does not overlap those of Opus (15.4% [7.2,
29.7]) or Sonnet (11.1% [3.9, 28.1]). About two-thirds of them, however, were closed on the way out of a
repetition loop. Rather than losing answers it could have gotten right, the edit closed answers that
would never have ended.
</details>

<details>
<summary><b>Coding was not a finishing problem</b></summary>

The coding baseline already finished 93% of its answers, and the edited models 92 to 93%. What changed
was format: answers with two or more code blocks fell from 5.2% to 0 to 1.5%, and after Opus's edit
answers starting with "Here" fell from 10.3% to 0%, but no change in score was detected.
</details>

<details>
<summary><b>Practice feedback can diverge from the benchmark</b></summary>

In round 1, 70–80% of the editors' practice gain in math carried over to the benchmark. In round 2 the
editor's own GSM8K measurements (−6.3 to +0.8 points) did not predict the gain, apparently because the
starting model was cut on only 8% of practice problems but on 32% of MATH-500. Source:
[`T15_practice_vs_benchmark.md`](results/tables/T15_practice_vs_benchmark.md),
[`T25_rounds_practice.md`](results/tables/T25_rounds_practice.md).
</details>

<details>
<summary><b>Round 2: did it lose anything round 1 had solved?</b></summary>

Only 32% of the answers that round 2 newly finished were correct, which pulls the average accuracy among
finished answers down, but nothing was lost on problems round 1 already solved. In an exploratory
cross-seed control that selects problems in one run and measures them in the other, accuracy on problems
round 1 solved in at least two of three samples rose by 6.4 points [3.4, 9.5] and 3.6 points [0.8, 6.4].
Whether this comes from fewer remaining cuts or from better reasoning cannot be told apart by this design.
Source: [`T27_rounds_cross_seed.md`](results/tables/T27_rounds_cross_seed.md).
</details>

## Compared with prior work

| Study | What it did | MATH-500 |
|---|---|---|
| [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/) (original) | GPT-6 Astra traced the loops to one direction written by the layer-15 and layer-19 MLPs and removed it from their output columns (0.016% of the weights). Gemma 3 270M, which rarely loops, did not improve | 7.9 → 12.3 (10 passes), 48.1 (50 passes) |
| [Kundu](https://arxiv.org/abs/2611.20953) | Claude Opus 5.5, every edit at the output: scaling the final norm raised the effective sampling temperature, and the logit of "Wait" was lowered | 6.7 → 51.4 (10 passes) |
| [XLRA](https://github.com/XLRA/weight-space-coding) | Applied the method to coding: a pooled MBPP+ and HumanEval+ score rose from 19.0% to 27.6% in its first 10-pass edit, mostly from ending loops; HumanEval+ was reported not to move | — |
| [Yang et al.](https://arxiv.org/abs/2611.38097) | Same model and sampling settings as here, decoding only: thinking off 48.6, loop stop 33.6, budget forcing 33.4. The original study's edit, evaluated under the same protocol, scored 51.7 | 7.6 → 33.4–48.6 |
| [Syed](https://arxiv.org/abs/2611.33133) | Added a gradient-trained edit to the original edit (52.1% in that study's reproduction) | 52.1 → 62.2 |
| [Ling et al.](https://arxiv.org/abs/2611.28833) | The 0.8B model edited itself over several rounds; typical runs made little further progress | 7.0 → as much as 32.2 |
| **This study** | Three Claude editors, 10 passes, internal weights only, two evaluation seeds | 7.6 → 33.9 / 34.3 / 54.1; 58.6 after round 2 |

Conditions differ (baseline measurement, pass budget, samples, allowed edits): compare gains, not levels.
The full table is [`results/tables/T16_prior_work.md`](results/tables/T16_prior_work.md).

## Limitations

1. With one editing session per cell, differences between editors cannot be separated from chance between
   sessions; the two evaluations repeat the measurement, not the editing.
2. The decoding baselines are external figures (four samples per problem), not re-measured here.
3. The coding experiment cannot detect effects of 1 to 4 points.
4. The math edits of Sonnet and Fable sit close to the out-of-scope "early closing regardless of the
   problem"; we kept them and report finishing and accuracy separately.
5. The editors knew the benchmark names (the kernel exposed the harness code, without evaluation
   problems) and could write practice problems in their format; the LLM readers belong to the same model
   family as the editors, and no human checked their labels.
6. There is one target model, whose failures are dominated by reasoning that does not end; our
   conclusions concern such models.

**Next:** whether editing raises accuracy for a model that does *not* loop. That would test whether WSP
can teach more than how to stop.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-analysis.txt
.venv/bin/python -m pytest tests/          # 88 tests run from a clone; 11 more need the undistributed data
.venv/bin/python -m analysis.readme_figs   # redraws the figures in this README from results/tables/
```

Baseline and checkpoint evaluation, editing sessions and the analysis pipeline are described step by
step in [`docs/running.md`](docs/running.md); the method as run, and how it differs from the original
study, in [`docs/method.md`](docs/method.md).

**What is and is not distributed.** Included: all harness and analysis code, the editor brief, the method
and pre-registration documents, every result table (CSV and Markdown) and figure, the tidy per-answer
tables without answer text (`results/data/`), and an independent re-implementation of the main tables.
Not included: the model's raw benchmark outputs, the editing-session records, the qualitative material
derived from them, the edit tensors and the edited checkpoints; without them the tables cannot be
regenerated from a clone ([`results/README.md`](results/README.md) gives the exact list).

## Repository layout

```
wsp/          harness: evaluation runner and grader, editor controller (MCP server),
              GPU worker, isolated Python kernel, launcher
analysis/     one module per analysis, plus the README figures (readme_figs.py)
scripts/      Slurm job scripts, evaluation queue, grading, gates, audit
tests/        unit tests for the harness, the analysis and this README
tools/        builds the second-round practice data
prompts/      the editor brief, as given to every editor
protocol.json model and dataset revisions, sampling settings, editor limits
docs/         method as run, pre-registered analysis plan, gate logs, session index
results/      summary, tables, figures, tidy per-answer data, independent re-implementation
```

Start with [`results/SUMMARY.md`](results/SUMMARY.md) for every number and the table or figure it
comes from, [`docs/README.md`](docs/README.md) for the documents in reading order, and
[`analysis/README.md`](analysis/README.md) for how each table is produced.
