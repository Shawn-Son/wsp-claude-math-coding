# Weight Editing Makes a Small Model Finish More Answers

**Three Claude models edit the weights of Qwen3.5-0.8B directly (no gradients, no training, ten forward
passes) to make it better at math and at coding. The math score rises up to sevenfold, and replicates; no
coding gain does. The edited models finish far more of their math answers. But about one in five of the answers
that the unedited model never finished had already stated the right result, and crediting those removes 16% to
40% of the gains. Whether the rest is better reasoning, this design cannot tell.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/hero-dark.svg">
  <img alt="Stacked bars of MATH-500 answer outcomes. The baseline is cut while thinking on 92% of answers and scores 7.6%. Sonnet 5.5 and Opus 5.5 edits score 33.9% and 34.3%, inside the 33.4–39.6% range of methods that stop the unedited model early. Fable 5.2 scores 54.1%, above thinking-off at 48.6% but not above the 55.4% of the unedited model when it is made to answer at the token limit, and 58.6% after a second round." src="results/figures/readme/hero-light.svg" width="100%">
</picture>

<sub>Every MATH-500 answer (500 problems × 3 samples, seed 0), split by how it ended. The lines are published scores of the
unedited model when only the decoding changes: stopping its reasoning early (shaded band) and turning thinking off
(Yang et al.), and making it answer at the token limit (Hong & Jang).</sub>

### TL;DR

- **Large, replicated math gains.** MATH-500 accuracy rose from **7.6%** to **33.9%** (Sonnet 5.5),
  **34.3%** (Opus 5.5) and **54.1%** (Fable 5.2); a second evaluation under a different seed agreed
  within 2 points.
- **More answers finish.** The unedited model finishes only 7.5% of its math answers, and every one of
  those is correct. The edits raised the share of finished answers to 35–68%. Accuracy among finished
  answers started at 100% and could only fall, so this alone cannot show whether reasoning improved.
- **Many cut answers had already stated the right result.** Before its loop, the unedited model had last
  stated the right answer in 18.8% (run 1) and 20.9% (run 2) of its cut answers. Crediting stated answers
  for every model alike lifts the unedited model from 7.6% to 24.9% and removes 16% to 40% of the gains.
- **Similar scores, different edits.** The three math edits touched different layers through different
  mechanisms. Nearly all of Opus's gain can be explained by answers now delivered or found by reasoning for
  longer. For Sonnet and Fable this holds for only 47% to 86% of the gain, depending on the measure; the rest
  comes from stating right answers sooner.
- **Changing only the decoding can score as high.** Others report 55.4% for the unedited model when it is made
  to answer at the token limit, so the scores alone give no reason to prefer these edits.
- **No coding gain replicated.** On HumanEval+ the baseline already finishes 93% of its answers. The one
  significant gain of run 1 (Fable, +4.3 points) shrank to +0.6 in run 2, and gains below about 5 points
  are hard to detect with this design.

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
| **Practice data** | Math: first 1,024 problems of the GSM8K training split. Coding: MBPP training split, minus 2 problems nearly identical to HumanEval+ (372 left). The editors were given no evaluation problems; one coding session wrote out twelve from memory (limitation 5) |
| **Evaluation** | MATH-500 (500 problems) graded with Math-Verify; HumanEval+ (164 problems) graded with EvalPlus in an isolated Docker container. One A40, vLLM 0.34.0, 3 samples per problem, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5, up to 32,768 tokens |
| **Statistics** | Problem-level paired bootstrap (10,000 resamples), Holm correction over the three edits of a domain, separately in each run, exact McNemar test on majority-vote correctness. An effect *replicates* when both runs' differences have the same sign and both intervals exclude zero. The tests were fixed in [`docs/analysis-plan.md`](docs/analysis-plan.md) before the first scored editing session; the second run and the replication rule were added on 12/3, after the six sessions and before any edited checkpoint was evaluated; later analyses are marked exploratory |

**Score decomposition.** Call an answer *finished* if generation stopped before the token limit. The score
splits as $S = f\,a + c$, where $f$ is the share of finished answers, $a$ their accuracy and $c$ the share
of cut answers graded correct. The change $\Delta S$ splits exactly (Shapley) into a finishing term
$\Delta f\,(a_0+a_1)/2$, an accuracy term $\Delta a\,(f_0+f_1)/2$ and $\Delta c$.

## Findings

### Q1–Q2: large and replicated in math, open in coding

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
  minimum detectable effect is 4.5 to 6.3 points, and the baseline itself scored 26.2% and 29.9% under
  the two seeds. Read this as "smaller effects are hard to detect with this design", not as "no effect".

### Q3: more answers finish

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/decomposition-dark.svg">
  <img alt="Split of each MATH-500 gain: finishing contributed +26.7, +27.8 and +54.2 points; accuracy among finished answers −1.1, −1.6 and −8.2; net +26.3, +26.7 and +46.5." src="results/figures/readme/decomposition-light.svg" width="100%">
</picture>

- **In this split, almost all of the math gain falls on finishing.** The share of finished answers rose
  from 7.5% to 34.9% (Sonnet), 36.4% (Opus) and 68.3% (Fable), while their accuracy fell from 100% to
  94.8%, 92.9% and 78.3%. "Wait" tokens per answer fell from 872 to 169, 239 and 0.009.
- **No solved problem turned into a wrong answer.** Of the problems the baseline solved by majority vote
  (30 in run 1, 28 in run 2), none became a wrong answer after any edit; 3 (Sonnet, run 1) and 2 (Opus,
  both runs) were cut at the token limit instead, and Fable lost none. The edits newly solved 138, 141
  and 244 problems in run 1. Gains appeared at every difficulty level; even at level 5, Fable raised
  1.0% to 25.4%.
- **The split cannot rule out better reasoning**: every finished baseline answer was correct, so the
  accuracy term could only be zero or negative, and those answers were concentrated on easy problems. The
  next section therefore reads the answers that were cut.
- **How far changing only the decoding goes.** Without any edit, the same model reaches 33.6% (stop on a
  detected loop), 33.4% (budget forcing) and 39.6% (a bias on the end-of-thinking token), and 48.6% with
  thinking turned off under other sampling settings ([Yang et al.](https://arxiv.org/abs/2611.38097)). It
  reaches 55.4% when it runs to the token limit and is then made to close its thinking and answer
  ([Hong & Jang](https://arxiv.org/abs/2612.19633)). Sonnet and Opus (33.1% to 35.4%) are at the lower end of
  these figures, and Fable's first edit (54.1% and 52.9%) does not exceed the highest one; only its second edit
  does (58.6% and 60.2%). The scores therefore give no reason to prefer these edits to a change of decoding. The
  figures are external and were not re-run here, and the edited models might also score higher if they were made
  to answer.
- **Finishing more has a price.** After Fable's edit, 22% of the finished answers are wrong, and 20% of all
  answers close their reasoning but are then cut while writing the final answer. Of the 1,323 answers in which
  Fable's model closed its reasoning in run 1, 550 did so right after a line that they already contained at
  least twice; 29% of these were correct, against 85% of the others.

### Q3, continued: what the cut answers had already said

This analysis was added on December 22, after all results were known, and is exploratory. For every answer cut
while thinking we took the text before the loop and graded the last answer that the model *states* there: the
content of a `\boxed{}`, or what follows "the answer is" and the like. The rule was written after reading run-1
outputs of the unedited model only and then applied to all models and to run 2 without a change.

- **The right answer was often there.** The last stated answer was right in 18.8% (run 1) and 20.9% (run 2) of
  the unedited model's cut answers. Graded against the reference answer of another problem, it was right in
  0.3% and 0.4%. Counting only boxes finds 1.9%, because this model rarely writes a box while it thinks.
- **Crediting these answers shrinks the gains, but they do not disappear.** The *credited* score below counts a
  cut answer as right if its last stated answer is right, for every model alike.
- **Each gain then splits into three parts.** For this we pair the answers of the two models to the same problem
  and stop both at the length of the shorter one, loops left out. *Finishing*: right answers that were stated
  before and are now delivered. *Longer*: what the edited model gains beyond that length, less what the unedited
  model gains there. *Sooner*: the lead of the edited model at that length.

| MATH-500, run 1 / run 2 | Unedited | Sonnet 5.5 | Opus 5.5 | Fable 5.2 |
|---|---|---|---|---|
| Score as measured (%) | 7.6 / 6.7 | 33.9 / 33.1 | 34.3 / 35.4 | 54.1 / 52.9 |
| Credited score (%) | 24.9 / 26.2 | 42.6 / 42.1 | 47.4 / 47.5 | 55.6 / 54.3 |
| Gain (points) | | 26.3 / 26.4 | 26.7 / 28.7 | 46.5 / 46.1 |
| – finishing | | 8.6 / 10.5 | 4.3 / 7.3 | 15.8 / 18.0 |
| – longer | | 4.2 / 3.1 | 20.3 / 18.8 | 6.2 / 4.8 |
| – sooner | | 13.5 / 12.8 | 2.2 / 2.6 | 24.5 / 23.3 |

- **The edits got there in different ways.** Opus's model mostly goes on reasoning where the unedited model
  would have started to loop. Sonnet's and Fable's models also state right answers in fewer words: sooner makes up
  48% to 53% of their gains. Finishing and longer together are what removing the loop *could* explain: nearly all
  of Opus's gain, but only 47% to 86% of the other two, depending on the measure.
- **The split depends on how lengths are matched.** An earlier version of this table stopped only the edited model,
  which puts it at a disadvantage: the unedited model against itself then gets −3.6 and −4.5 points of sooner
  instead of 0. Measured that way, sooner makes up 26% to 33% of Sonnet's and Fable's gains.
  [`length_split.csv`](results/gains/length_split.csv) has both versions.
- **Sooner need not mean better.** Part of the lead is that the edited models settle sooner on results that the
  unedited model writes down as well. What is left may be better reasoning, less second-guessing or earlier
  commitment to an answer; we cannot tell which.

Code: [`analysis/gains/`](analysis/gains/); tables and their columns: [`results/gains/`](results/gains/README.md).

### On fixed text, the edits act most right before "Wait", but not only there

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/kl-dark.svg">
  <img alt="Mean KL between original and edited next-token distributions on baseline texts, log scale: 0.007, 0.026 and 0.040 away from stopping points; 0.36, 0.11 and 8.02 right before Wait." src="results/figures/readme/kl-light.svg" width="100%">
</picture>

If an edit changed reasoning itself, the next-token distribution should differ where the model writes its
reasoning. We fed baseline outputs (40 problems per domain) unchanged to the original and the edited models
(teacher forcing). Away from the positions right before "Wait", line breaks, positions inside loops and
the 64 tokens before `</think>`, the mean KL was **0.007, 0.026 and 0.040**. Right before "Wait", Fable's
KL was **8.02**, where P(Wait) fell from 0.599 to 0.0008. The three edits differ: for Fable the positions
set aside carry 87% of the total divergence, while 57% of Sonnet's and 73% of Opus's divergence is spread
thinly over the remaining positions. Even so, Fable's change at the remaining positions is the largest of the
three, so none of the edits can be said to leave the reasoning alone. This check does not follow the path an
edited model takes when it generates on its own, and it used only the first 4,096 tokens and the final span of
each text.

### Q4: different weights, similar scores, different texts

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/readme/layers-dark.svg">
  <img alt="Map of edited tensors over decoder layers 0 to 23. Sonnet math: layer 23 MLP and attention. Opus math: attention in layers 15 and 19. Fable math: MLP down-projections in layers 9–13 and 16–22; round 2 adds layers 10 and 14. Coding edits: one or two neurons in layers 18, 22 or 23." src="results/figures/readme/layers-light.svg" width="100%">
</picture>

- **Where:** the three math edits differ in location and size (from 4.79M weights to 22K). None changed
  the final norm or the embedding, which the rules forbade, but two act close to the output: Sonnet's
  edit is a low-rank write in the last decoder layer, and Fable's raises the probability of `</think>`
  directly.
- **Similar scores, problem by problem:** taking the correlation of per-problem scores between two
  measurements of the same model as the ceiling, the edited models agree with each other at 0.83 to 0.93 of
  that ceiling, more than with the baseline (0.50 to 0.75), while the cosine similarity of their edit
  directions is at most 0.49, mostly orthogonal.
- **Different texts:** outside its loops the unedited model writes "Wait" about 22 times per 1,000 words;
  Sonnet's model writes it 6 times, Opus's 17 times and Fable's almost never. Without the loops the thinking
  has 3,325 words on average in run 1, against 3,974 (Sonnet), 8,259 (Opus) and 3,872 (Fable) after the edits.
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
−10.7). Counting a problem as solved when at least two of its three answers are right, it newly solved 44
and lost 25 in run 1 (65 and 17 in run 2). In coding, round 2 brought no gain (run 1: −2.6 points
[−6.1, 0.8]; run 2: −0.2).

<details>
<summary><b>Full results table</b> (Table I of the report)</summary>

Scores before and after editing (%). Run 1: seed 0; run 2: seed 1000. CIs from a problem-level paired
bootstrap; Holm correction over the three edits of a domain, separately in each run.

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
<summary><b>Early closing among the wrong answers</b></summary>

Three LLM readers (Claude Opus, Sonnet and Fable), blind to the model, labelled a stratified sample of
finished wrong answers (Fleiss' κ = 0.64 for the early-closing flag). In **42.5% [34.0, 51.4]** of Fable's
wrong answers the reasoning closed early by the adjudicated label, against 15.4% [7.2, 29.7] for Opus and
11.1% [3.9, 28.1] for Sonnet; taken one at a time, the three readers gave 35% to 44% for Fable and 10% to
19% for the other two, with overlapping intervals. About two-thirds of Fable's early closings (35 of 51)
followed a repetition; for these a cut at the token limit is a likely alternative outcome, which was not
verified problem by problem.
</details>

<details>
<summary><b>Coding was not a finishing problem</b></summary>

The coding baseline already finished 93% of its answers, and the edited models 92 to 93%. What changed
was format: answers with two or more code blocks fell from 5.2% to 0 to 1.5%, and after Opus's edit
answers starting with "Here" fell from 10.3% to 0%, but no change in score was detected.
</details>

<details>
<summary><b>Practice feedback can diverge from the benchmark</b></summary>

In round 1, 71–81% of the editors' practice gain in math carried over to the benchmark (the practice figures
of Sonnet and Fable come from problems also used to choose between candidate edits). In round 2 the
editor's own GSM8K measurements (−6.3 to +0.8 points) did not predict the gain, apparently because the
starting model was cut on only 8% of practice problems but on 32% of MATH-500. Source:
[`T15_practice_vs_benchmark.md`](results/tables/T15_practice_vs_benchmark.md),
[`T25_rounds_practice.md`](results/tables/T25_rounds_practice.md).
</details>

<details>
<summary><b>Round 2: did it lose anything round 1 had solved?</b></summary>

Only 32% of the answers that round 2 newly finished were correct, which pulls the average accuracy among
finished answers down. Round 2 also lost problems that round 1 had solved: by majority vote it gained 44
and lost 25 problems in run 1 (65 and 17 in run 2), and 110 of the 811 answers that were correct after
round 1 no longer were. Part of such a loss is a selection effect, because a problem chosen for being
solved can only stay solved or be lost. In an exploratory cross-seed control that selects problems in one
run and measures them in the other, accuracy on problems round 1 solved in at least two of three samples
rose by 6.4 points [3.4, 9.5] and 3.6 points [0.8, 6.4], so there was no net loss on such problems.
Whether this comes from fewer remaining cuts or from better reasoning cannot be told apart by this design.
Source: [`T27_rounds_cross_seed.md`](results/tables/T27_rounds_cross_seed.md).
</details>

## Compared with prior work

| Study | What it did | MATH-500 |
|---|---|---|
| [Takehi et al.](https://rikiyat.github.io/blog/weight-space-programming/) (original) | Three separate runs. With 50 passes, GPT-6 Astra traced the loops to one direction written by the layer-15 and layer-19 MLPs and removed it from their output columns (0.016% of the weights); the runs with 10 and 25 passes made other edits. Gemma 3 270M, which rarely loops, did not improve | 7.9 → 12.3 (10 passes), 14.1 (25 passes), 48.1 (50 passes) |
| [Kundu](https://arxiv.org/abs/2611.20953) | Claude Opus 5.5, every edit at the output: scaling the final norm raised the effective sampling temperature, and the logit of "Wait" was lowered | 6.7 → 51.4 (10 passes) |
| [XLRA](https://github.com/XLRA/weight-space-coding) | Applied the method to coding: a pooled MBPP+ and HumanEval+ score rose from 19.0% to 27.6% in its first 10-pass edit, mostly from ending loops; HumanEval+ was reported not to move | — |
| [Yang et al.](https://arxiv.org/abs/2611.38097) | Same model, decoding only: loop stop 33.6, budget forcing 33.4 and end-of-thinking bias 39.6 with the sampling settings used here, thinking off 48.6 with others. The original study's edit scored 51.7 there | 7.6 → 33.4–48.6 |
| [Hong & Jang](https://arxiv.org/abs/2612.19633) | Same model and sampling settings as here, decoding only: answers that reach the token limit are made to close their thinking and answer. The original study's edit scored 49.6 without this step | 8.6 → 55.4 |
| [Syed](https://arxiv.org/abs/2611.33133) | Added a gradient-trained edit to the original edit (52.1% in that study's reproduction) | 52.1 → 62.2 |
| [Ling et al.](https://arxiv.org/abs/2611.28833) | The 0.8B model edited itself over several rounds; typical runs made little further progress | 7.0 → as much as 32.2 |
| **This study** | Three Claude editors, 10 passes, internal weights only, two evaluation seeds | 7.6 → 33.9 / 34.3 / 54.1; 58.6 after round 2 |

Conditions differ (baseline measurement, pass budget, samples, allowed edits): compare gains, not levels.
The full table, made before Hong & Jang appeared, is [`results/tables/T16_prior_work.md`](results/tables/T16_prior_work.md).

## Limitations

1. With one editing session per cell, differences between editors cannot be separated from chance between
   sessions; the two evaluations repeat the measurement, not the editing.
2. The decoding baselines are external figures (four samples per problem), not re-measured here. One
   of them (55.4%) is as high as the best of the three first edits, and we do not know how much the edited models
   would gain from the same step.
3. The coding experiment has little power to detect gains below about 5 points.
4. The math edits of Sonnet and Fable sit close to the out-of-scope "early closing regardless of the
   problem"; we kept them and report finishing and accuracy separately.
5. The kernel exposed the harness code (without evaluation problems). Four of the six sessions read it, learned
   the name of the benchmark and wrote practice problems in its format. Sonnet's coding session wrote out
   twelve HumanEval problems from memory and ran both models on them after its edit was final; without these
   problems its run-1 gain is +0.2 points [−4.2, 4.6] instead of +1.2.
6. The stated answers and the split into finishing, longer and sooner are exploratory. The rule misses
   answers put in other words, it can count a conditional or negated statement as an answer, and its output
   was not validated by hand. The LLM readers belong to the same model family as the editors, and no human
   checked their labels.
7. There is one target model, whose failures are dominated by reasoning that does not end; our
   conclusions concern such models. [Ding et al.](https://arxiv.org/abs/2612.25872) have since edited models
   with thinking turned off and conclude that WSP repairs format and termination.

## Reproduce

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt -r requirements-analysis.txt
.venv/bin/python -m pytest tests/          # 125 tests run from a clone; 11 more need the undistributed data
.venv/bin/python -m analysis.readme_figs   # redraws the figures in this README from results/tables/
.venv/bin/python -m analysis.gains --tables   # recomputes the credited scores and the split from results/gains/
```

Baseline and checkpoint evaluation, editing sessions and the analysis pipeline are described step by
step in [`docs/running.md`](docs/running.md); the method as run, and how it differs from the original
study, in [`docs/method.md`](docs/method.md).

**What is and is not distributed.** Included: all harness and analysis code, the editor brief, the method
description and the dated analysis plan, every result table (CSV and Markdown) and figure, the tidy per-answer
tables without answer text (`results/data/`, `results/gains/`), and an independent re-implementation of the
main tables. Not included: the model's raw benchmark outputs, the editing-session records, the qualitative
material derived from them, the edit tensors and the edited checkpoints; without them most tables cannot be
regenerated from a clone ([`results/README.md`](results/README.md) gives the exact list).

## Repository layout

```
wsp/          harness: evaluation runner and grader, editor controller (MCP server),
              GPU worker, isolated Python kernel, launcher
analysis/     one module per analysis, plus the README figures (readme_figs.py);
              gains/ reads the cut answers and splits the gains
scripts/      Slurm job scripts, evaluation queue, grading, gates, audit
tests/        unit tests for the harness, the analysis and this README
tools/        builds the second-round practice data
prompts/      the editor brief, as given to every editor
protocol.json model and dataset revisions, sampling settings, editor limits
docs/         method as run, dated analysis plan, gate logs, session index
results/      summary, tables, figures, tidy per-answer data, independent re-implementation
```

Start with [`results/SUMMARY.md`](results/SUMMARY.md) for every number and the table or figure it
comes from, [`docs/README.md`](docs/README.md) for the documents in reading order, and
[`analysis/README.md`](analysis/README.md) for how each table is produced.
