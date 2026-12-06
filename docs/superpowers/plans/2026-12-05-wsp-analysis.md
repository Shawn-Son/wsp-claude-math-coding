# WSP 분석 구현 계획

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 설계 문서의 분석 모듈 A–I를 `analysis/` 패키지와 에이전트 판독으로 구현하고, 보고서용 표·그림·정성 문서를 `analysis/out/`에 만든다.

**Architecture:** 원자료(`runs/`)를 0단계에서 정리된 표로 만들고, 모듈별 스크립트가 표·그림을 쓴다. 정성 분석은 스크립트가 만든 판독 꾸러미를 하위 에이전트들이 독립으로 읽고, 인용 검증 스크립트와 조정을 거친다. `python -m analysis.run_all`이 스크립트 부분 전체를 다시 만든다.

**Tech Stack:** Python 3.11 (`.venv`), numpy, pandas, scipy, matplotlib, torch 2.15 (MPS), transformers 5.24, safetensors. 테스트는 pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-wsp-analysis-design.md`

## Global Constraints

- 1차 결과는 Run 1(seed 0). Run 2(seed 1000)는 재현, 6샘플 합산은 보조.
- bootstrap: 문제 단위 paired, 10,000회, `numpy.random.default_rng(0)`, 95% 백분위 구간, 양측 p. Holm은 도메인 안 편집자 3개에 적용.
- 끝냄 = `finish_reason == "stop"`, 잘림 = `"length"`. 채점 상태로 정하지 않는다.
- 무작위 표본은 모두 seed 0으로 뽑는다.
- 판독자는 평가 결과와 `docs/editing-sessions-2026-12-03.md`를 보지 않는다. 오답 판독자는 모델 이름을 모른다.
- 정성 주장마다 위치(`cell:N`, `pass:N`, `msg:N`, 문제 id)가 필요하고, 인용 검증을 통과해야 확정본에 들어간다.
- `[탐색]` 항목은 실행 전에 `docs/analysis-plan.md`에 기록하고 커밋한다.
- `runs/`, 풀이 원문, 체크포인트는 커밋하지 않는다. `analysis/out/`은 커밋한다.
- Great Lakes 쪽 checkout(`~/wsp-greatlakes`)은 동기화하지 않는다(`gl-sync.sh` 금지).

## Review Focus

- 반복 2 세션처럼 평가 폴더가 한 회차만 있거나 없는 세션: 표에 "실행 안 됨"으로 나오고 다른 계산은 계속된다 → Task 2 테스트.
- 잘렸는데 채점기가 정답으로 본 샘플(기준선 1개, Fable 8개): B1 분해의 세 번째 항에 들어가고 합이 정확도와 같다 → Task 5 테스트.
- 판독 JSON의 인용문에 공백·줄바꿈 차이가 있는 경우: 공백 정규화 후 비교, 없으면 실패 → Task 8 테스트.
- 코딩 출력에 코드 펜스가 없거나 여러 개인 경우: 코드 블록 수 0과 2 이상을 정확히 센다 → Task 3 테스트.
- 32,768토큰 루프 텍스트(수만 자)에서 루프 탐지가 느리지 않다: 6만 자 입력이 0.5초 안에 끝난다 → Task 3 테스트.

---

### Task 1: 뼈대, 설정, 탐색 항목 등록

**Files:**
- Create: `analysis/__init__.py`, `analysis/config.py`, `requirements-analysis.txt`, `tests/test_analysis_config.py`
- Modify: `docs/analysis-plan.md` (끝에 "Addition of 2026-12-05" 절), `.gitignore`(변경 없음 확인)

**Interfaces:**
- Produces: `config.ROOT: Path`, `config.OUT: Path` (= `analysis/out`), `config.SESSIONS: list[Session]`, `Session(name, editor, domain, repeat, eval: dict[str, Path|None])` (키 `"s0"`, `"s1000"`), `config.BASELINES: dict[(domain, run), Path]`, `config.base_model_dir() -> Path`, `config.load_sessions(path: Path|None) -> list[Session]` (기본은 `analysis/sessions.json`).

- [ ] Step 1: `requirements-analysis.txt`에 scipy, matplotlib, pytest를 적고 `.venv/bin/pip install -r requirements-analysis.txt`.
- [ ] Step 2: 테스트 `test_sessions_complete`: 기본 목록이 6개 세션, 각 세션의 `eval["s0"]`, `eval["s1000"]` 폴더에 `grades/summary.json`이 있다. `test_missing_eval_is_none`: 임시 JSON에 평가 폴더를 비운 세션이 `None`으로 읽힌다.
- [ ] Step 3: `analysis/sessions.json`(6줄)과 `config.py`를 구현하고 테스트 통과.
- [ ] Step 4: `docs/analysis-plan.md`에 설계 문서의 [탐색] 항목(A5, B4 루프, B5, B6 판독, B7, B8, C, D3, D4 잔차 공간 비교, G2, G3, H)을 "결과를 본 뒤 2026-12-05에 정함, 탐색적"으로 추가한다.
- [ ] Step 5: 커밋.

### Task 2: 0단계 정리와 무결성 검사

**Files:**
- Create: `analysis/load.py`, `analysis/integrity.py`, `tests/test_analysis_load.py`

**Interfaces:**
- Produces: `load.samples() -> DataFrame` 열: `domain, run, model, session, problem, sample, status, correct(bool), finished(bool), tokens, think_end(int|-1), final_chars, level, subject`. `model`은 `baseline|sonnet|opus|fable`. `load.problems() -> DataFrame`: `domain, run, model, problem, score(0–1), majority(bool), level, subject`. `load.outputs(domain, run, model) -> dict[problem, list[sample dict]]`(원문, 필요할 때만 읽음). `load.passes(session) -> DataFrame`, `load.cells(session) -> DataFrame`. `integrity.run_all() -> list[str]` (실패 메시지, 비면 통과). 결과는 `analysis/out/data/{samples,problems}.csv`.

- [ ] Step 1: 테스트 `test_counts_match_summaries`: 모든 (도메인, 회차, 모델)의 정답 수가 `summary.json`의 `correct`와 같다(예: math s0 fable 811, coding s1000 baseline 147). `test_integrity_passes`: `integrity.run_all() == []`.
- [ ] Step 2: 구현. 검사 항목은 설계 3.3절 1–6. 체크포인트 SHA는 `runs/checkpoints/checkpoint-sha256.txt`와 대조하고, 재구성 검사는 바뀐 텐서만 원본+`gl-work/edits`와 체크포인트에서 읽어 `torch.equal`.
- [ ] Step 3: 테스트 통과, 커밋.

### Task 3: 통계와 텍스트 지표 라이브러리

**Files:**
- Create: `analysis/stats.py`, `analysis/text.py`, `tests/test_analysis_stats.py`, `tests/test_analysis_text.py`

**Interfaces:**
- Produces:
  - `stats.paired_bootstrap(diff: np.ndarray, reps=10000, seed=0) -> dict(mean, lo, hi, p)`. p = 2·min(P(boot≤0), P(boot≥0)), 하한 1/reps.
  - `stats.holm(p: list[float]) -> list[float]`
  - `stats.mcnemar_exact(b: int, c: int) -> float`
  - `stats.mde(diff: np.ndarray, alpha=0.05, power=0.8) -> float` (정규 근사, `(z_{1-α/2}+z_{power})·sd/√n`)
  - `text.loop(text: str) -> dict(is_loop, period_chars, onset_char, repeats)`: 끝부분에서 같은 구간이 3번 이상 글자 그대로 반복되면 루프. 주기 10–2,000자를 접미사 비교로 찾는다.
  - `text.distinct4(text, last_words=2000) -> float`
  - `text.markers(text) -> dict[str, int]`: `wait, alternatively, let_me_check, hmm, but_wait`(대소문자 무시, 단어 경계)
  - `text.code_features(final: str) -> dict(blocks, starts_with_fence, starts_with_here, prose_chars)`

- [ ] Step 1: 테스트. bootstrap: 같은 입력과 seed면 같은 값, 전부 0인 차이는 구간 [0,0]. holm: `[0.01, 0.04, 0.03] → [0.03, 0.06, 0.06]`. mcnemar: `(0, 10) → 0.001953125`. loop: `"intro " + "abc def\n"*50`은 루프(주기 8), 무작위 6만 자는 루프 아님이고 0.5초 안에 끝남. code_features: 펜스 0개, 2개, "Here is"로 시작하는 경우.
- [ ] Step 2: 구현, 테스트 통과, 커밋.

### Task 4: A 결과 모듈

**Files:**
- Create: `analysis/outcomes.py`, `analysis/figs.py`(공통 그림 스타일), `tests/test_analysis_outcomes.py`

**Interfaces:**
- Consumes: `load.problems()`, `stats.*`
- Produces: `outcomes.run() -> None`. 쓰는 파일: `tables/T1_outcomes.{csv,md}`, `T2_measurement.{csv,md}`, `T3_editor_pairs.{csv,md}`, `figures/F1_runs_scatter.pdf`, `F2_math_by_level.pdf`.

- [ ] Step 1: 테스트 `test_t1_run1_points`: T1의 Run 1 차이가 math sonnet +26.27, opus +26.73, fable +46.47, coding sonnet +1.22, opus +2.24, fable +4.27 (%p, 소수 둘째 자리). `test_missing_run_marked`: 평가가 없는 세션은 T1에 "not run".
- [ ] Step 2: 구현. T1 열: domain, editor, run(1, 2, pooled), score, baseline, diff, lo, hi, p, p_holm, mcnemar_p, replicated. T2: 회차 간 점수 차, Pearson, 샘플 간 SD, MDE. A6은 레벨·과목별 차이와 구간. A7은 쌍별 차이(편집자 간)와 구간, 세션이 2개인 칸에서만 사전 등록 규칙 판정 열을 채운다.
- [ ] Step 3: 테스트 통과, 커밋.

### Task 5: B 풀이 변화 모듈 (스크립트 부분)

**Files:**
- Create: `analysis/process.py`, `analysis/sampling.py`, `tests/test_analysis_process.py`

**Interfaces:**
- Consumes: `load.samples()`, `load.outputs()`, `text.*`
- Produces: `process.features() -> DataFrame`(샘플별 loop, distinct4, markers, code features; `out/data/features.csv`에 캐시), `process.run()`: `T4_completion`, `T5_transitions`, `T6_loops`, `T7_markers`, `F3_decomposition`, `F4_lengths`, `F5_loops`. `sampling.error_samples() -> list[dict]`(B6·B7 표본, 익명 id `E0001…`, 열쇠는 `out/qualitative/errors/key.json`), `sampling.examples() -> list[dict]`(B8, 범주×편집자×3).

- [ ] Step 1: 테스트 `test_decomposition_sums`: 모든 (도메인, 회차, 모델)에서 `finished_share*acc_finished + cut_correct_share == accuracy`(1e-12). `test_error_sample_only_finished_wrong`: 표본의 모든 항목이 `finished and status=="wrong"`(수학) 또는 `finished and not correct`(코딩). `test_fable_sample_size`: Fable 수학 120개, 나머지는 min(60, 전체).
- [ ] Step 2: 구현. B1 분해의 두 항(끝맺음 몫, 정답률 몫)은 두 순서의 평균(Shapley). B2는 다수결과 샘플 단위. 예시 발췌는 시작 1,500자, 루프 또는 `</think>` 앞 1,500자, 끝 1,000자.
- [ ] Step 3: 테스트 통과, 커밋.

### Task 6: D 편집 해부와 희소 delta

**Files:**
- Create: `analysis/anatomy.py`, `tests/test_analysis_anatomy.py`

**Interfaces:**
- Consumes: `config.base_model_dir()`, 세션의 `gl-work/edits/*.safetensors`, `checkpoint.json`
- Produces: `anatomy.deltas(session) -> dict[tensor, torch.Tensor]`, `anatomy.effective_rank(m, energy=0.99) -> int`, `anatomy.run()`: `T12_anatomy`, `T13_logit_lens`, `F7_direction_cosine`, 희소 delta `out/edits/<session>.safetensors`(바뀐 행·열 번호와 값).

- [ ] Step 1: 테스트 `test_effective_rank_known`: rank 3 행렬 → 3. `test_sparse_roundtrip`: 원본 + 희소 delta로 다시 만든 텐서가 `gl-work/edits` 텐서와 같다(6개 세션 전부). `test_reported_units`: Opus 수학의 바뀐 o_proj 열 구간이 L15 헤드 6·7, L19 헤드 0과 같다(헤드 차원은 config에서 읽음).
- [ ] Step 2: 구현. 출력 방향은 Δ의 첫 왼쪽 특이벡터(잔차 차원). logit lens는 `final_norm` 가중치를 곱한 뒤 `lm_head`(tied면 embed)로 투영해 양·음 상위 20 토큰. cosine 행렬은 6개 세션의 모든 변화(텐서별 첫 특이벡터, 상대 크기 0.5% 미만은 제외) 사이에서 부호 무시 절댓값.
- [ ] Step 3: 테스트 통과, 커밋.

### Task 7: C3 기제 검증 (Mac MPS)

**Files:**
- Create: `analysis/mechanism.py`, `tests/test_analysis_mechanism.py`

**Interfaces:**
- Consumes: `anatomy.deltas()`, `load.outputs()`, `T12`의 편집 단위(뉴런·헤드)
- Produces: `mechanism.run(n_problems=40, window=4096)`: `T11_mechanism`(편집 단위별 활성값의 위치 유형별 평균: 줄바꿈, 결론 문장, 루프 구간, 그 밖; 목표 토큰 logit 변화; 위치별 KL 분위수; 다른 도메인·일반 텍스트의 KL과 원본 출력 log-likelihood 변화), `F6_kl_profile`.

- [ ] Step 1: 테스트 `test_identical_model_zero_kl`: 편집 없는 모델끼리 KL이 1e-6 미만(짧은 텍스트, CPU).
- [ ] Step 2: 구현. 원본을 한 번 올리고, 편집은 해당 텐서만 바꿨다가 되돌린다. hook은 `mlp.down_proj` 입력(뉴런 활성), `self_attn.o_proj` 입력(헤드 출력). MPS bf16이 안 되면 CPU fp32, window 2,048.
- [ ] Step 3: 테스트 통과, 실행, 커밋.

### Task 8: E 판독 준비 — 타임라인, 꾸러미, 인용 검증

**Files:**
- Create: `analysis/timeline.py`, `analysis/packets.py`, `analysis/citecheck.py`, `analysis/reader_brief.md`, `analysis/reader_schema.json`, `tests/test_analysis_citecheck.py`

**Interfaces:**
- Produces: `timeline.run()`: `F8_timelines.pdf`, `out/data/cells_classified.csv`(자동 분류 범주는 설계 5.1). `packets.build(session) -> list[Path]`: `out/qualitative/packets/<session>/part-<k>.md`, 위치 표시 `[cell:N]`, `[pass:N]`, `[msg:N]`, 셀 출력 8,000자 초과분 축약. `citecheck.check(reading: dict, session) -> list[str]`(실패 목록). 판독 양식은 설계 5.2의 9개 항목, 각 사실 항목은 `{"claim", "where": ["cell:57", ...], "quote"}`.

- [ ] Step 1: 테스트 `test_quote_whitespace_normalized`: 원문 `"a  b\nc"`에 대한 인용 `"a b c"`는 통과, `"a b d"`는 실패. `test_unknown_location_fails`: `cell:9999`는 실패.
- [ ] Step 2: 구현. 위치 번호: cell은 `cells.jsonl`의 `index`, pass는 패스 번호, msg는 transcript의 assistant/user 이벤트 순번(1부터).
- [ ] Step 3: 테스트 통과, 꾸러미 6개 세션 생성, 커밋.

### Task 9: 에이전트 판독 실행

**Files:**
- Create: `analysis/out/qualitative/readings/<session>.{R1,R2}.json`, `analysis/out/qualitative/errors/{C1,C2}.json`, `analysis/out/reimpl/` (재구현자의 코드와 결과)

- [ ] Step 1: 세션 판독 12회를 백그라운드 하위 에이전트로 실행한다. R1 = Opus 5.5, R2 = Fable 5.2. 입력은 `reader_brief.md`, 스키마, 꾸러미 경로, 원본 세션 폴더 경로(읽기만). 평가 결과 경로는 알려주지 않는다.
- [ ] Step 2: 오답 판독 2회(Opus, Fable)를 실행한다. 입력은 익명 표본과 분류 지침(설계 B6 유형, "일찍 끊음" 기준)이다.
- [ ] Step 3: 독립 재구현 1회(Sonnet 5.5)를 실행한다. 입력은 자료 위치와 T1, T5, T12의 정의뿐이고, `analysis/` 코드는 보지 못하게 한다.
- [ ] Step 4: 모든 판독에 `citecheck`를 돌린다. 실패한 판독은 실패 목록과 함께 같은 판독자에게 한 번 고쳐 달라고 보낸다.

### Task 10: 조정, 주장 검증, 종합

**Files:**
- Create: `analysis/agreement.py`, `analysis/out/qualitative/adjudicated/<session>.json`, `.../sessions/<session>.md`, `analysis/out/tables/T8_error_types`, `T9_fable_errors`, `T10_claims`, `T14_strategies`, `tests/test_analysis_agreement.py`

**Interfaces:**
- Produces: `agreement.match(r1, r2) -> dict(only_r1, only_r2, matched, verdict_agree)`(위치 겹침으로 짝), `agreement.kappa(a, b) -> float`.

- [ ] Step 1: 테스트 `test_kappa_perfect`(같은 라벨 → 1.0), `test_match_by_location`.
- [ ] Step 2: 구현, 일치율과 kappa 계산.
- [ ] Step 3: 조정(통합 분석자): 한쪽만 찾은 항목을 원기록으로 판정하고 근거 위치를 남긴다. 세션 재구성 문서 6개를 쓴다.
- [ ] Step 4: C1 주장 목록을 C2 행동 지표(T7)와 C3(T11)에 연결해 T10을 만든다.
- [ ] Step 5: 세션 간 종합 S1(Opus)·S2(Fable)를 백그라운드로 실행한다. 입력은 조정본 6개뿐이다. 두 종합을 비교해 T14를 쓰고 이견을 표시한다.
- [ ] Step 6: 재구현 결과와 T1, T5, T12 대조. 차이가 있으면 원인을 찾아 고친다.
- [ ] Step 7: 커밋.

### Task 11: F, G, H 모듈

**Files:**
- Create: `analysis/practice.py`, `analysis/effort.py`, `analysis/convergence.py`, `tests/test_analysis_practice.py`

**Interfaces:**
- Consumes: `load.passes()`, `load.problems()`, `anatomy` 결과, 조정본의 후보 편집 수
- Produces: `T15_practice`, `F9_practice_vs_benchmark`, `T16_prior_work`, `G` 표(`T18_effort`), `T17_convergence`, `F10_weights_vs_behaviour`.

- [ ] Step 1: 테스트 `test_opus_final_pass_recomputed`: Opus 수학 마지막 패스의 편집 모델 정답률을 `passes/10-*/outputs.json`에서 다시 계산하면 0.418(107/256).
- [ ] Step 2: 구현. F3 선택 편향은 최종 편집 체크섬이 처음 나온 패스 전에 그 편집 후보를 고를 때 쓴 문제 id와 마지막 확인 패스의 문제 id가 겹치는지로 나눈다. 선행 연구 수치는 proposal의 값을 그대로 쓴다. 비용은 transcript `result`의 `total_cost_usd`.
- [ ] Step 3: 테스트 통과, 커밋.

### Task 12: 요약, 전체 재실행, 반복 2 준비

**Files:**
- Create: `analysis/run_all.py`, `analysis/out/SUMMARY.md`, `analysis/README.md`, `tests/test_analysis_rerun.py`

- [ ] Step 1: 테스트 `test_rerun_with_fake_repeat2`: 반복 1 세션을 이름만 바꿔 복제한 임시 세션 목록으로 스크립트 모듈 전체가 오류 없이 돌고, A7 판정 열이 채워진다.
- [ ] Step 2: `run_all.py`(0단계 → A → B → D → C3 → F/G/H → 그림), 각 모듈 옵션 `--only`.
- [ ] Step 3: `SUMMARY.md`: 표·그림마다 핵심 수치, [등록]/[탐색], 판독 일치율, 연구자 검토 지점(설계 9절), 한계(설계 10절).
- [ ] Step 4: 전체 테스트, `python -m analysis.run_all`, 커밋.
