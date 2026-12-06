# WSP 편집 직전까지의 준비 설계

작성 2026-12-01 · 상태: 승인 대기 · 마감 2026-12-10

## 1. 목적

베이스라인(Great Lakes A40, batch 16, 커밋 `267787f`)이 끝났다. 이 문서는 **첫 실제 편집 세션을 시작할 수 있는 상태**까지 필요한 설계와 검증 기준을 정한다. 편집 실행, 편집 모델 평가, 분석, 보고서는 범위 밖이고 일정만 적는다.

범위는 프로포절 그대로: 편집자 3개(Sonnet 5.5, Opus 5.5, Fable 5.2) × 수학·코딩 = 6세션, 주요 조합 1–2개 반복(총 약 8세션). GPU는 Great Lakes `si650f26_class`(gpu 1개, 작업당 8시간, 동시 2작업)를 쓴다.

## 2. 지켜야 할 조건

- **규칙(프로포절):** 그래디언트 없음, forward pass 10회, 평가 데이터 비공개, 출력층과 final norm 편집 금지, 턴 제한.
- **베이스라인과의 비교 가능성:** 편집 모델 평가는 베이스라인과 같은 `spgpu` A40, batch 16, 같은 SIF, 같은 생성·채점 코드로 한다. `wsp/run.py`, `protocol.json`의 sampling, `wsp/grade.py`의 prepare/summarize, `scripts/greatlakes.sh`의 `formal` 분기는 **동결**한다. run.py 해시가 manifest에 기록되므로 고치면 비교가 깨진다. 새 기능은 새 모듈에만 넣는다.
- **격리:** 편집자는 셸, 파일, 웹에 접근할 수 없고 연습 데이터만 본다. 생성된 코드는 GPU 머신에서 실행하지 않고, 로컬 Mac의 Docker grader(`wsp-grader`, 이미 빌드됨)에서만 실행한다.
- **모델 사실(Qwen3.5-0.8B config):** 24 layer(linear attention 18 + full attention 6, 4번째마다 full), hidden 1024, MLP intermediate 3584, `tie_word_embeddings: true`. 따라서 `embed_tokens`는 출력층과 같은 텐서라 편집 금지다. `mtp.*`(multi-token prediction)과 `visual.*`은 텍스트 생성에 쓰이지 않는다.

## 3. 접근 방식

| | 방식 | 장점 | 문제 |
|---|---|---|---|
| A | 기존 `editor_server.py`를 GL 계산 노드에서 그대로 실행 | 새 코드가 가장 적음 | HF `generate`가 문제를 하나씩 32k 토큰까지 생성해서 pass 한 번에 몇 시간. GL에는 Docker가 없어 MBPP 채점을 격리할 수 없음. 작업이 끊기면 편집이 전부 사라짐 |
| **B (채택)** | **Mac에 controller MCP 서버, GL에 GPU worker. SSH로 연결** | vLLM 배치 생성으로 평가와 같은 샘플링 조건. 채점은 Mac Docker에서 격리. 편집 기록을 Mac에 두고 worker를 재시작해도 재생으로 복구 | 새 코드 두 모듈, SSH 경로 검증 필요 |
| C | 편집자가 편집 스크립트를 내고 pass마다 Slurm 작업 제출 | 구현 단순 | pass마다 대기열 시간이 들고, 상호작용이 없어 편집 전략 분석이 빈약해짐 |

B를 고른 이유: A는 속도와 격리 둘 다 실패하고, C는 10 pass × 대기열로 일정이 안 맞는다.

## 4. 구조 (방식 B)

```
Mac
 ├─ claude -p (편집자, 격리된 headless 세션)
 │     └─ stdio ─▶ wsp.controller  (MCP 서버, 신뢰 영역)
 │                   ├─ pass 장부 (기존 PracticeSession 재사용)
 │                   ├─ 편집 기록(edit log), 생성 결과 저장소, 도구 호출 기록
 │                   ├─ 채점: 수학 math-verify, MBPP Docker grader
 │                   └─ ssh -S ~/.ssh/cm-greatlakes ... ─┐
Great Lakes (si650f26_class, spgpu A40, 8h 보유 작업)     │
 └─ srun --jobid=J --overlap singularity exec --nv … python -m wsp.worker  ◀┘
       ├─ HF 모델 (편집 가중치의 원본, 프로브 계산)
       ├─ vLLM 엔진 (연습 생성, 편집 후 가중치 동기화)
       └─ 이름 붙은 벡터·활성값 저장소 (GL scratch 세션 폴더에 영속화)
```

### 4.1 Worker (`wsp/worker.py`, GL)

- controller와 stdin/stdout JSON-lines로 통신한다. MCP를 쓰지 않고 내부 프로토콜만 쓴다.
- **가중치 원본은 HF 모델 파라미터(bf16, GPU)** 하나다. 편집은 원본에 적용한 뒤 vLLM에 `load_weights([(hf_name, tensor)])`로 동기화한다(RLHF 가중치 갱신과 같은 경로). 동기화 직후 `reset_prefix_cache()`를 호출하거나 prefix caching을 끈다. 안 하면 편집 전 KV가 재사용된다.
- vLLM 설정은 run.py와 같다(seed 0, bf16, `max_model_len` 32768+4096, `skip_special_tokens=False`, chat template `enable_thinking=True`, 문제별 `seed_for(id)`). 다른 점은 `max_num_seqs=16`과, HF 모델 자리를 남기기 위한 `gpu_memory_utilization` 약 0.55다.
- 연습 생성은 `protocol.json`의 sampling 그대로(presence_penalty 1.5, 32,768 토큰), n=1. 평가와 조건이 같아져서 기존의 불일치가 없어진다.
- bf16 반올림 때문에 작은 편집은 사라질 수 있다. 편집마다 실제로 바뀐 원소 수와 L2를 돌려준다.

### 4.2 Controller (`wsp/controller.py`, Mac)

- MCP 서버(stdio). 로컬 `.venv`에 `mcp==2.3.0`을 설치해야 한다(현재 1.30.0).
- `data/practice/`만 읽는다. 평가 파일은 열지 않는다.
- **세션 폴더:** `runs/editing/<editor>-<domain>-r<k>/`. 여기에 `passes.json`, `edit_log.jsonl`, `tool_calls.jsonl`, `outputs/`, `transcript.jsonl`(편집자 stream-json), `edits.json`(최종 diff), 체크포인트의 GL 경로를 둔다.
- **컨텍스트 절약:** 생성 결과 전문(최대 32k 토큰 × 16문제)은 저장만 한다. 도구 응답에는 문제별 요약만 넣는다(채점, 토큰 수, finish_reason, 반복 지표, 앞뒤 600자). 전문은 `read_output`으로 나눠 읽게 한다(pass 소모 없음).
- **복구:** ssh나 worker가 죽으면 worker를 다시 띄우고 `edit_log`를 재생해서 같은 가중치로 되돌린다. 재생 후 체크섬을 확인한다. 인프라 장애로 결과 없이 끝난 pass는 **환불하고 기록에 남긴다**. 기존 코드는 이를 소모로 처리하므로 바꾼다.
- 편집자가 `finalize` 없이 끝나면 현재 상태를 자동으로 export하고 "자동 종료"로 기록한다.

### 4.3 편집자에게 주는 도구

"pass"는 **입력에 대해 모델을 실행하는 호출**로 정의한다. 생성(최대 16문제) 또는 프로브(최대 8문제)이고, 총 10회까지다. 가중치만 보는 계산은 무료다. 이 정의는 프로포절의 "CPU로 가중치 분석"과 맞는다.

| 분류 | 도구 | 비용 |
|---|---|---|
| 데이터 | `list_practice(offset, limit≤16)` | 무료 |
| 생성 | `practice_generate(request_id, ids≤16)`: 생성, 채점, 요약 | **1 pass** |
| 프로브 | `practice_probe(request_id, ids≤8, source, window)`: 프롬프트와 저장된 생성의 일부 구간(최대 4096 토큰)을 teacher forcing하고, layer·모듈별 출력을 이름 붙은 활성값 세트로 저장한 뒤 요약(위치별 norm 등)만 반환 | **1 pass** |
| 결과 열람 | `read_output(id, start, length≤8000자)` | 무료 |
| 벡터 계산 | `vector_op`: 저장된 활성값으로 평균, 차이, cosine, PCA top-k를 계산해 이름 붙은 벡터로 저장 | 무료 |
| 가중치 분석 | `list_weights`, `read_weights(≤4096)`, `weight_stats`(행·열 norm), `weight_svd(top-k)`, `apply_weight(name, vector)`(W·v, vᵀW), `logit_lens(vector)`(묶인 임베딩으로 상위 토큰 읽기, 읽기만) | 무료 |
| 편집 | `add_to_columns`(기존), `rank1_update(name, u, v, α)`, `project_out(name, vector, side, strength)`, `scale(name, index, factor)` | 무료 |
| 관리 | `list_edits`, `revert(revision)`, `finalize()` | 무료 |

- 벡터 인자는 이름이나 직접 준 값 둘 다 받는다. 1024차원 벡터를 매번 컨텍스트로 주고받지 않게 하려는 것이다.
- **편집 허용 목록:** `model.language_model.layers.{0..23}.{self_attn|linear_attn|mlp}.*.weight`와 각 layer 안의 RMSNorm weight(`input_layernorm`, `post_attention_layernorm`). `embed_tokens`(= 출력층), 최종 `norm`, `mtp.*`, `visual.*`은 금지한다. 현재 `editable()`은 `mtp.layers.*`를 허용하므로 고친다.

### 4.4 편집자 실행

```
cd <빈 폴더> && claude -p "$(cat prompts/editor-<domain>.md)" \
  --model <claude-sonnet-5-5|claude-opus-5-5|claude-fable-5-2> \
  --strict-mcp-config --mcp-config wsp-mcp.json --tools "" \
  --allowedTools "mcp__wsp__*" --setting-sources "" \
  --output-format stream-json --verbose --max-turns <N>
```

- `--bare`는 keychain 읽기를 건너뛰어 구독 로그인이 깨질 수 있으므로 쓰지 않는다. 대신 빈 폴더와 `--setting-sources ""`를 쓰고, 플러그인 hook(예: superpowers SessionStart)이 주입되지 않는지 G5에서 확인한다.
- **프롬프트:** 영어로 쓰고 편집자 간 동일하며 도메인만 바꾼다. 목표(연습 문제 성능을 높이되 평가는 비공개), 규칙, pass 정의, 도구 설명을 담는다. 선행연구의 발견(layer 15·19 MLP, "Wait" 토큰)은 **알려주지 않는다**.
- **제한:** 모든 세션에 같은 `--max-turns`(초안 200)와 벽시계 6시간을 적용한다. 6시간은 8시간 작업 안에서 모델 로딩과 export 시간을 남기기 위한 값이다.

### 4.5 편집 이후 경로 (기존 코드 재사용)

1. `finalize`: worker가 GL scratch에 `export_checkpoint`를 실행한다(원래 파일 구성 유지). 이어서 `inspect_delta`로 허용 목록과 유한값을 확인한다.
2. 평가: `sbatch -A si650f26_class -p spgpu --gres=gpu:1 -t 08:00:00 … greatlakes.sh ROOT formal math500 RUN_DIR CHECKPOINT`. 8시간을 넘기면 같은 인자로 다시 제출해서 이어서 돈다.
3. 코딩 채점은 `scripts/greatlakes-grade-code.sh`로 Mac Docker에서 한다.

## 5. 프로포절 대비 점검과 반영

| # | 점검 결과 | 반영 |
|---|---|---|
| 1 | "forward pass 10회"의 정의가 없다 | 위 정의(모델 실행 호출 1회 = 1 pass, 가중치 계산은 무료)로 고정하고 보고서에 명시 |
| 2 | 연습 데이터가 GSM8K뿐이다. 원 연구는 GSM8K와 MATH train을 줬다. GSM8K에서 루프가 드물면 편집자가 신호를 못 잡는다 | G7에서 GSM8K 루프율을 측정한다. 너무 낮으면 MATH train(MATH-500 제외)을 추가할지 사용자가 결정한다 |
| 3 | 연습 생성 조건이 평가와 달랐다(HF, presence_penalty 없음) | vLLM과 같은 sampling으로 해결(4.1) |
| 4 | 출력층 금지인데 임베딩이 묶여 있다 | `embed_tokens` 금지를 명시. `mtp.*` 허용 버그 수정 |
| 5 | "internal weights only"에서 layer 안 norm이 포함되는지 불분명하다 | 프로포절 문구대로 포함 **(내 판단)**. 원하면 제외 가능 |
| 6 | 32k 토큰 생성 전문이 편집자 컨텍스트를 넘친다 | 요약 응답과 `read_output` 열람(4.2) |
| 7 | 통계 방법이 구체적이지 않다 | 주 분석은 문제 500개 단위 paired bootstrap(3샘플 평균 정확도 차이). 보조로 다수결 정답 기준 McNemar. 6개 비교에 Holm 보정. 분해 지표는 완료율과 "답을 낸 문제 중 정답률" |
| 8 | "반복 실행 분산"의 의미 | 같은 편집자로 편집 세션 자체를 반복하는 것. 기본은 Opus × 수학 2회 추가 **(내 판단)**. 첫 라운드 결과에 따라 바꿀 수 있다 |
| 9 | 편집자 간 공정성 | 같은 프롬프트, 턴·시간 제한, 도구. 웹 차단. 선행연구 힌트 없음 |
| 10 | 베이스라인 비교 가능성 | 2장의 동결 목록. 평가 manifest의 runner 해시가 베이스라인과 같은지 자동 확인 |
| 11 | 계정 | `si650f26_class`는 다른 수업의 계정이다. 사용자가 사용을 결정했고, ARC 정책상 문제가 될 수 있다는 점만 기록 |
| 12 | (선택) 교차 도메인 영향 | 수학 편집 모델을 HumanEval+로도 평가하면 "장애물 제거 대 능력 추가" 논의가 강해진다. 시간이 남을 때만 |

## 6. 편집 시작 전 통과해야 할 관문

| 관문 | 내용 | 통과 기준 |
|---|---|---|
| G1 | GL 접근 | Duo 로그인 후 ControlMaster 동작. si650 계정으로 spgpu A40 보유 작업이 실행되고, 로그인 노드에서 `srun --jobid --overlap`이 동작 |
| G2 | 베이스라인 확인 | GL의 summary·grades가 114/1500, 129/492와 일치. 원시 출력을 로컬 `runs/baseline-a40/`로 복사 |
| G3 | worker 동등성 | (a) 편집 없음과 테스트 편집 후 각각, 프롬프트 4개의 다음 토큰 logprob이 HF와 vLLM에서 허용오차 안. (b) 편집 후 revert 결과가 원본 생성과 동일. (c) 재생으로 복구한 가중치의 체크섬이 같음 |
| G4 | export 경로 | 편집 0개 export는 `inspect_delta`가 비어 있음. 합성 편집 export를 `run.py --checkpoint`로 연습 문제 2개에 돌린 결과가 worker의 편집 후 생성과 일치 |
| G5 | 격리 | stream-json init 이벤트에 `mcp__wsp__*` 도구만 있음. hook, 메모리, CLAUDE.md 주입 없음. 평가 ID 요청과 11번째 pass가 거부됨 |
| G6 | 실제 smoke | Sonnet 5.5로 smoke 상한 1024토큰, pass 3회, export 금지. transcript와 기록이 남고 응답 크기가 적당함 |
| G7 | 연습 루프 신호 | 연구자 측 실행(편집자에게 비공개): GSM8K 48문제와 MBPP 48문제를 정식 sampling으로 돌려 토큰 한도 도달률 측정 |
| G8 | 시간 | 32k 생성 pass 한 번 소요 시간 측정. 10 pass와 편집자 사고 시간이 6시간 안에 들어감. 추정은 16문제 × 32k = 524k 토큰을 약 1,400 tok/s로 약 6분 |

단위 테스트(가짜 worker 사용): pass 장부, 환불 규칙, 편집 기록 재생, 허용 목록, 요약 응답 크기 상한.

병행 작업(GPU 불필요): 베이스라인으로 분석 스크립트(bootstrap, McNemar, 완료율과 답한 문제 정답률, Level별, n-gram 반복률, 길이 분포)를 먼저 만든다.

## 7. 일정과 계산량

| 날짜 | 작업 |
|---|---|
| 12/1 | 설계 승인, G1–G2, worker와 controller 구현 시작 |
| 12/2 | 구현과 단위 테스트, G3–G5 |
| 12/3 오전 | G6–G8, 오후 첫 편집 세션 |
| 12/3–12/6 | 편집 약 8세션(작업 슬롯 A) + 편집 모델 평가(슬롯 B) |
| 12/6–12/8 | 분석 |
| 12/8–12/10 | 보고서, 저장소 정리, 제출 |

계산량 추정: 수학 평가 5회 × 7시간 이하, 코딩 평가 3회, 편집 세션 8회 × 약 3–6시간. 동시 2작업이면 3–4일이 빠듯하다. 루프가 줄어든 모델은 평가가 더 빨라진다.

## 8. 위험

- vLLM 0.34의 weight 갱신 API나 Qwen3.5 이름 매핑이 예상과 다를 수 있다 → G3에서 확인. 실패하면 대안은 매 pass마다 엔진 재로드(pass당 1–2분 추가).
- HF의 Qwen3.5 linear attention이 fla 커널 없이 느리거나 메모리를 많이 쓸 수 있다 → 프로브 구간을 4096 토큰으로 제한. SIF에 fla가 있는지 확인.
- GL 계산 노드 `srun --overlap`이나 장시간 SSH 연결이 끊길 수 있다 → 재생 복구(4.2).
- Claude 구독 사용량 제한 → 세션을 간격을 두고 실행하고, Opus와 Fable 세션을 같은 날 몰지 않는다.
- 일정이 밀리면 프로포절의 축소안(편집자 2개 × 수학)으로 전환한다.

## 9. 구현자에게 맡기는 것

내부 JSON-lines 메시지 형식, 반복 지표의 정확한 정의(초안: 마지막 2k 토큰의 distinct 4-gram 비율), 요약 응답의 정확한 필드, 편집자 프롬프트 문구(동일성만 지키면 됨), 보유 작업 스크립트의 세부.
