# 모델별 학습·테스트 노트북

폴더명은 모델의 공개 API 키를 그대로 사용한다. 각 모델 폴더에 학습·테스트 노트북을 두고, 실행 결과는 같은 폴더의 `checkpoints/`에 저장한다. 코드 분석 노트북은 학습과 별도로 바로 실행할 수 있다.

## Neural Forecast (`neural_forecast`)

일반 신경망 시계열 예측 모델

| 모델 키 | 코드 분석 | 학습 | 테스트 | 무엇을 확인하나 |
| --- | --- | --- | --- | --- |
| `nhits_base` | [분석](neural_forecast/nhits_base/model_analysis.ipynb) | [학습](neural_forecast/nhits_base/train.ipynb) | [테스트](neural_forecast/nhits_base/test.ipynb) | 풀링·보간·블록별 예측 합산 |
| `patchtst_base` | [분석](neural_forecast/patchtst_base/model_analysis.ipynb) | [학습](neural_forecast/patchtst_base/train.ipynb) | [테스트](neural_forecast/patchtst_base/test.ipynb) | 과거 수요 패치와 점예측 |
| `patchtst_exogenous` | [분석](neural_forecast/patchtst_exogenous/model_analysis.ipynb) | [학습](neural_forecast/patchtst_exogenous/train.ipynb) | [테스트](neural_forecast/patchtst_exogenous/test.ipynb) | 과거 패치와 미래 일정의 결합 |
| `patchtst_quantile` | [분석](neural_forecast/patchtst_quantile/model_analysis.ipynb) | [학습](neural_forecast/patchtst_quantile/train.ipynb) | [테스트](neural_forecast/patchtst_quantile/test.ipynb) | Q10·Q50·Q90 출력 |
| `patchtst_quantile_exogenous` | [분석](neural_forecast/patchtst_quantile_exogenous/model_analysis.ipynb) | [학습](neural_forecast/patchtst_quantile_exogenous/train.ipynb) | [테스트](neural_forecast/patchtst_quantile_exogenous/test.ipynb) | 미래 일정이 분위수 예측에 전달되는 경로 |
| `patchmixer` | [분석](neural_forecast/patchmixer/model_analysis.ipynb) | [학습](neural_forecast/patchmixer/train.ipynb) | [테스트](neural_forecast/patchmixer/test.ipynb) | 혼합 경로와 선형 경로의 결합 |
| `patchmixer_exo` | [분석](neural_forecast/patchmixer_exo/model_analysis.ipynb) | [학습](neural_forecast/patchmixer_exo/train.ipynb) | [테스트](neural_forecast/patchmixer_exo/test.ipynb) | 미래 외생 입력에 따른 보정 |
| `exotst_base` | [분석](neural_forecast/exotst_base/model_analysis.ipynb) | [학습](neural_forecast/exotst_base/train.ipynb) | [테스트](neural_forecast/exotst_base/test.ipynb) | 외생변수 인코더와 메모리 구성 |
| `timemixer` | [분석](neural_forecast/timemixer/model_analysis.ipynb) | [학습](neural_forecast/timemixer/train.ipynb) | [테스트](neural_forecast/timemixer/test.ipynb) | 서로 다른 해상도의 수요를 섞는 방식 |
| `tiny_time_mixer` | [분석](neural_forecast/tiny_time_mixer/model_analysis.ipynb) | [학습](neural_forecast/tiny_time_mixer/train.ipynb) | [테스트](neural_forecast/tiny_time_mixer/test.ipynb) | 가린 구간 복원, 예측 모델로 가중치 전이 |
| `timexer_base` | [분석](neural_forecast/timexer_base/model_analysis.ipynb) | [학습](neural_forecast/timexer_base/train.ipynb) | [테스트](neural_forecast/timexer_base/test.ipynb) | 과거 외생 입력과 글로벌 토큰 |
| `titan_base` | [분석](neural_forecast/titan_base/model_analysis.ipynb) | [학습](neural_forecast/titan_base/train.ipynb) | [테스트](neural_forecast/titan_base/test.ipynb) | 호환 모델: 기본 인코더와 출력 경로 |
| `titan_lmm` | [분석](neural_forecast/titan_lmm/model_analysis.ipynb) | [학습](neural_forecast/titan_lmm/train.ipynb) | [테스트](neural_forecast/titan_lmm/test.ipynb) | 호환 모델: 메모리 검색과 디코더 |
| `titan_seq2seq` | [분석](neural_forecast/titan_seq2seq/model_analysis.ipynb) | [학습](neural_forecast/titan_seq2seq/train.ipynb) | [테스트](neural_forecast/titan_seq2seq/test.ipynb) | 호환 모델: 현재 LMM과 계산 결과 비교 |

## LLM Forecast (`llm_forecast`)

언어 모델 기반 및 시계열 파운데이션 모델. Chronos2는 언어 모델이 아니라 시계열 파운데이션 모델이다.

| 모델 키 | 코드 분석 | 학습 | 테스트 | 무엇을 확인하나 |
| --- | --- | --- | --- | --- |
| `autotimes_base` | [분석](llm_forecast/autotimes_base/model_analysis.ipynb) | [학습](llm_forecast/autotimes_base/train.ipynb) | [테스트](llm_forecast/autotimes_base/test.ipynb) | 수요를 숫자 토큰으로 바꾸고 주간 예측으로 복원 |
| `sellm_base` | [분석](llm_forecast/sellm_base/model_analysis.ipynb) | [학습](llm_forecast/sellm_base/train.ipynb) | [테스트](llm_forecast/sellm_base/test.ipynb) | 시간·의미 정보를 결합한 다음 토큰 예측 |
| `chronos2` | [분석](llm_forecast/chronos2/model_analysis.ipynb) | [학습](llm_forecast/chronos2/train.ipynb) | [테스트](llm_forecast/chronos2/test.ipynb) | 내부 소스에서 새로 학습: 관측 마스크와 27주 분위수 예측 |

## TPP Forecast (`tpp_forecast`)

수요가 발생하기까지의 시간과 발생 시 수량을 예측하는 이벤트 모델

| 모델 키 | 코드 분석 | 학습 | 테스트 | 무엇을 확인하나 |
| --- | --- | --- | --- | --- |
| `rmtpp_matched_head` | [분석](tpp_forecast/rmtpp_matched_head/model_analysis.ipynb) | [학습](tpp_forecast/rmtpp_matched_head/train.ipynb) | [테스트](tpp_forecast/rmtpp_matched_head/test.ipynb) | 수요 발생까지의 시간과 발생 시 수량을 별도 예측 |
| `s2p2_matched_head` | [분석](tpp_forecast/s2p2_matched_head/model_analysis.ipynb) | [학습](tpp_forecast/s2p2_matched_head/train.ipynb) | [테스트](tpp_forecast/s2p2_matched_head/test.ipynb) | 시점·수량 이력을 별도로 인코딩하는 이벤트 모델 |
| `phen_tpp` | [분석](tpp_forecast/phen_tpp/model_analysis.ipynb) | [학습](tpp_forecast/phen_tpp/train.ipynb) | [테스트](tpp_forecast/phen_tpp/test.ipynb) | 이벤트 예측에서 시간 표현과 출력 분포 확인 |

## Lifecycle Forecast (`lifecycle_forecast`)

유사 부품과 생애주기 시나리오를 이용한 월별 수요 곡선 예측

| 모델 키 | 코드 분석 | 학습 | 테스트 | 무엇을 확인하나 |
| --- | --- | --- | --- | --- |
| `cgmm` | [분석](lifecycle_forecast/cgmm/model_analysis.ipynb) | [적합](lifecycle_forecast/cgmm/train.ipynb) | [테스트](lifecycle_forecast/cgmm/test.ipynb) | 입력 조건으로 고른 생애주기 곡선의 가중합 |
| `similar_lifecycle` | [분석](lifecycle_forecast/similar_lifecycle/model_analysis.ipynb) | [적합](lifecycle_forecast/similar_lifecycle/train.ipynb) | [테스트](lifecycle_forecast/similar_lifecycle/test.ipynb) | 유사 부품을 찾고 미래 수요 곡선 계산 |

AutoTimes·SELLM 예제는 CPU에서 실행 가능한 내장 경량 백본을 사용하며 운영 LLM 가중치를 내려받지 않는다. Titan 세 모델은 호환 검증용으로, 신규 운영 모델로 권장하지 않는다. 기존 체크포인트 복원 전용인 레거시 PatchMixer 변형(`patchmixer_base`, `patchmixer_quantile`, `patchmixer_quantile_exogenous`)은 신규 학습 대상에서 제외했다.

Chronos2는 운영 가중치와 무관한 소형 모델을 새로 학습하는 예제다. 별도 선택 의존성 `chronos2-native`(`transformers==4.57.6`, `einops>=0.7,<1` 등)를 사용할 수 있는 커널에서 실행한다. 기본 로컬 커널에 이 의존성이 없으면 해당 노트북의 안내를 확인한다.

## 실행 순서

1. 이 체크아웃의 `src`가 import 경로에 올라온 Python/Jupyter 환경에서 `train.ipynb`를 처음부터 실행한다. 일반 예제의 로컬 등록 커널은 `ts_forecaster`이며, 실행 전에 커널을 재시작한다.
2. `test.ipynb`는 **별도 새 커널**에서 실행한다. 학습 중인 객체를 재사용하지 않고 학습 노트북이 저장한 체크포인트와 실행 설정을 읽는다.
3. 모델 분석 노트북은 학습 없이도 실행할 수 있다. 주간 예측 모델은 예측 원점·평가 기간과 실측 대비 오차를, 생애주기·이벤트 모델은 각 API의 테스트 노트북이 보여주는 별도 출력을 확인한다. 합성 입력에서 얻은 지표를 운영 성능으로 해석하지 않는다.

일반 주간 시계열 모델은 날짜순으로 학습·검증·평가를 나누고, 추론이 끝난 뒤 평가 실측을 읽는다. 외생변수 모델에는 예측 시점에 알 수 있는 일정만 미래 입력으로 넘긴다. 생애주기 모델은 월별 12개월 이력과 72개월 곡선을, 이벤트 모델은 발생한 수요의 간격과 수량을 사용한다.

5주 예측에서는 라이브러리가 N-HiTS의 점예측을 분위수 출력으로 해석하는 문제가 확인됐다. 이 예제는 4주로 검증 범위를 제한하며, 5주 동작은 수정하거나 검증 완료로 처리하지 않는다.

## 체크포인트 저장·불러오기

기본 경로는 `src/model_test/<분류>/<모델 키>/checkpoints/`다. 예를 들어 N-HiTS는 `src/model_test/neural_forecast/nhits_base/checkpoints/`를 사용한다. `train.ipynb`는 학습을 시작한 PC의 현지 시각으로 실행 폴더를 만든다. 폴더 이름은 `2026-11-30_10-30-00` 형식이며 같은 초에 실행이 겹치면 `_02`, `_03`을 붙인다. 각 폴더에는 학습 모델, 실행 설정, 테스트용 합성 데이터가 들어간다. `test.ipynb`는 `latest_run.json`을 읽어 마지막으로 완료된 학습을 불러온다. `checkpoints/`는 Git에 포함하지 않는다.

다른 저장 위치를 쓰려면 같은 모델의 학습·테스트에 동일한 `MODEL_TEST_ARTIFACT_DIR`를 지정하고, 모델마다 별도의 경로를 사용한다. 이전 실행을 선택하려면 N-HiTS는 `MODEL_TEST_NHITS_RUN`, PatchTST 외생변수 모델은 `MODEL_TEST_PATCHTST_EXOGENOUS_RUN`에 해당 실행 폴더를 지정한다. 예전에 만든 `run-*/` 폴더도 그대로 읽을 수 있다. 노트북은 모델 코드, 운영 배치, 원천 입력을 수정하지 않는다.

일반 학습에서는 프로파일러 폴더가 생기지 않는다. 학습 엔진에서 프로파일링을 켜면 지정한 `profile_dir`를 쓰고, 지정하지 않으면 현재 학습 작업 디렉토리의 `tb_prof/` 아래에 기록한다.

저장소에 들어있는 노트북 출력은 합성 데이터로 미리 실행한 예시다. 검증에 사용한 체크포인트 파일은 배포하지 않으므로, 직접 테스트하려면 각 모델의 `train.ipynb`를 먼저 실행한다.

## 자동 테스트

저장소 루트에서 실행한다.

```sh
PYTHONPATH=src python -m pytest -q tests/test_model_notebook_structure.py tests/test_model_notebook_pilots.py
```

- 노트북 구조: 코드 셀의 Markdown 설명과 문법, 학습·테스트의 공통 체크포인트 경로를 확인한다. 같은 시각에 실행이 겹쳤을 때 이전 결과를 덮어쓰지 않는지도 확인한다.
- 모델 동작: 로컬 합성 데이터로 학습·체크포인트 복원·예측을 확인한다. 위 테스트는 Jupyter 커널이나 노트북에 저장된 실행 결과에 의존하지 않는다.

기존 `model_test`의 스크립트를 불러오던 회귀 테스트는 현재 라이브러리와 남아 있는 계약을 기준으로 다시 작성했다. DSIO는 주간 학습 범위와 모델별 입력 조건, 삼성 GCS는 주간 데이터와 PatchTST 예측, Chronos2는 평가 분리와 사전학습 입력, MoRA는 예측 보정과 데이터·체크포인트 검증을 확인한다.

```sh
PYTHONPATH=src python -m pytest -q \
  tests/test_dsio_runner_contract.py \
  tests/test_samsung_gcs_integration.py tests/test_samsung_gcs_v2_tools.py \
  tests/test_chronos2_runner.py tests/test_chronos2_balanced_backtest.py \
  tests/test_chronos2_pretraining_contracts.py \
  tests/test_mora_adapter.py tests/test_mora_real_comparison.py
```

## 기존 경로 안내

이 작업 브랜치는 기존 폴더를 백업하고 모델별 노트북을 새로 구성한 작업본이다. 삭제한 실행 스크립트의 명령행 옵션, FAR 집계, 비교 리포트 생성을 새 테스트로 검증한 것은 아니다.

다음 항목은 백업으로 빠진 스크립트의 경로를 아직 참조한다. 공유 브랜치에 반영하기 전에 실제 사용 여부를 확인해 새 경로로 바꾸거나 사용 종료를 기록한다.

- `tools/run_dsio_v100_h26_refit.py`, `tools/benchmark_patchtst_ssl_5090.py`: 기존 DSIO 학습 실행기
- `src/exogenous_test/run_patchtst_future_fusion_compare.py`: 기존 외생변수 비교 도구
- `src/modeling_module/forecast_adapters/MORA/`의 README·예제 노트북: 기존 MoRA 실험 도구
