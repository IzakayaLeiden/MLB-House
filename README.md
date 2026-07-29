# MLB Predictor

MLB 정규시즌과 포스트시즌의 당일 승패를 위한 결정적 CLI입니다. Python 3.12가 필요합니다.

## 설치

```bash
python -m pip install .
# 학습·검증 도구까지 필요할 때
python -m pip install ".[training,test]"
```

빌드 도구를 설치한 뒤 wheel과 source distribution을 만듭니다.

```bash
python -m pip install build
python -m build
```

## 빠른 시작

```bash
mlb-predict --help
```

PR1 기본 예측은 의도적으로 모델 없이 배포됩니다. 따라서 다음 명령은 성공 출력을 내지 않으며 stderr에 `mlb-predict: MODEL_RESOURCE_MISSING: no promoted model is installed`를 쓰고 종료 코드 `1`로 실패하는 것이 예상 동작입니다.

```bash
mlb-predict predict 2025-10-01
```

성공적인 예측 출력은 별도 승인된 미래 모델 릴리스에서 검증된 승격 모델과 함께만 제공됩니다.

## PR1 릴리스 상태: 모델 없는 수명주기 도구

PR1은 **model-free tooling release**입니다. 배포물에는 `src/mlb_predictor/resources/model/` 아래 파일이 없고, 기본 `predict`는 승격 모델을 찾지 못하면 stderr에 `mlb-predict: MODEL_RESOURCE_MISSING: no promoted model is installed`를 쓰고 종료 코드 `1`로 실패합니다. 기본 모델, 묵시적 대체 모델, 예측 성공 주장은 없습니다.

### 고정 계약

- 대상 game type은 정확히 `R,F,D,L,W`(Regular Season, Wild Card, Division Series, League Championship Series, World Series)입니다. `S,E,A`는 수집·학습·평가·history·출력 대상이 아닙니다.
- canonical 학습 bundle과 후보 정책의 유일한 토큰은 `T`입니다. `TEAM`은 사람이 읽는 feature 의미 표시에만 쓰이며 모델, manifest, 후보 ID, 비교 또는 runtime ABI에는 나타나지 않습니다.
- 모델 bundle은 불변 승격 artifact이고 runtime state는 쓰기 가능한 `.mlb-predictor/runtime` 관측·snapshot 상태입니다. state는 모델을 대체하거나 모델 artifact를 생성하지 않습니다.

### 수명주기, 인수, 영수증

수명주기 단계는 정확히 `audit-availability → build-dataset → seal-candidates → select → open-holdout → evaluate → verify-parity → promote`입니다. 각 단계는 `--root`, `--config`, `--run-id`(UUID), `--source-commit`(40자리 hex), `--authority`(URI)를 요구합니다. 표준 불변 영수증은 순서대로 `availability-audit.json`, `dataset.json`, `candidate-lock.json`, `selection.json`, `holdout-open.json`, `evaluation.json`, `parity.json`, `promoted.json`입니다. `candidate-policy.json`은 별도 정책 blob이며 `candidate-lock.json`과 이후 manifest가 그 digest를 결속합니다.

2025 holdout은 `open-holdout` 뒤 **물리적으로 한 번만** 열 수 있습니다. 거절된 2025 `NO_GO`는 불변·종료 상태입니다. schema, coverage, 성능, reproducibility, parity 또는 availability 실패 뒤에는 재선택, 재개봉, 대체 모델, 승격이 없습니다. 중복 `gamePk` 시작 시각 충돌은 `HISTORICAL_DUPLICATE_CONFLICT`, 종료 시각의 point-in-time 근거 부재는 `HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE`로 `NO_GO`를 남기며 이후 단계를 진행하지 않습니다.

PR1의 MHAL 증거는 synthetic contract ID와 명시적 test-context injection으로만 사용하는 `LocalMhalFake`입니다. 이 fake는 CLI authority가 아니며 protocol test 증거일 뿐 production 증거가 아닙니다. production MHAL 및 Gate 1은 닫혀 있고, 일반 CLI의 `mhal:` authority는 `AUTHORITY_UNAVAILABLE`로 거절됩니다. production Gate 1 통과 또는 2025 승인 증거를 이 저장소는 주장하지 않습니다.

CLI ABI는 사용법 오류 `USAGE_ERROR`/`64`, typed prediction·lifecycle 도메인·artifact 오류의 원래 안정 reason code/`1`, 예기치 않은 내부 오류 `INTERNAL_ERROR`/`70`입니다. hard failure는 warning이나 prediction을 렌더링하지 않고 stdout을 비워 둡니다. 안정 오류 코드는 `CONFIG_INVALID`, `STORAGE_CAPABILITY_UNAVAILABLE`, `AUTHORITY_UNAVAILABLE`, `AUTHORITY_DENIED`, `REJECTED_LINEAGE_EVIDENCE_INCOMPLETE`, `PREDECESSOR_MISSING`, `PREDECESSOR_MISMATCH`, `ARTIFACT_CORRUPT`, `HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE`, `HISTORICAL_DUPLICATE_CONFLICT`, `HISTORICAL_COVERAGE_FAILED`, `HOLDOUT_ALREADY_KNOWN`, `HOLDOUT_ACQUISITION_FAILED`, `ACQUISITION_OUTCOME_UNKNOWN`, `HOLDOUT_SCHEMA_FAILED`, `HOLDOUT_PERFORMANCE_FAILED`, `REPRODUCIBILITY_FAILED`, `PARITY_FAILED`, `MODEL_RESOURCE_MISSING`, `MODEL_RESOURCE_CORRUPT`, `INTERNAL_ERROR`입니다.

### 두 PR의 경계

PR1은 위의 model-free 도구, 영수증 계약, fail-closed runtime만 릴리스합니다. 미래 PR2는 별도 승인 후에만 legal lineage-verification 경로, 실제 production MHAL/Gate 1 증거, 검증된 모델 artifact와 publishing 정책을 함께 추가할 수 있습니다. PR1 태그는 그 경로를 우회하거나 PR2를 활성화하지 않습니다.

## CLI

`mlb-predict --help`는 모델 없이도 사용할 수 있습니다. prediction syntax는 정확히 `mlb-predict predict YYYY-MM-DD [--bundle-root PATH] [--state-root PATH]`이며, 기본 state root는 `.mlb-predictor/runtime`입니다. 기본 `predict`의 `MODEL_RESOURCE_MISSING` 실패와 미래 모델 게이트는 위 빠른 시작 계약을 따릅니다. 외부 bundle을 지정하지 않으면 package resource만 검사하며, 누락·손상된 명시 bundle은 fallback하지 않습니다.

## 저장소 지원 및 업그레이드

- append-only observation storage, `DatasetStore`, `AvailabilityLedger`는 POSIX 파일시스템과 모든 reader·writer가 quiesce된 storage root에서만 지원합니다. Windows에서는 storage root I/O 전에 `STORAGE_CAPABILITY_UNAVAILABLE`로 즉시 실패합니다.
- 이 제한은 저장소 I/O에만 적용됩니다. Windows에서도 패키지 import와 `mlb-predict --help`를 포함한 플랫폼 중립 기능은 지원합니다.
- `DatasetStore`가 반환하는 경로는 정보용입니다. 반환 경로를 권한 부여나 containment의 근거로 사용하지 않습니다.
- 저장소 업그레이드 또는 다운그레이드는 모든 reader·writer를 quiesce한 뒤 수행해야 합니다. rolling upgrade/downgrade나 혼합 버전 프로세스는 지원하지 않으며, 한 storage root에는 단일 버전만 접근해야 합니다.

## 범위 밖

외부 데이터, 웹/알림, 배당·ROI, 경기 중 재예측, 온라인 학습, 데이터베이스, 그리고 트리/부스팅 등 Option B 모델은 v1 범위가 아닙니다.