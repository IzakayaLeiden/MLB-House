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

## CLI

```bash
mlb-predict predict --date 2025-10-01 --timezone Asia/Seoul
mlb-predict predict --config config/train.toml
```

시간대 우선순위는 `--timezone` → 유효한 `TZ` → 시스템 시간대 → UTC입니다. 잘못된 명시 시간대는 실패합니다. 잘못된 `TZ` 또는 시스템 시간대 해석 실패는 UTC로 전환하며 경고를 냅니다.

출력은 UTF-8의 고정 열 `game_pk,start_time,away_team,home_team,away_win_probability,home_win_probability,predicted_winner,warnings,model_version,status`입니다. 대상 경기가 없으면 헤더와 `NO_GAMES`를 출력합니다. 알려진 제외 경기만 있는 날짜도 대상 없음으로 처리합니다.

## 데이터·모델 계약

- 대상 game type은 정확히 `R,F,D,L,W`입니다: Regular Season, Wild Card, Division Series, League Championship Series, World Series.
- `S,E,A`(Spring Training, Exhibition, All-Star)는 수집 대상·학습·평가·history·출력에서 제외합니다.
- holdout은 **2025**로 고정합니다. 후보 선택과 holdout 개봉 전에는 2025 데이터/메타데이터를 읽지 않습니다.
- canonical feature 시간대는 `America/New_York`이며, 화면 시간대가 바뀌어도 feature 값은 바뀌지 않아야 합니다.
- 후보는 window `3,5,8`, bundle `T,TC,TS,TCS`, C `0.01,0.1,1,10`의 L2 `liblinear` logistic regression입니다. seed는 `20260724`, log-loss epsilon은 `1e-15`입니다.
- 동률은 loss를 소수점 12자리로 반올림한 뒤 bundle `T < TC < TS < TCS`, window `3 < 5 < 8`, C 오름차순, candidate ID 순으로 결정합니다.

`config/train.toml`은 이 실행 가능한 설정(2025 holdout, New York feature 시간대, seed, epsilon, 재시도)을 제공합니다. 후보 격자와 동률 규칙은 현재 엄격한 설정 로더가 허용하지 않는 키이므로 코드에 고정되어 있으며, 파일의 주석은 그 봉인된 값을 기록합니다.

## 수명주기와 실패 원칙

승격 순서는 `audit-availability → build-dataset → seal-candidates → select → open-holdout → evaluate → verify-parity → promote`입니다. 2025는 `open-holdout` 뒤 한 번만 읽으며, schema/coverage/성능/reproducibility/parity 실패는 재선택이나 대체 모델 없이 종료합니다. 승격된 모델·리소스가 없는 배포본은 예측을 만들지 않고 실패해야 합니다.
현재 MLB schedule 응답처럼 동일 `gamePk`의 시작 시각이 충돌하거나 경기 종료 시각을 증명하는 과거 point-in-time 근거가 없으면 `audit-availability`는 각각 `HISTORICAL_DUPLICATE_CONFLICT` 또는 `HISTORICAL_COMPLETION_EVIDENCE_UNAVAILABLE`로 `NO_GO`를 기록하고, dataset 생성·후보 선택·holdout 개봉·승격을 진행하지 않습니다. 경기 시작 시각을 종료 시각으로 대신 사용하거나 충돌한 시작 시각 중 하나를 임의로 선택하지 않습니다.

현재 CLI는 `predict`와 위 lifecycle 서브커맨드 이름을 노출합니다. 하지만 lifecycle 구현 또는 promoted runtime resource가 설치되지 않은 배포본은 성공처럼 처리하지 않고 명시적으로 실패합니다. 라이브 네트워크를 요구하지 않는 smoke check는 다음과 같습니다.

```bash
mlb-predict --help
```
## 저장소 지원 및 업그레이드

- append-only observation storage, `DatasetStore`, `AvailabilityLedger`는 POSIX 파일시스템과 모든 reader·writer가 quiesce된 storage root에서만 지원합니다. Windows에서는 storage root I/O 전에 `STORAGE_CAPABILITY_UNAVAILABLE`로 즉시 실패합니다.
- 이 제한은 저장소 I/O에만 적용됩니다. Windows에서도 패키지 import와 `mlb-predict --help`를 포함한 플랫폼 중립 기능은 지원하며, POSIX 저장소 동작으로 대체하지 않습니다.
- `DatasetStore`가 반환하는 경로는 정보용입니다. 반환 경로를 권한 부여나 containment의 근거로 사용하지 않습니다.
- 저장소 업그레이드 또는 다운그레이드는 모든 reader·writer를 quiesce한 뒤 수행해야 합니다. rolling upgrade/downgrade나 혼합 버전 프로세스는 지원하지 않으며, 한 storage root에는 단일 버전만 접근해야 합니다.
## 범위 밖

외부 데이터, 웹/알림, 배당·ROI, 경기 중 재예측, 온라인 학습, 데이터베이스, 그리고 트리/부스팅 등 Option B 모델은 v1 범위가 아닙니다.
