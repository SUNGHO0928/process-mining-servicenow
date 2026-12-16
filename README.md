# IT 장애는 처리 과정의 어디에서 기한을 넘기는가

ServiceNow 장애 처리 기록 14만 행을 이벤트 로그로 재구성하고, Heuristic Miner, Genetic Miner, Token-based Replay를 직접 구현해 처리기한(SLA) 초과가 갈라지는 지점을 추적한 프로세스 마이닝 프로젝트입니다.

| 항목 | 내용 |
|---|---|
| 기간 | 2026.12 |
| 형태 | 개인 프로젝트 |
| 역할 | 데이터 선택, 이벤트 로그 설계, 알고리즘 구현, 분석, 보고서 작성 전 과정 |
| 사용 기술 | Python, pandas, NumPy, NetworkX, Matplotlib, pm4py(검증용) |
| 데이터 | UCI *Incident management process enriched event log* (CC BY 4.0) |

<br>

## 요약

한 IT 기업의 장애 24,916건 중 36.6%가 처리기한을 넘겼습니다. 장애 정보가 수정될 때마다 남는 감사 기록 141,712행을 "상태가 바뀐 순간"과 "담당이 바뀐 순간"을 이벤트로 하는 로그로 재설계한 뒤, 세 가지 프로세스 마이닝 알고리즘을 라이브러리 없이 구현했습니다. 담당 변경이 0회인 장애의 기한 초과율은 21.6%였지만 4회 이상에서는 81.0%로 올랐습니다. 담당 변경은 처리 단계와 무관하게 끼어들어 Heuristic Miner로는 드러나지 않았고, 모델 전체를 평가하는 Genetic Miner(fitness 0.9969)에서 확인할 수 있었습니다. 기한을 지킨 장애로 만든 기준 모델에서 벗어날수록 기한 초과율은 19.6%에서 75.4%까지 높아졌습니다. 구현 결과는 pm4py와 비교해 직후 관계 58쌍이 모두 일치함을 확인했습니다.

<br>

## 1. 서론

### 1.1 배경
IT 서비스 운영에서 장애 처리기한은 고객과 약속한 서비스 수준입니다. 기한 초과가 잦다면 개별 담당자의 문제보다 처리 과정 자체에 원인이 있을 가능성이 큽니다. 프로세스 마이닝은 시스템에 남은 기록으로 실제 처리 흐름을 복원해 이런 구조적 원인을 찾는 방법입니다.

### 1.2 데이터 선택 이유
프로세스 마이닝 학습에 많이 쓰이는 대출 신청 로그(BPI Challenge) 대신 이 데이터를 고른 이유는 두 가지입니다.
1. 장애마다 처리기한 준수 여부(`made_sla`)가 있어 "어떤 흐름이 늦어지는가"를 결과와 연결해 검증할 수 있습니다.
2. 원본이 이벤트 로그가 아니라 수정 이력이어서, 무엇을 이벤트로 볼지 직접 설계해야 합니다. 이 설계가 분석 결과를 좌우하기 때문에 실무에 가까운 과제라고 판단했습니다.

### 1.3 연구 질문
- RQ1. 기한을 넘기는 장애와 지키는 장애는 처리 경로가 어떻게 다른가?
- RQ2. 처리 과정의 어느 지점에서 두 집단이 갈라지는가?
- RQ3. 직접 구현한 알고리즘의 결과는 표준 라이브러리와 일치하는가?

<br>

## 2. 데이터

### 2.1 출처와 규모

| 항목 | 내용 |
|---|---|
| 출처 | Amaral, Fantinato & Peres (2019), UCI Machine Learning Repository |
| 원본 | ServiceNow 감사 기록 141,712행 (장애 정보가 수정될 때마다 1행) |
| 기간 | 2016-02-29 ~ 2017-02-18 |
| 이벤트 로그 | 24,916건, 112,356 이벤트, 9개 활동, 1,078개 경로 |

### 2.2 이벤트 로그 설계

표 1. 이벤트 로그 정의

| 요소 | 정의 | 이유 |
|---|---|---|
| Case ID | `number` (장애 번호) | 장애 1건이 처리 과정 1회 |
| Activity | `incident_state`가 바뀐 순간, 그리고 담당 변경 횟수(`reassignment_count`)가 늘어난 순간(`Reassigned`) | 같은 상태에서의 단순 수정은 처리 단계가 아니므로 제외하고, 담당 변경은 별도 활동으로 드러내기 위해 |
| Timestamp | `sys_updated_at` | 분 단위 기록이라 같은 시각이 많아, 동시각은 `sys_mod_count` 순서로 정렬 |

<br>

## 3. 분석 방법

| 단계 | 방법 | 선택 이유 | 노트북 |
|---|---|---|---|
| 1 | 이벤트 로그 변환 | 위 정의에 따라 원본을 케이스 단위 흐름으로 변환 | `01_make_event_log.ipynb` |
| 2 | 탐색적 분석 | 담당 변경 횟수, 대기 상태 경험 여부별 기한 초과율로 가설 설정 | `02_explore.ipynb` |
| 3 | Heuristic Miner | 빈도 기반 의존도로 노이즈에 강한 모델을 빠르게 얻기 위해. 1·2칸 반복과 AND/XOR 분기 처리 포함 | `03_heuristic_miner.ipynb` |
| 4 | Genetic Miner | 국소 빈도가 아니라 모델 전체의 적합도를 최적화해, 아무 때나 끼어드는 활동도 잡기 위해. Causal matrix 개체에 선택, 교차, 돌연변이 적용 | `04_genetic_miner.ipynb` |
| 5 | Token-based Replay | Causal matrix를 Petri net으로 바꾼 뒤 모든 케이스를 재생해 적합도와 어긋나는 위치를 측정 | `05_token_replay.ipynb` |
| 6 | pm4py 비교 검증 | 직접 구현의 정확성 확인 | `06_validate_with_pm4py.ipynb` |

기준 모델은 **기한을 지킨 장애 15,803건**만으로 만들었습니다. 이 모델에 전체 장애를 재생하면 "제때 처리된 경로에서 얼마나 벗어났는가"를 케이스별로 측정할 수 있습니다.

<br>

## 4. 결과

### 4.1 담당이 바뀔수록 기한을 넘긴다 (RQ1)

![그림 1](outputs/02_problem_definition.png)

그림 1. 담당 변경 횟수와 대기 상태 경험 여부에 따른 기한 초과율

담당 변경 0회의 기한 초과율은 21.6%, 1회 42.9%, 2회 60.1%, 4회 이상 81.0%로 단조 증가했습니다. 사용자 답변 대기를 거친 장애는 70.7%가 기한을 넘겼고, 거치지 않은 장애는 27.0%였습니다.

### 4.2 담당 변경은 처리 단계와 무관하게 끼어든다

`Active → Reassigned`(4,473회)와 `Reassigned → Active`(4,431회)의 빈도가 거의 같아 Heuristic Miner의 의존도가 0에 가까워졌고, 이 관계가 모델에서 사라졌습니다. 모델 전체를 평가하는 Genetic Miner는 이 관계를 복원했습니다.

표 2. 모델별 Token-based Replay 적합도

| 모델 | Fitness | 완벽히 재생되는 케이스 |
|---|---|---|
| Heuristic Miner | 0.9671 | 63.8% |
| Genetic Miner | 0.9969 | 97.0% |

![그림 2](outputs/04_genetic_fitness.png)

그림 2. Genetic Miner의 세대별 적합도 변화

### 4.3 기준 경로에서 벗어날수록 늦어진다 (RQ2)

표 3. 기준 모델과의 적합도 구간별 기한 초과율

| 기준 모델과의 적합도 | 장애 수 | 기한 초과율 |
|---|---|---|
| 1.00 (완벽히 일치) | 14,707 | 19.6% |
| 0.90 ~ 1.00 | 5,943 | 56.8% |
| 0.80 ~ 0.90 | 3,839 | 65.9% |
| 0.80 미만 | 427 | 75.4% |

![그림 3](outputs/05_replay_results.png)

그림 3. 전체 로그의 모델 적합도와 적합도 구간별 기한 초과율

기한을 넘긴 장애가 기준 경로에서 처음 벗어나는 지점은 사용자 답변 대기로 빠질 때(37.7%), 대기나 담당 변경 뒤 처리로 돌아올 때(33.7%), 처리 도중 담당이 바뀔 때(24.5%)였습니다.

### 4.4 구현 검증 (RQ3)
- 직후 관계 빈도 `|a>b|`: pm4py와 58쌍 모두 일치
- Token-based Replay: 같은 Petri net에서 완벽히 재생되는 케이스 비율이 세 모델 모두 일치했고, fitness 차이는 0.0003 이하

<br>

## 5. 논의

기한 초과는 특정 단계가 느려서라기보다, 장애가 "담당을 옮겨 다니거나 사용자 응답을 기다리는" 경로로 빠지는 순간 갈라졌습니다. 운영 측면에서는 다음을 제안할 수 있습니다.

1. 담당이 두 번째로 바뀌는 순간을 조기 경보 조건으로 두고 해당 장애를 별도로 관리합니다. 담당 변경 2회부터 기한 초과율이 60%를 넘기 때문입니다.
2. 사용자 답변 대기에 들어간 장애는 대기 시간을 처리기한 계산과 분리해 관리하거나 응답 독촉 절차를 둡니다.
3. 등록 직후 떠넘기기(New → Reassigned)가 기한 초과 장애에서 1.7배 많으므로, 문제 분류별로 처음부터 맞는 그룹에 배정되도록 배정 규칙을 점검합니다.

<br>

## 6. 한계와 향후 과제

- 관측 데이터의 연관성 분석이므로 "담당 변경이 지연의 원인"이라고 단정할 수 없습니다. 원래 어려운 장애일수록 담당도 자주 바뀌고 처리도 오래 걸렸을 수 있습니다.
- 긴급·높음 등급 장애는 98% 이상이 기한을 넘기는데, 데이터에 등급별 SLA 목표 시간이 없어 기한이 짧은 것인지 처리가 느린 것인지 구분할 수 없습니다.
- Genetic Miner는 계산량 때문에 빈도 상위 경로(전체 케이스의 95%)로 학습하고, 평가는 전체 로그로 했습니다.
- 향후에는 장애 유형과 우선순위를 통제한 비교, 대기 시간을 분리한 처리 시간 분석으로 원인 해석을 보강할 수 있습니다.

<br>

## 7. 재현 방법

```bash
pip install -r requirements.txt
```

1. UCI Machine Learning Repository에서 *Incident management process enriched event log*를 내려받습니다.
2. `incident_event_log.csv`를 gzip으로 압축해 `data/incident_event_log.csv.gz`로 둡니다. 원본(46MB)은 용량 때문에 저장소에 포함하지 않았습니다.
3. 노트북을 `01 → 06` 순서로 실행합니다. `04`는 약 20초에서 1분, `06`은 선택이며 `pip install pm4py`가 필요합니다.
4. 결과 그림, 모델, 이벤트 로그는 `outputs/`에 저장됩니다.

<br>

## 8. 저장소 구조

```
process-mining-servicenow/
├── 01_make_event_log.ipynb ~ 06_validate_with_pm4py.ipynb   단계별 분석
├── common.py            노트북 공통 함수 (경로, 로그 로드, 모델 저장)
├── outputs/             결과 그림과 모델(JSON)
├── data/                원본 데이터 위치 (미포함)
└── archive/             단계별로 나누기 전 전 과정을 한 번에 실행한 작업 노트북
```

<br>

## 9. AI 도구 활용
구현 속도를 높이기 위해 Claude를 코드 초안 작성에 활용했습니다. 이벤트 정의, 기준 모델 설계, 결과 해석은 직접 결정했고, 구현 결과는 pm4py와 대조해 검증했습니다.

<br>

## 참고문헌
- Amaral, C. A. L., Fantinato, M., & Peres, S. M. (2019). *Incident management process enriched event log*. UCI Machine Learning Repository.
- Weijters, A. J. M. M., van der Aalst, W. M. P., & de Medeiros, A. K. A. (2006). Process mining with the HeuristicsMiner algorithm. *BETA Working Paper Series*, WP 166.
- de Medeiros, A. K. A., Weijters, A. J. M. M., & van der Aalst, W. M. P. (2007). Genetic process mining: an experimental evaluation. *Data Mining and Knowledge Discovery*, 14(2), 245–304.
- Rozinat, A., & van der Aalst, W. M. P. (2008). Conformance checking of processes based on monitoring real behavior. *Information Systems*, 33(1), 64–95.
