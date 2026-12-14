# MPI PCB 최종 경고선 추정 비교

2026-10-10. 원특징 PatchCore 모델·영역별 중앙값과 Q90 폭의 기존 추정법·사진 점수를 유지하고 최종 정상 Q95 추정법만 바꾼다. 이전 50% 폭 혼합 후보는 사용하지 않는다. 현재 고정 원특징 기준선은 TP55, FP0/54 및15/256이다.

## 후보 하나를 고정

기존 경고선은 정상 보정169개 점수를 오름차순 정렬한161번째 값이다(NumPy Q95 higher). 후보는 **Harrell–Davis Q95** 하나다. 순서통계량에 베타분포 가중치를 주는 추정량을 SciPy1.16.2의 `stats.mstats.hdquantiles(prob=[.95])`로 계산한다. 분위 수준은95%, >= 판정 규칙은 유지한다. 추가 분위수·절삭·혼합비·캡·불량 점수에 맞춘 이동은 탐색하지 않는다.

SciPy 공식 문서: https://docs.scipy.org/doc/scipy-1.16.2/reference/generated/scipy.stats.mstats.hdquantiles.html

가설은 하나의 순위 값에 집중된 경고선 변동을 주변 순위로 분산할 수 있는지다. 꼬리가 긴 분포나 극단값에서는 오히려 불리할 수 있다. Harrell–Davis가 강건하거나 분포 무관한5% 오경보 보장을 제공한다고 주장하지 않는다. 관련 한계는 원 논문 기반 확장 연구의 초록에도 명시돼 있다: https://arxiv.org/abs/2111.11776

## 순위상 한계 진단과 모델 선택의 분리

진단에서는 이미 관찰한 불량·정상 검증 라벨을 사용하여 TP55·FP54≤2·FP256≤12를 동시에 만족할 수 있는 경고선 구간의 존재만 계산한다. 점수>=경고선일 때 경고하므로 구간은 **max(시험 정상3번째 높은 점수, 검증 정상13번째 높은 점수) < t ≤ 최약 불량 점수**다.

이 구간은 성능 가능성의 사후 진단이다. 새 경고선으로 선택·출력하거나 HD 추정량을 그 구간에 끼워 맞추지 않는다. 고정 점수와 원래600회 정상 재표집 각각에서 동일하게 진단한다. 매 반복에 TP55와 FP 제한을 동시에 요구하는 기준은 기존 분위수 기반 안정성 합격 기준과 다르므로, 불가능 반복 수를 그대로 기존 안정성 불합격의 수학적 증명으로 쓰지 않는다.

예비 진단에서 현재 점수에는 가능한 구간이 있지만600회 중92회는 구간이 없었다. 이 진단을 보고 유리한 HD 변형을 선택한 것이 아니며 새 성적으로 간주하지 않는다. 설계 자체가 관찰한 자료에 기반하므로 전체 작업은 탐색·회귀검증이다.

## 고정 실행 계약

- 입력 ZIP `mpi-patchcore-raw-bank-v1.zip`, SHA256 `be102c68fe55468f472966701663d7787b3b8001c3d463cf33c722bbfee67b17`.
- 정상 개발256장, 정상 보정169장, 시험 불량55장·정상54장, 별도 정상256장과 원래600회 재표집 인덱스를 그대로 사용한다.
- 모델·지도·원점수는 변경하지 않는다. 개발 재표집에서는 원래 산식으로 영역별 중앙값·폭을 재추정하며 두 조건이 그 값을 공유한다. 각 모델 조건에 다른 폭을 적용하지 않는다.
- HD 입력은 정상 보정 사진 점수뿐이다. 시험·검증·가능 구간을 HD 함수에 넘기지 않는다.
- 정확도 목표55/55·FP≤2/54·≤12/256, 기존 안정성 판정 규칙 유지. 무효 반복과 모든 성능 미달 결과 보존. 새 픽셀 측정·GPU 속도 측정 없음.
- 평가 전 `--phase plan`으로 정책·입력·실행 소스·라이브러리 버전을 봉인한다. `--phase evaluate`는 그 계획이 일치해야 한다. 기존 결과 덮어쓰기·모델 자동 배포 없음.

## CPU 실행

별도 진단 의존성은 `requirements/mpi-threshold-audit.txt`에 고정한다. 이전 학습 실행기와 주 의존성 파일은 수정하지 않는다.

```powershell
& ".\.venv\Scripts\python.exe" -m pip install -r ".\requirements\mpi-threshold-audit.txt"
& ".\.venv\Scripts\python.exe" ".\scripts\compare_mpi_patchcore_threshold.py" --input "$env:USERPROFILE\Downloads\mpi-patchcore-raw-bank-v1.zip" --phase plan
& ".\.venv\Scripts\python.exe" ".\scripts\compare_mpi_patchcore_threshold.py" --input "$env:USERPROFILE\Downloads\mpi-patchcore-raw-bank-v1.zip" --phase evaluate
```

Mac에서 완료한 경우 연구실에서 재실행할 필요는 없다. 기존 코드의 커밋·업로드 여부와는 별개로 로컬 실행을 기록한다.
