# MPI PCB 영역별 정상 폭 추정 비교 계획

2026-10-10. 기존 정상 점수 폭의 재표집 변동을 줄일 수 있는지 확인하는 단일 후보 비교입니다. 관찰한 MPI 자료를 이용한 탐색·회귀검증이며 독립 사전등록 시험이 아닙니다.

## 고정 후보

기존 `Q90 higher−표본 중앙값`을 각 영역별 `Harrell–Davis Q90−동일 표본 중앙값`으로 바꿉니다. SciPy1.16.2 `stats.mstats.hdquantiles(prob=[.9], axis=0)` 사용.12영역을 각각 추정하며 영역 간 풀링이나 공통 폭 혼합은 없습니다. 정상 개발256장만 폭 추정에 사용합니다.

모델·78,643개 대표 기준표·저장 원점수·지도·중앙값·사진 최댓값은 유지합니다. 정상 보정169장의 Q95 higher·>= 경고 규칙도 유지하지만 새 사진 점수로 경고선 숫자는 재산출합니다. 이전에 실패한 HD95 최종 경고선을 사용하지 않습니다.

가설은 상위90% 순위 근처를 가중해 한 순위에 대한 의존을 줄이는 것입니다. 꼬리나 극단값에 강건하다는 보장은 없고, 지역별 폭 편향이나 새 오경보가 생길 수 있습니다. 해당 산식 한 개만 평가하며 다른 분위수·절삭·혼합비·영역 수동 계수를 탐색하지 않습니다.

공식 정의: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.mstats.hdquantiles.html

## 비교와 판정

입력은 `mpi-patchcore-raw-bank-v1.zip`, SHA256 `be102c68fe55468f472966701663d7787b3b8001c3d463cf33c722bbfee67b17`. 원래 동일한 역할 분리와600회 인덱스를 사용합니다. 정상 검증·불량 점수는 산식이나 계수 선택에 넣지 않습니다.

- 고정 목표: 불량55장 검출 유지, 정상 오경보≤2/54·≤12/256.
- 기존600회 안정성 기준 유지. 폭 변동 분위와 점수 순위상 가능 구간은 부가 진단이며 성능 기준을 대체하지 않습니다.
- 폭이 비유한값 또는1e-6 이하이면 무효로 기록하고 임의 보정하지 않습니다.
- 지도 자체는 같지만 영역 보정이 달라집니다. 새 위치 성능을 측정했다고 주장하지 않습니다. 사진 성적과 안정성이 통과해야 기존 지도에서 위치 설명과 경계 변경의 후속 확인을 고려합니다.
- 모델 추론·재학습·GPU 비용 측정·서비스 반영 없음. 시간 상한 없음.

## 실행 계약

실행기·테스트·문서·의존성 지문을 평가 전에 plan으로 봉인합니다. NumPy2.3.3·SciPy1.16.2를 유지합니다. evaluate는 같은 계약만 허용하고 기존 결과를 덮어쓰지 않습니다. 결과가 나빠도 보존합니다.

```powershell
& ".\.venv\Scripts\python.exe" scripts/compare_mpi_patchcore_width_hd.py --input "$env:USERPROFILE\Downloads\mpi-patchcore-raw-bank-v1.zip" --phase plan
& ".\.venv\Scripts\python.exe" scripts/compare_mpi_patchcore_width_hd.py --input "$env:USERPROFILE\Downloads\mpi-patchcore-raw-bank-v1.zip" --phase evaluate
```

Mac에서 완료했다면 연구실에서 다시 실행할 필요가 없습니다. 커밋·원격 업로드와 로컬 완료는 구분합니다.
