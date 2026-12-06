Calib-filtered Retraining (Step 3)
===================================================
캘브 모델로 고른 학습 데이터로 무호흡 감지 모델 재학습 및 비교
-----------------------------
Step 1 의 무호흡 모델은 초기에 수집한 데이터만으로 학습되었습니다.
Step 3 에서는 이후 수집한 데이터까지 포함하되, Step 2 의 **캘브 모델로 calibration 품질이 나쁜 세션을 걸러낸 뒤** 다시 학습하고, Step 1 모델과 같은 test 셋에서 비교합니다.
이번 데이터에서는 정확도 향상이 없어 실제 사용 모델은 Step 1 모델을 유지합니다 (자세한 내용은 [Results](#results)).

| 단계 | 저장소 | 내용 |
|---|---|---|
| Step 1 | `step1_apnea_model` | PPG 기반 apnea 감지 모델 학습 / 실시간 추론 / 정확도 평가 |
| Step 2 | `step2_calib_model` | calibration 품질 판정 모델 (good / bad) |
| **Step 3** | `step3_retrain` (현재) | 캘브 모델로 학습 데이터 선별 → 최종 모델 학습 및 비교 |


## 1. Final Test Set
세 단계 모델을 공정하게 비교하기 위해 test 셋을 **사람 단위로 먼저 고정**하고, 어떤 단계의 학습에도 쓰지 않았습니다.

- 2026년 4~9월 데이터 전부 + 10~11월 데이터 중 12명 → **17명, 31 세션, 89 pair**
- 남녀 비율(35%)과 누움 : 서있음 비율(pair 58 : 42)을 전체 데이터와 비슷하게 맞춤
- 캘브 판정 결과와 무관하게 선정 (good 만 고르면 성능이 부풀려지고, bad 만 고르면 낮아지기 때문)


## 2. Train Session Selection
__*select_train_sessions.py*__ 는 전체 데이터에서 test 셋(과 같은 사람의 다른 자세 세션)을 뺀 나머지 세션을 캘브 모델로 판정해 학습 후보를 고릅니다.

1. 세션의 ```cali``` 와 ```base1 ~ N``` 파일 각각의 앞 ```90 s``` 로 캘브 모델 ```p_good``` 계산
2. 세션 점수 = 후보들의 ```p_good``` **중앙값**
3. 포함 규칙 — 세 가지를 모두 계산해 저장하고, ```--rule``` 로 최종 규칙 선택

| 규칙 | 내용 | 결과 (108 세션 중) |
|---|---|---|
| ```threshold``` | 점수 ≥ 캘브 threshold | 58 세션 / 250 pair — stand 가 5개만 남아 사용하지 않음 |
| ```posture_q``` | 자세별 점수 하위 30% 제외 | 79 세션 / 345 pair |
| **```hybrid```** (최종) | lay 는 점수 < 0.45 만 제외, stand 는 하위 30% 제외 | **91 세션 / 401 pair** |

캘브 판정이 자세와 크게 겹쳐(lay 점수가 대체로 높음) 단순 threshold 로 자르면 학습 데이터가 lay 로 쏠리기 때문에 자세별로 따로 자릅니다.
결과로 ```train_data_root/``` (포함 세션의 ```raw/``` 만 복사)가 만들어지며 학습 코드에 바로 넣을 수 있습니다.

```bash
python select_train_sessions.py --data_root <전체 조각 데이터 폴더> --test_root final_test_data --calib_model <step2 calib_classifier.joblib> --test_module beat_accuracy_real_test.py --rule hybrid --copy_root --outdir train_selection
```
<img width="1848" height="1968" alt="image" src="https://github.com/user-attachments/assets/df35f34f-70ed-4924-8725-297742b92c56" />


## 3. Train
__*train_code.py*__ 는 Step 1 과 같은 학습 코드입니다 (beat feature 5개 → synthetic stream → Causal Transformer, 사람 단위 GroupKFold). 학습 데이터만 2번에서 고른 세션으로 바뀝니다.

```bash
python train_code.py --data_root train_selection/train_data_root --outdir filtered_model
```


## 4. Model Comparison
__*compare_models.py*__ 는 여러 모델을 final test 셋에 **같은 파이프라인**(cali 있으면 cali, 없으면 base1 로 calibration)으로 적용해 beat / chunk 정확도를 비교합니다. 첫 번째 ```--model``` 이 기준입니다.

- 그룹 : 전체 / lay / stand / cali 세션 / base1 대체 세션
- 차이의 95% CI : 사람 단위 bootstrap (같은 사람 묶음을 두 모델에 똑같이 재추출)
- 세션 단위 짝비교 : 좋아진 / 나빠진 세션 수 + Wilcoxon signed-rank 검정

```bash
python compare_models.py --test_root final_test_data --gt_root <조각 데이터 폴더> --model step1=<step1 모델.pt> --model filtered=filtered_model/best_c_stream_change_model.pt --outdir compare_models
```
결과 : ```summary_metrics.csv```, ```comparison.csv```, ```session_paired.csv```, ```plots/``` (지표 막대, 차이 forest plot, 세션별 산점도 / 차이, 혼동행렬)

<img width="1950" height="630" alt="image" src="https://github.com/user-attachments/assets/3482af93-0176-4b0b-bbf5-3b69b049681a" />


## Results
final test 셋 (17명, 31 세션), pooled 지표

| 단위 | 모델 | Accuracy | Balanced Acc | Recall | Specificity | F1 |
|---|---|---|---|---|---|---|
| beat | Step 1 | 70.9 | 65.5 | 51.8 | 79.2 | 52.0 |
| beat | Step 3 (filtered) | 72.0 | 63.7 | 42.5 | 84.9 | 48.0 |
| chunk | Step 1 | 73.0 | 66.7 | 51.8 | 81.6 | 52.6 |
| chunk | Step 3 (filtered) | 74.1 | 65.6 | 45.3 | 85.9 | 50.3 |

- balanced accuracy 차이는 beat ```-1.8%p [-8.2, +5.9]```, chunk ```-1.1%p [-9.0, +7.5]``` 로 **통계적으로 차이가 없습니다.**
- filtered 모델은 무호흡 판단이 더 보수적입니다 (recall ↓, specificity ↑).
- 자세별로는 lay 에서 비슷하거나 조금 좋아졌고, **stand 에서 recall 이 크게 떨어졌습니다** (beat 57.8 → 37.1).
- 즉, 캘브 모델로 학습 데이터를 거르는 방식은 이번 데이터에서 정확도 향상으로 이어지지 않았습니다.
- 캘브 모델은 학습 데이터 선별보다 **사용 시 calibration 품질 확인 → 재측정 안내** 용도로 쓰는 것이 더 효과적입니다 (Step 2 에서 bad 세션 제외 시 정확도 약 +5%p).


## 설치
```bash
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux : source .venv/bin/activate
pip install -r requirements.txt
```
- __*select_train_sessions.py*__ 는 같은 폴더의 __*calib_features.py*__ 를, __*compare_models.py*__ 는 __*beat_accuracy_real_test.py*__ 와 __*chunk_accuracy_real_test.py*__ 를 import 합니다.
- 캘브 모델(```calib_classifier.joblib```)은 Step 2 저장소의 결과를 사용합니다. ```--test_module``` 은 캘브 모델 학습 때와 같은 모듈을 써야 합니다.


## File Directory Summarize
- __*select_train_sessions.py*__ : 캘브 모델로 세션별 calibration 판정 → 학습 세션 선별 → ```train_data_root/```
- __*train_code.py*__ : 무호흡 모델 학습 (Step 1 과 동일)
- __*compare_models.py*__ : final test 셋에서 여러 모델 정확도 비교
- __*calib_features.py*__ : calibration 90초 feature 계산 (Step 2 와 동일)
- __*beat_accuracy_real_test.py*__ / __*chunk_accuracy_real_test.py*__ : 실시간 추론 + beat / chunk 평가 (Step 1 과 동일)
