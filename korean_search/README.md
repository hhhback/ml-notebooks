# Korean Search: 실제 2022 노트북 모듈화

첨부된 `ml_notebooks_nlp_actual_code.txt`의 7개 노트북을 기준으로 작성했습니다.
사용자가 지정한 `pipeline.p`는 `pipeline.py`로 해석했습니다.
GitHub 저장소에 직접 커밋하거나 원본 노트북을 변경하지 않은 독립 실행 패키지입니다.

## 원본과 연결되는 실행 경로

| 원본 노트북 | CLI | 보존한 계산과 설정 |
| --- | --- | --- |
| 01_sbert_faiss_train | train-mlp / predict --method mlp | 고정 SBERT + 문자수 + 자모길이, Dense 2048/64/softmax, dropout 0.2, Adam 1e-4, 100 epochs, batch 128, validation 0.05 |
| 02_sbert_faiss_experiment | build / search / predict --method knn | SBERT, IndexIDMap(IndexFlatIP), 원시 내적, k=50 다수결 |
| 03_train_label6 | train-transformer --task direct | klue/roberta-large, raw rating labels, 실제 DataLoader batch 16, 실제 epochs 3 |
| 04_train_sentimental | train-transformer --task sentiment | target<3→0, 나머지→1, 출력 2개, 최초 5 epochs 이후 새 optimizer로 최대 10 epochs |
| 05_train_positive | train-transformer --task positive | target<3 제외, 4→0, 나머지→1, 출력 5개, 최대 10 epochs |
| 06_train_negative | train-transformer --task negative | 1→0, 2→1, 나머지 제외, 출력 2개, 최대 10 epochs |
| 07_inference | predict-heads | id, sentimental, positive, native의 세 모델별 원시 예측 |

**원본에 SBERT fine-tuning은 없습니다.** SBERT는 `jhgan/ko-sroberta-multitask`의
사전학습 가중치로 임베딩만 계산합니다. 02 마지막 InputExample은 실제 학습에 사용되지 않습니다.
KLUE 학습은 SBERT/FAISS와 독립적인 실험입니다.

FAISS에는 MLP의 길이 피처를 넣지 않습니다. 임베딩을 추가 L2 정규화하지 않으며,
검색 점수는 코사인 유사도로 표시하지 않습니다. FAISS ID는 CSV id가 아니라 0부터 시작하는 행 위치입니다.
다수결은 원본 `max(set(values), key=values.count)` 그대로이며 거리 가중치나 새로운 동률 규칙을 넣지 않았습니다.
기본 검색 시연 k는 20, 전체 kNN 분류 k는 50입니다. --top-k로 변경할 수 있습니다.

## 파일

| 경로 | 역할 |
| --- | --- |
| korean_search/__init__.py | 공개 클래스와 설정 |
| korean_search/embedder.py | SBERT 임베딩, 원본 길이 피처 |
| korean_search/indexer.py | FAISS 인덱스, 저장/로딩, 검색, 다수결 |
| korean_search/pipeline.py | 데이터 입출력, 검색/MLP, 별도 KLUE 학습/추론 |
| run_search.py | argparse CLI |
| requirements.txt | 검색 및 KLUE용 API 호환 기준 버전 |
| requirements-mlp.txt | TensorFlow MLP 추가 의존성 |

## 설치

Python 3.11의 별도 가상환경을 권장합니다. ZIP을 풀고 이 README와 run_search.py가 있는 폴더에서 실행합니다.

```bash
python -m pip install -r requirements.txt
```

01의 MLP도 사용할 때:

```bash
python -m pip install -r requirements-mlp.txt
```

버전은 최신 버전 묶음이 아니라, 원본 API와 optimizer 계산을 보존하기 위한 호환 기준입니다.
특히 `transformers==4.40.2`의 기존 Hugging Face AdamW를 그대로 사용합니다.
`torch.optim.AdamW`로 교체하지 않았습니다. TensorFlow는 선택 의존성이며,
검색 또는 KLUE 학습에서 import하지 않습니다. TensorFlow 2.15 계열에 맞춰 Python 3.11을 권장합니다.
전체 의존성 설치·실제 모델 동시 실행은 제공 환경에서 검증하지 못했습니다.

최초 실행 시 모델 이름을 지정하면 Hugging Face에서 해당 가중치를 내려받습니다.
`--model`에 이미 받은 로컬 모델 경로를 줄 수도 있습니다. ZIP 자체에는 모델 가중치나 데이터가 없습니다.
`--device`는 SBERT/KLUE 장치입니다. 생략하면 자동 선택하며 `cpu`, `cuda`, `cuda:0` 등을 사용할 수 있습니다.
MLP의 TensorFlow 장치는 TensorFlow 런타임 설정을 따릅니다.
FAISS는 원본 02와 동일하게 CPU 인덱스를 사용합니다.

## 입력 CSV

기본 컬럼은 `reviews`, `target`, `id`입니다.
검색 코퍼스는 target 없이도 만들 수 있고, kNN 및 MLP 학습에는 정수 target이 필요합니다.
추론 CSV는 reviews와 id를 사용합니다. `--text-column`, `--target-column`, `--id-column`으로 변경할 수 있습니다.
학습 때 컬럼명을 바꿨다면 CSV 추론 때에도 해당 옵션을 지정하세요.

CSV는 UTF-8/UTF-8 BOM으로 읽습니다. ID의 선행 0과 본문의 공백·줄바꿈·빈 문자열을 보존합니다.
출력 CSV에는 UTF-8 BOM을 사용합니다. sample_submission을 주면 행수와 ID 순서가 일치해야 합니다.

## 실행 예시

### SBERT + FAISS 구축, 검색, kNN 분류

```bash
python run_search.py build --train-csv data/train.csv --artifact-dir artifacts/search --device cpu
python run_search.py search --artifact-dir artifacts/search --query "배송이 빠르고 제품도 좋아요" --top-k 20 --device cpu
python run_search.py predict --method knn --artifact-dir artifacts/search --test-csv data/test.csv --sample-submission data/sample_submission.csv --output outputs/submission_knn.csv --top-k 50 --device cpu
```

build는 SBERT 가중치 학습이나 FAISS quantizer 학습을 수행하지 않습니다.
사전학습 임베딩을 만들고 Flat 인덱스에 등록합니다.
`artifacts/search`에는 `sbert/`, `index.faiss`, `corpus.json`, `manifest.json`을 저장합니다.
로드 시 저장된 로컬 SBERT snapshot을 사용하므로 학습/검색의 모델이 임의로 바뀌지 않습니다.

### 원본 MLP 학습과 추론

```bash
python run_search.py train-mlp --train-csv data/train.csv --artifact-dir artifacts/mlp --epochs 100 --batch-size 128
python run_search.py predict --method mlp --artifact-dir artifacts/mlp --test-csv data/test.csv --sample-submission data/sample_submission.csv --output outputs/submission_mlp.csv
```

원래 `OneHotEncoder`와 같은 정렬 순서로 클래스 인덱스를 만들고 그 순서를 저장합니다.
원본 데이터의 [1,2,4,5]에서는 argmax 0/1/2/3이 1/2/4/5로 복원됩니다.
자모길이는 각 완성형 한글을 종성 유무와 관계없이 3으로 세며, 이 피처에만 strip을 적용합니다.
문자수는 strip 없이 len(text)를 사용합니다. 길이를 별도로 표준화하지 않습니다.

### 별도 KLUE 실험

```bash
python run_search.py train-transformer --task direct --train-csv data/train.csv --artifact-dir artifacts/direct
python run_search.py train-transformer --task sentiment --train-csv data/train.csv --artifact-dir artifacts/sentiment
python run_search.py train-transformer --task positive --train-csv data/train.csv --artifact-dir artifacts/positive
python run_search.py train-transformer --task negative --train-csv data/train.csv --artifact-dir artifacts/negative
python run_search.py predict-transformer --model-dir artifacts/direct --test-csv data/test.csv --sample-submission data/sample_submission.csv --output outputs/submission_direct.csv
python run_search.py predict-heads --sentiment-dir artifacts/sentiment --positive-dir artifacts/positive --negative-dir artifacts/negative --test-csv data/test.csv --output outputs/heads.csv
```

KLUE 공통 학습률 5e-5, warmup=0, linear schedule, 랜덤 validation split 0.1을 유지합니다.
AdamW의 eps=1e-6, weight_decay=0, betas=(0.9,0.999), correct_bias=True를 명시합니다.
positive의 5개 출력은 의도적으로 그대로 남겼습니다. 추론에서 2/3/4가 나올 가능성을 임의로 제거하지 않습니다.
`predict-transformer`는 선택한 head의 argmax를 반환합니다. sentiment/positive/negative에 사용하면 원시 head 인덱스입니다.
`predict-heads`는 원본에 없는 최종 평점 조합을 만들지 않고 세 예측을 따로 저장합니다.
원본에 있는 `native` 컬럼명도 호환 목적으로 유지합니다.

## 원본에서 명시적으로 수정한 동작

| 항목 | 처리 |
| --- | --- |
| Colab/Drive 경로, drive.mount, !pip, 강제 GPU 0 | 제거하고 CLI 경로 및 런타임 장치 선택으로 대체 |
| 10분할의 나머지 데이터 누락/10행 미만 실패 | 마지막 분할에 나머지 포함. 25,000행처럼 나누어떨어지는 원본 경계는 동일 |
| 길이 피처 reshape(25000, -1) | 실제 데이터 행수 사용 |
| FAISS의 768 고정 | 실제 임베딩 출력 차원 사용. 기본 원본 모델은 768 |
| k가 코퍼스보다 커서 -1 ID가 반환되는 경우 | k를 코퍼스 크기로 제한 |
| 원본 검색 시연의 무작위 행 선택·첫 결과 무조건 생략 | 자유문장 CLI에서는 전체 top-k를 반환. 전체 kNN 분류식은 동일 |
| 03의 num_labels=2와 raw target 1/2/4/5 충돌 | 기본 max(2, max(target)+1)로 계산. 원본 데이터에서는 6. --num-labels로 명시 가능 |
| 03의 validation 이후 train mode 미복귀 | 매 epoch model.train() 호출 |
| 04~06 validation에서 backward/optimizer/scheduler 갱신 | eval/no_grad로 검증하고 가중치·scheduler 갱신 제거 |
| 06에서 early stopping이 없으면 모델 저장 누락 | 항상 마지막 가중치와 tokenizer 저장 |
| 미정의 prediction_list/submit, 깨진 디버그 코드 | 정상 추론 경로를 제공하고 시연용 불완전 셀 제거 |
| 05 seed 호출 이전 import 누락 | seed 1234를 Python/NumPy/Torch 및 split에 적용; MLP도 seed 설정 |

Early stopping은 원본처럼 **마지막 가중치**를 남깁니다. best checkpoint 복원은 추가하지 않았습니다.
validation loss가 같을 때 patience를 초기화하는 원본 동작도 유지합니다.
위 버그 수정, seed 설정, 라이브러리 및 하드웨어 차이 때문에 원본의 수치 결과와 비트 단위 동일성을 주장하지 않습니다.

새 학습/구축 시 artifact-dir는 비어 있거나 새 경로여야 합니다. 기존 인덱스와 모델을 실수로 섞지 않도록 검사합니다.
실행 중 실패해 일부 파일이 남았다면 새 경로를 사용하세요.

## 수행한 검증과 한계

- 전체 Python 문법 검사 및 CLI --help 통과.
- 원본에서 직접 추출한 함수와 모든 완성형 한글 11,172자에 대해 자모길이 결과 일치.
- [1,2,4,5]의 길이 1~5 모든 조합에서 동률을 포함한 다수결 결과 일치.
- 대역 SBERT로 빈 입력, 10행 미만, 나머지 행, 순서, 추가 정규화 없음, float32, 길이 피처 결합 검사.
- 실제 pandas/NumPy로 ID/본문/행순서 보존, 잘못된 제출 ID 순서 거절, 네 task 라벨 변환 검사.
- 대역 MLP로 원래 평점 복원, 대역 KLUE로 raw head 출력과 validation 무학습·매 epoch train mode 복귀 검사.
- 집중 검증 19개 중 16개 통과. 실제 FAISS 3개 검사는 미설치로 건너뜀.
- 실제 SBERT·FAISS·TensorFlow·KLUE 실행 및 모델 정확도/학습시간/GPU 메모리는 검증하지 못함.
- 테스트 대역 결과를 실제 모델 성능이나 실제 라이브러리 실행 검증으로 간주하지 않음.

## API 확인 자료

- [SentenceTransformer encode](https://sbert.net/docs/package_reference/sentence_transformer/model.html)
- [FAISS metric 설명](https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances)
- [Transformers 4.40.2 AdamW](https://huggingface.co/docs/transformers/v4.40.2/en/main_classes/optimizer_schedules)
- [TensorFlow Python 호환표](https://www.tensorflow.org/install/source)
