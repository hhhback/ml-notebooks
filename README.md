# ML Notebooks

공부·실험하며 Colab에 남긴 노트북을 주제별로 정리했습니다. 멀티모달(CLIP·KELIP·BLIP-2), 한국어 NLP, LLM 경량화, 확산 모델, PyTorch 기초를 다룹니다.

## 구성

| 폴더 | 내용 |
|---|---|
| multimodal/keclip/ | 한국어 이미지-텍스트 모델 실험 — KELIP 예제, CoCa 멀티모달 학습, BRISQUE 이미지 품질 점수 |
| multimodal/ | CLIP·KELIP 제로샷 분류, KELIP guided diffusion, BLIP-2 PEFT 미세조정·instructed generation, BLIP VQA/ITM·GIT, OFA RefCOCO 추론, K-Fashion 베이스라인 |
| diffusion/ | DeepFloyd IF, Stable Diffusion UI(Colab) |
| nlp/ | Hugging Face 튜토리얼·토큰 분류, TF Transformer 구현, MLM 미세조정, 한국어 BERT 사전학습, KcBERT·KcELECTRA NSMC, Sentence-Transformer 챗봇, FAISS, Mecab |
| nlp/text-classification-2022/ | Sentence-BERT + FAISS 검색과 감성·유형 라벨 분류 학습·추론 실험 |
| korean_search/ | `nlp/text-classification-2022/` 7개 노트북의 SBERT 임베딩·FAISS 검색·kNN/MLP/KLUE 분류 로직을 옮긴 파이썬 패키지 (사용법은 korean_search/README.md) |
| llm/ | Pinecone·LlamaIndex RAG, PEFT LoRA 로드, 양자화 실험, KAN 구현 비교 |
| pytorch-basics/ | PyTorch 빠른 시작(한국어), CS224N PyTorch 튜토리얼, Weights & Biases 연동 |
| misc/ | 회귀 기초, 수업용 일차함수 시각화, 로또 API 수집, 크롤링 등 짧은 실습 |

## 직접 구현 / 튜토리얼 실습 구분

| 구분 | 노트북 |
|---|---|
| 직접 구현 | multimodal/keclip/(CoCa 멀티모달 학습 등), nlp/text-classification-2022/, nlp/transformer_from_scratch_tf, multimodal/BLIP_VQA_ITM_GIT, llm/rag_pinecone_llamaindex, llm/peft_lora_load, nlp/hf_tokenizer_qa, nlp/mecab_konlpy, pytorch-basics/torch_scratch, misc/ |
| 공개 튜토리얼 실습 | multimodal/interacting_with_CLIP·KELIP, KELIP_guided_diffusion, BLIP2_*, OFA_refcoco_inference, k_fashion_baseline, diffusion/, nlp/hf_tutorial·hf_token_classification·hf_how_to_guides, mlm_finetune_tf, korean_bert_pretraining, kcbert_*, kcelectra_nsmc, sentence_transformer_chatbot_ko, faiss_usage, llm/quantization_try, KAN_is_just_MLP, pytorch-basics/(torch_scratch 제외) |

직접 구현한 주요 실험은 본 저장소의 `nlp/text-classification-2022/` 및 `multimodal/keclip/`에 통합 보관되어 있습니다. `korean_search/` 패키지와 `run_search.py` CLI는 `nlp/text-classification-2022/`의 실제 노트북 코드를 옮긴 것이며, Colab 경로를 인자로 바꾸고 설정을 보존했습니다. 설치 버전은 `requirements-korean-search.txt`(MLP는 `-mlp.txt` 추가)를 참고하세요.

## 실행 조건

대부분 Google Colab GPU 런타임과 Google Drive 경로(`/content/drive/...`)를 전제로 합니다. 데이터·모델 가중치는 포함하지 않았습니다. API 키와 토큰은 `<REDACTED>`로 바꿨으므로 실행하려면 본인 키를 넣어야 합니다. 저장된 출력은 당시 실행 기록이며 이번 정리에서 다시 실행하지 않았습니다.

일부 노트북은 공개 튜토리얼(Hugging Face, OpenAI CLIP, KakaoBrain KELIP, Beomi KcBERT/KcELECTRA, Stanford CS224N 등)을 바탕으로 실습한 것이며, 원 저작권은 각 원작자에게 있습니다.
