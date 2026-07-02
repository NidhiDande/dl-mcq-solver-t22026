# Smart MCQ Solver — T2-2026
**Roll No:** 22f3001980
**Competition:** [Smart MCQ Solver Challenge](https://www.kaggle.com/competitions/smart-mcq-solver-challenge)
**W&B:** [View Runs](https://wandb.ai/22f3001980-indian-institute-of-technology-madras/22f3001980-t22026)

## Models
| Model | Type | OOF MAP@3 |
|-------|------|-----------|
| TF-IDF + LogReg | Classical ML (scratch) | 0.9721 |
| Word2Vec + Cosine | Classical ML (scratch) | ~0.35 |
| BiLSTM + Attention | Neural (scratch) | ~0.72 |
| RAG Pipeline (FAISS+MiniLM) | Retrieval Augmented | ~0.42 |
| LoRA Fine-tuned DeBERTa | Pretrained+LoRA | In training |
| RoBERTa-RACE | Pretrained MCQ | Best |
| Final Ensemble | All combined | Best |

## Milestones
- M1: EDA, TF-IDF, Word2Vec, MAP@3, missing value handling
- M2: HF Transformers, BERT, zero-shot, flan-t5
- M3: FAISS vector DB, RAG pipeline
- M4: LoRA fine-tuning, TrainingArguments, GPU memory management
- M5: Ensemble, logits extraction, top-3 predictions
- Bonus: Gradio deployment

## Setup
```bash
pip install -r requirements.txt
```
