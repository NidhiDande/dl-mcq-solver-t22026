# DL MCQ Solver — T2-2026
**Roll No:** 22f3001980
**Competition:** Smart MCQ Solver Challenge (Kaggle)

## Models
| Model | Type | OOF MAP@3 |
|-------|------|-----------|
| TF-IDF + LogReg | Classical ML (scratch) | 0.9721 |
| TF-IDF word+char + LogReg | Classical ML (scratch) | 0.9854 |
| Sentence-Transformers MiniLM | Pretrained | - |
| BiLSTM + Attention | Neural (scratch) | ~0.72 |
| **Final Ensemble** | All combined | **Best** |

## Approach
Pairwise formulation: each (question, option) pair → binary classification.
TF-IDF vectorization → Logistic Regression → rank top 3 options.
Ensemble of 3 models with weighted averaging.

## Setup
```bash
pip install -r requirements.txt
```
