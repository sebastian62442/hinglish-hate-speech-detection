# Hate Speech Detection in Romanized Hindi (Hinglish)
### A Comparative Study of Transformer Models

NLP project for detecting aggression and hate speech in code-mixed Hinglish (romanized Hindi-English) text using transformer models.

---

## 🎯 Project Overview

This project addresses hate speech detection in **Hinglish** (romanized Hindi-English code-mixed text) through systematic evaluation of classical machine learning and transformer-based approaches. We achieve **state-of-the-art performance** of **0.6309 Macro F1** with Hing-RoBERTa, outperforming prior TRAC benchmarks (0.60-0.64) and general multilingual models.

**Key Finding:** Domain-specific pre-training beats broad multilingual coverage. Hing-RoBERTa (125M params, trained on Hinglish social media) outperforms larger general models like XLM-RoBERTa (278M params) by 5.9%.

---

## 📊 Results

| Model | Macro F1 | Accuracy | F1 (OAG) | F1 (CAG) | F1 (NAG) |
|-------|----------|----------|----------|----------|----------|
| **Hing-RoBERTa** ⭐ | **0.6309** | **0.633** | **0.674** | 0.601 | **0.617** |
| mBERT | 0.596 | 0.614 | 0.655 | 0.606 | 0.526 |
| XLM-RoBERTa | 0.590 | 0.612 | 0.618 | **0.632** | 0.521 |
| MuRIL | 0.490 | 0.496 | 0.534 | 0.471 | 0.466 |
| Logistic Regression | 0.548 | 0.559 | 0.610 | 0.530 | 0.500 |
| SVM (Char n-grams) | 0.543 | 0.565 | 0.610 | 0.540 | 0.490 |

**Highlights:**
- ✅ 15.1% improvement over classical baselines
- ✅ 5.9% improvement over best multilingual model (mBERT)
- ✅ Exceeds prior TRAC SOTA (0.60-0.64 weighted F1)

---

## 🚀 Installation & Setup

Clone repository
git clone https://github.com/sebastian62442/hinglish-hate-speech-detection.git
cd hinglish-hate-speech-detection

Install dependencies
pip install -r requirements.txt

text

**Requirements:**
- Python 3.8+
- PyTorch 2.0
- Transformers 4.35
- scikit-learn 1.3

---

## 💻 Usage

### Baseline Models (CPU)
python hinglish_taining_LR_SVM.py

text
Trains Logistic Regression and SVM baselines. Output: Macro F1 ~0.548

### Transformer Models (GPU Recommended)
mBERT and XLM-RoBERTa
python hinglish_training_mBERT.py --model mbert --epochs 3
python hinglish_training_XLM-RoBERTa.py --model xlm-roberta --epochs 3

text

### Hing-RoBERTa & MuRIL (Google Colab Required)
⚠️ **GPU Required:** Upload `hinglish_training_Hing_Roberta.py` or `hinglish_training_Muril.py` to Google Colab with T4 GPU runtime.

**Why Colab?** These models require GPU for efficient fine-tuning (5-7 min on T4 vs. hours on CPU).

---

## 📊 Dataset

**TRAC 2018:** Hinglish Facebook comments with 3-class aggression labels

| Class | Count | % | Description |
|-------|-------|---|-------------|
| OAG (Overtly Aggressive) | 3,848 | 43.2% | Explicit hate speech |
| CAG (Covertly Aggressive) | 3,612 | 40.6% | Subtle, indirect aggression |
| NAG (Non-Aggressive) | 1,434 | 16.2% | Neutral content |
| **Total** | **8,894** | **100%** | After preprocessing |

**Preprocessing:** 3-stage pipeline removing Unicode corruption, normalizing text (URLs, mentions, emojis), and filtering low-quality samples.

---

## 🔧 Models Evaluated

### Classical Baselines
- **Logistic Regression + TF-IDF:** Word unigrams/bigrams (0.548 F1)
- **SVM + Character N-grams:** Character 3-5 grams for spelling variations (0.543 F1)

### Transformer Models
- **mBERT:** 178M params, 104 languages (0.596 F1)
- **XLM-RoBERTa:** 278M params, improved cross-lingual (0.590 F1)
- **MuRIL:** 237M params, 17 Indic languages (0.490 F1 - domain mismatch)
- **Hing-RoBERTa:** 125M params, Hinglish social media pre-training (0.6309 F1) ⭐

---

## 📈 Key Insights

1. **Domain-Specific Pre-training Wins:** Hing-RoBERTa outperforms larger models because it's trained specifically on romanized Hinglish social media, matching our target domain's spelling variations, code-switching patterns, and informal register.

2. **MuRIL Paradox:** Despite targeting Indian languages, MuRIL fails (0.490 F1) due to domain mismatch—it's trained on formal text, not informal social media trolling.

3. **Complementary Strengths:** Hing-RoBERTa excels at explicit hate (OAG) and neutral content (NAG), while XLM-RoBERTa is best at subtle aggression (CAG). Future ensemble approaches could leverage both.

---

## 📄 Full Paper

Complete analysis available in: `Hate-Speech-Detection-in-Romanized-Hindi_Final_Paper.pdf`

Includes: methodology, experiments, error analysis, and future work directions.

---

## 📧 Contact

**Sebastian Michael**  
Purdue University  
Email: aleym01@pfw.edu  
GitHub: [@sebastian62442](https://github.com/sebastian62442)

---

## 🙏 Acknowledgments

- TRAC shared task organizers for the dataset
- Google Colab for free GPU resources
- HuggingFace for transformer models and libraries
- Purdue University NLP course for project guidance

---

**License:** Academic use only (NLP coursework, Purdue University)