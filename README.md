# Hinglish Hate Speech Detection

NLP project for detecting hate speech in code-mixed Hinglish (Hindi-English) text.

## Week 10 Update - Baseline Models

### Results
- **Dataset:** TRAC Hinglish (8,894 samples after cleaning)
- **Best Model:** Logistic Regression + TF-IDF
- **Macro F1 Score:** 0.548
- **Accuracy:** 0.559

### Models Implemented
1. **Logistic Regression with TF-IDF**
   - Word-level unigrams and bigrams
   - 5,000 features
   - Balanced class weights
   
2. **SVM with Character N-grams**
   - Character-level 3-5 grams
   - 10,000 features
   - Handles spelling variations in romanized text

### Dataset
- TRAC (Trolling, Aggression and Cyberbullying) dataset
- Three classes: Overtly Aggressive (OAG), Covertly Aggressive (CAG), Non-Aggressive (NAG)
- Preprocessed to handle encoding issues and romanized Hindi

### Setup
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Usage
```bash
python hinglish_taining_LR_SVM.py
```

**Note:** Dataset files (`agr_hi_train.csv`, `agr_hi_dev.csv`) must be placed in the project directory.

### Files
- `hinglish_taining_LR_SVM.py` - Main training script
- `model_results.csv` - Performance summary
- `lr_detailed_results.csv` - Detailed Logistic Regression metrics
- `svm_detailed_results.csv` - Detailed SVM metrics
- `class_distribution.png` - Dataset class distribution
- `confusion_matrix_lr.png` - LR confusion matrix
- `confusion_matrix_svm.png` - SVM confusion matrix
- `model_comparison.png` - Model comparison visualization

### Next Steps
- Fine-tune multilingual BERT (mBERT) and XLM-RoBERTa
- Cross-validation experiments
- HASOC dataset integration
- Error analysis and feature importance study

### Author
Sebastian Michael  
Purdue University  
aleym01@pfw.edu

### Project Report
Full project documentation in ACL format available in course submission.