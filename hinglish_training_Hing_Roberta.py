# ============================================
# HINGLISH HATE SPEECH DETECTION - HING-ROBERTA
# ============================================

#Please run this code on google colab

# Step 1: Install Required Libraries
!pip install transformers datasets scikit-learn torch accelerate -q

# Step 2: Import Libraries
import pandas as pd
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, f1_score, accuracy_score
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from datasets import Dataset
import re
import warnings
warnings.filterwarnings('ignore')

# Check GPU availability
print(f"GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Device: {torch.cuda.get_device_name(0)}")

# ============================================
# Step 3: Load and Preprocess Dataset
# ============================================

# Load dataset (fix header issue)
df = pd.read_csv('agr_hi_train.csv', header=None, names=['id', 'text', 'label'])

print(f"Original dataset shape: {df.shape}")
print(f"\nClass distribution:\n{df['label'].value_counts()}")

# Preprocessing Functions (from your Update 2 paper)
def is_garbage(text):
    """Detect encoding artifacts - remove if <50% readable ASCII chars"""
    if pd.isna(text) or len(str(text).strip()) == 0:
        return True
    text_str = str(text)
    ascii_count = sum(1 for c in text_str if c.isalnum() or c in ' .,!?;:')
    return ascii_count / len(text_str) < 0.5

def clean_text(text):
    """Apply text normalization pipeline"""
    if pd.isna(text):
        return ""

    text = str(text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # Remove user mentions
    text = re.sub(r'@\w+', '', text)

    # Remove hashtag symbols but keep text
    text = re.sub(r'#', '', text)

    # Remove emojis and special characters (keep basic punctuation)
    text = re.sub(r'[^\w\s.,!?;:\'-]', '', text, flags=re.UNICODE)

    # Lowercase
    text = text.lower()

    # Normalize whitespace
    text = ' '.join(text.split())

    return text.strip()

# Apply garbage detection
print("\nApplying garbage detection...")
df['is_garbage'] = df['text'].apply(is_garbage)
df_clean = df[~df['is_garbage']].copy()
print(f"Removed {len(df) - len(df_clean)} garbage samples ({((len(df) - len(df_clean))/len(df)*100):.1f}%)")

# Apply text cleaning
print("Applying text normalization...")
df_clean['text_cleaned'] = df_clean['text'].apply(clean_text)

# Remove very short texts (<5 characters)
df_clean = df_clean[df_clean['text_cleaned'].str.len() >= 5].copy()
print(f"Final dataset shape: {df_clean.shape}")
print(f"\nFinal class distribution:\n{df_clean['label'].value_counts()}")

# ============================================
# Step 4: Prepare Data for Training
# ============================================

# Map labels to integers
label_map = {'OAG': 0, 'CAG': 1, 'NAG': 2}
df_clean['label_id'] = df_clean['label'].map(label_map)

# Train-test split (80-20, stratified, random_seed=42 for reproducibility)
train_df, test_df = train_test_split(
    df_clean[['text_cleaned', 'label_id', 'label']],
    test_size=0.2,
    random_state=42,
    stratify=df_clean['label_id']
)

print(f"\nTrain set size: {len(train_df)}")
print(f"Test set size: {len(test_df)}")
print(f"\nTrain class distribution:\n{train_df['label'].value_counts()}")

# Convert to HuggingFace Dataset format
train_dataset = Dataset.from_pandas(train_df[['text_cleaned', 'label_id']].rename(columns={'text_cleaned': 'text', 'label_id': 'label'}))
test_dataset = Dataset.from_pandas(test_df[['text_cleaned', 'label_id']].rename(columns={'text_cleaned': 'text', 'label_id': 'label'}))

# ============================================
# Step 5: Load Hing-RoBERTa Model & Tokenizer
# ============================================

MODEL_NAME = "l3cube-pune/hing-roberta"
print(f"\nLoading {MODEL_NAME}...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label={0: 'OAG', 1: 'CAG', 2: 'NAG'},
    label2id={'OAG': 0, 'CAG': 1, 'NAG': 2}
)

print(f"Model loaded successfully!")
print(f"Model parameters: {model.num_parameters() / 1e6:.1f}M")

# ============================================
# Step 6: Tokenize Data
# ============================================

def tokenize_function(examples):
    return tokenizer(
        examples['text'],
        padding='max_length',
        truncation=True,
        max_length=128
    )

print("\nTokenizing datasets...")
train_dataset = train_dataset.map(tokenize_function, batched=True)
test_dataset = test_dataset.map(tokenize_function, batched=True)

# Set format for PyTorch
train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

# ============================================
# Step 7: Calculate Class Weights for Imbalance
# ============================================

from sklearn.utils.class_weight import compute_class_weight

class_weights = compute_class_weight(
    'balanced',
    classes=np.unique(train_df['label_id']),
    y=train_df['label_id']
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
print(f"\nClass weights: {class_weights}")

# Custom Trainer with weighted loss (FIXED VERSION)
from torch import nn

class WeightedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits

        # Apply class weights
        loss_fct = nn.CrossEntropyLoss(weight=class_weights_tensor.to(model.device))
        loss = loss_fct(logits, labels)

        return (loss, outputs) if return_outputs else loss

# ============================================
# Step 8: Define Evaluation Metrics
# ============================================

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)

    # Macro F1 (primary metric)
    macro_f1 = f1_score(labels, predictions, average='macro')

    # Accuracy
    accuracy = accuracy_score(labels, predictions)

    # Per-class F1
    f1_per_class = f1_score(labels, predictions, average=None)

    return {
        'macro_f1': macro_f1,
        'accuracy': accuracy,
        'f1_oag': f1_per_class[0],
        'f1_cag': f1_per_class[1],
        'f1_nag': f1_per_class[2]
    }

# ============================================
# Step 9: Training Configuration
# ============================================

training_args = TrainingArguments(
    output_dir='./hing_roberta_results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=100,
    fp16=True,  # Mixed precision training
    logging_dir='./logs',
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model='macro_f1',
    greater_is_better=True,
    save_total_limit=2,
    report_to="none",
    seed=42
)

# ============================================
# Step 10: Initialize Trainer
# ============================================

trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

# ============================================
# Step 11: Train Model
# ============================================

print("\n" + "="*50)
print("Starting Hing-RoBERTa Fine-tuning...")
print("="*50)

train_result = trainer.train()

print("\n" + "="*50)
print("Training Complete!")
print("="*50)
print(f"Training time: {train_result.metrics['train_runtime']:.2f} seconds")
print(f"Training samples/second: {train_result.metrics['train_samples_per_second']:.2f}")

# ============================================
# Step 12: Evaluate on Test Set
# ============================================

print("\n" + "="*50)
print("Evaluating on Test Set...")
print("="*50)

eval_results = trainer.evaluate()

print("\n### HING-ROBERTA RESULTS ###")
print(f"Macro F1: {eval_results['eval_macro_f1']:.4f}")
print(f"Accuracy: {eval_results['eval_accuracy']:.4f}")
print(f"F1 (OAG): {eval_results['eval_f1_oag']:.4f}")
print(f"F1 (CAG): {eval_results['eval_f1_cag']:.4f}")
print(f"F1 (NAG): {eval_results['eval_f1_nag']:.4f}")

# ============================================
# Step 13: Detailed Performance Analysis
# ============================================

# Get predictions
predictions = trainer.predict(test_dataset)
pred_labels = np.argmax(predictions.predictions, axis=-1)
true_labels = predictions.label_ids

# Classification report
print("\n### DETAILED CLASSIFICATION REPORT ###")
target_names = ['OAG', 'CAG', 'NAG']
print(classification_report(true_labels, pred_labels, target_names=target_names, digits=4))

# Confusion matrix
print("\n### CONFUSION MATRIX ###")
cm = confusion_matrix(true_labels, pred_labels)
print("            Predicted")
print("           OAG  CAG  NAG")
for i, label in enumerate(target_names):
    print(f"Actual {label}  {cm[i][0]:3d}  {cm[i][1]:3d}  {cm[i][2]:3d}")

# ============================================
# Step 14: Save Model
# ============================================

print("\n" + "="*50)
print("Saving Model...")
print("="*50)

trainer.save_model('./hing_roberta_final')
tokenizer.save_pretrained('./hing_roberta_final')

print("Model saved to './hing_roberta_final'")

# ============================================
# Step 15: Comparison with Previous Models
# ============================================

print("\n" + "="*50)
print("COMPARISON WITH PREVIOUS MODELS")
print("="*50)

comparison_data = {
    'Model': ['Logistic Regression', 'SVM (Char n-grams)', 'mBERT', 'XLM-RoBERTa', 'Hing-RoBERTa'],
    'Macro F1': [0.548, 0.543, 0.5957, 0.5903, eval_results['eval_macro_f1']],
    'Accuracy': [0.559, 0.565, 0.6138, 0.6116, eval_results['eval_accuracy']],
    'F1_OAG': [0.61, 0.61, 0.6554, 0.6183, eval_results['eval_f1_oag']],
    'F1_CAG': [0.53, 0.54, 0.6062, 0.6318, eval_results['eval_f1_cag']],
    'F1_NAG': [0.50, 0.49, 0.5256, 0.5208, eval_results['eval_f1_nag']]
}

comparison_df = pd.DataFrame(comparison_data)
print(comparison_df.to_string(index=False))

# Calculate improvement over best baseline (mBERT)
improvement = (eval_results['eval_macro_f1'] - 0.5957) / 0.5957 * 100
print(f"\nImprovement over mBERT: {improvement:+.2f}%")

if eval_results['eval_macro_f1'] >= 0.65:
    print("\nTARGET ACHIEVED! Macro F1 >= 0.65")
else:
    print(f"\nTarget progress: {eval_results['eval_macro_f1']/0.65*100:.1f}% towards 0.65 goal")

print("\n" + "="*50)
print("EXPERIMENT COMPLETE!")
print("="*50)
