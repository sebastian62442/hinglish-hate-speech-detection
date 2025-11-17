import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, confusion_matrix, accuracy_score
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
from torch.utils.data import Dataset
import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("HINGLISH HATE SPEECH DETECTION - mBERT (FAST CPU VERSION)")
print("=" * 80)

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n✓ Device: {device}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
else:
    print("✓ Using CPU - Optimized for faster training")

# ============================================================================
# STEP 1: LOAD TRAC DATA
# ============================================================================
print("\n[1/8] Loading TRAC dataset...")

try:
    df = pd.read_csv('agr_hi_train.csv',
                     encoding='utf-8',
                     header=None,
                     names=['id', 'text', 'label'],
                     on_bad_lines='skip',
                     engine='python',
                     quotechar='"',
                     escapechar='\\')
    print(f"✓ Dataset loaded: {len(df)} samples")

except FileNotFoundError:
    print("ERROR: Dataset file not found!")
    print("Please place 'agr_hi_train.csv' in the same folder")
    exit()
except Exception as e:
    print(f"ERROR: {e}")
    print("\nTrying alternative method...")

    import csv
    data = []
    with open('agr_hi_train.csv', 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                id_val = row[0]
                label = row[-1].strip()
                text = ','.join(row[1:-1])
                data.append([id_val, text, label])

    df = pd.DataFrame(data, columns=['id', 'text', 'label'])
    print(f"✓ Dataset loaded (alternative method): {len(df)} samples")

# ============================================================================
# STEP 2: CLEAN GARBAGE DATA
# ============================================================================
print("\n[2/8] Cleaning garbage data...")

df = df.dropna()
print(f"✓ After removing NaN: {len(df)} samples")

valid_labels = ['OAG', 'CAG', 'NAG']
df = df[df['label'].isin(valid_labels)]
print(f"✓ After filtering valid labels: {len(df)} samples")

df = df[df['text'].str.len() > 10]
print(f"✓ After removing short text: {len(df)} samples")

def has_excessive_garbage(text):
    readable_chars = len(re.findall(r'[a-zA-Z0-9\s\.\,\!\?]', str(text)))
    total_chars = len(str(text))
    if total_chars == 0:
        return True
    readable_ratio = readable_chars / total_chars
    return readable_ratio < 0.5

df['is_garbage'] = df['text'].apply(has_excessive_garbage)
garbage_count = df['is_garbage'].sum()
print(f"✓ Found {garbage_count} rows with excessive garbage characters")

df = df[df['is_garbage'] == False]
df = df.drop('is_garbage', axis=1)
print(f"✓ After removing garbage: {len(df)} samples")

print("\nClass distribution:")
print(df['label'].value_counts())

# ============================================================================
# STEP 3: TEXT PREPROCESSING
# ============================================================================
print("\n[3/8] Preprocessing text...")

def clean_hinglish_text(text):
    text = str(text)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#(\w+)', r'\1', text)
    text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\-]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.lower()
    text = text.strip()
    return text

df['cleaned_text'] = df['text'].apply(clean_hinglish_text)
print("✓ Text preprocessing complete")

df = df[df['cleaned_text'].str.len() > 5]
print(f"✓ After removing short cleaned text: {len(df)} samples")

print("\nExample transformations:")
for i in range(min(2, len(df))):
    print(f"\nBefore: {df['text'].iloc[i][:70]}")
    print(f"After:  {df['cleaned_text'].iloc[i][:70]}")

df[['id', 'text', 'cleaned_text', 'label']].to_csv('processed_data_mbert_fast.csv', index=False)
print("\n✓ Processed data saved to 'processed_data_mbert_fast.csv'")

# ============================================================================
# STEP 4: CREATE LABEL MAPPING AND TRAIN-TEST SPLIT
# ============================================================================
print("\n[4/8] Creating label mapping and splitting data...")

label2id = {'OAG': 0, 'CAG': 1, 'NAG': 2}
id2label = {0: 'OAG', 1: 'CAG', 2: 'NAG'}

print(f"✓ Label mapping: {label2id}")

df['label_id'] = df['label'].map(label2id)

X = df['cleaned_text'].values
y = df['label_id'].values

# 80-20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print(f"✓ Training set: {len(X_train)} samples")
print(f"✓ Test set: {len(X_test)} samples")

print("\nTrain set distribution:")
unique, counts = np.unique(y_train, return_counts=True)
for label_id, count in zip(unique, counts):
    print(f"  {id2label[label_id]}: {count} samples")

# ============================================================================
# STEP 5: LOAD mBERT TOKENIZER AND TOKENIZE (OPTIMIZED)
# ============================================================================
print("\n[5/8] Loading mBERT tokenizer and tokenizing text...")

tokenizer = BertTokenizer.from_pretrained('bert-base-multilingual-cased')
print("✓ mBERT tokenizer loaded: bert-base-multilingual-cased")

# OPTIMIZED: Shorter max length for faster processing
MAX_LENGTH = 64  # Reduced from 128 to 64
print(f"\n✓ Tokenizing with max_length={MAX_LENGTH} (optimized for speed)...")

train_encodings = tokenizer(
    list(X_train),
    truncation=True,
    padding=True,
    max_length=MAX_LENGTH,
    return_tensors='pt'
)

test_encodings = tokenizer(
    list(X_test),
    truncation=True,
    padding=True,
    max_length=MAX_LENGTH,
    return_tensors='pt'
)

print("✓ Tokenization complete")
print(f"✓ Train encodings shape: {train_encodings['input_ids'].shape}")
print(f"✓ Test encodings shape: {test_encodings['input_ids'].shape}")

# ============================================================================
# STEP 6: CREATE PYTORCH DATASET
# ============================================================================
print("\n[6/8] Creating PyTorch datasets...")

class HinglishDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)

train_dataset = HinglishDataset(train_encodings, y_train)
test_dataset = HinglishDataset(test_encodings, y_test)

print(f"✓ Train dataset created: {len(train_dataset)} samples")
print(f"✓ Test dataset created: {len(test_dataset)} samples")

# ============================================================================
# STEP 7: LOAD mBERT MODEL AND FINE-TUNE (OPTIMIZED)
# ============================================================================
print("\n[7/8] Loading mBERT model and starting fine-tuning...")

model = BertForSequenceClassification.from_pretrained(
    'bert-base-multilingual-cased',
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

print("✓ mBERT model loaded")
print(f"✓ Model parameters: {model.num_parameters():,}")

# OPTIMIZED TRAINING ARGUMENTS FOR FASTER CPU TRAINING
training_args = TrainingArguments(
    output_dir='./results_mbert_fast',
    num_train_epochs=1,  # ← REDUCED: 1 epoch instead of 3
    per_device_train_batch_size=8,  # ← REDUCED: smaller batch
    per_device_eval_batch_size=16,  # ← REDUCED: smaller batch
    learning_rate=5e-5,  # ← INCREASED: faster learning
    weight_decay=0.01,
    warmup_steps=50,  # ← REDUCED: fewer warmup steps
    logging_dir='./logs_fast',
    logging_steps=100,  # ← REDUCED: log less frequently
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    seed=42,
    fp16=False,  # Keep False for CPU
    dataloader_num_workers=0,  # ← CPU stability
    report_to="none",
    save_total_limit=1,  # ← Save only best model
    gradient_accumulation_steps=2  # ← Simulate larger batch size
)

print("\n✓ Optimized training arguments for CPU:")
print(f"  Epochs: {training_args.num_train_epochs} (reduced for speed)")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Train batch size: {training_args.per_device_train_batch_size}")
print(f"  Max sequence length: {MAX_LENGTH} (reduced for speed)")
print(f"  Estimated time: 30-45 minutes on CPU")

# Compute metrics
def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)

    macro_f1 = f1_score(labels, predictions, average='macro')
    f1_per_class = f1_score(labels, predictions, average=None)
    accuracy = accuracy_score(labels, predictions)

    return {
        'f1_macro': macro_f1,
        'accuracy': accuracy,
        'f1_oag': f1_per_class[0],
        'f1_cag': f1_per_class[1],
        'f1_nag': f1_per_class[2]
    }

# Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics
)

print("\n✓ Trainer created")
print("\n" + "=" * 80)
print("STARTING TRAINING (OPTIMIZED FOR CPU)...")
print("This will take approximately 30-45 minutes")
print("=" * 80)

# Start training
import time
start_time = time.time()

train_result = trainer.train()

end_time = time.time()
training_time = (end_time - start_time) / 60  # Convert to minutes

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)

print(f"\n✓ Training time: {training_time:.1f} minutes")
print(f"✓ Samples per second: {train_result.metrics['train_samples_per_second']:.2f}")

# ============================================================================
# STEP 8: EVALUATE AND SAVE RESULTS
# ============================================================================
print("\n[8/8] Evaluating model and saving results...")

eval_results = trainer.evaluate()

print("\n" + "=" * 80)
print("mBERT MODEL RESULTS (FAST CPU VERSION)")
print("=" * 80)

print(f"\n*** Macro F1 Score: {eval_results['eval_f1_macro']:.4f} ***")
print(f"*** Accuracy: {eval_results['eval_accuracy']:.4f} ***")

print(f"\nPer-class F1 Scores:")
print(f"  OAG (Overtly Aggressive): {eval_results['eval_f1_oag']:.4f}")
print(f"  CAG (Covertly Aggressive): {eval_results['eval_f1_cag']:.4f}")
print(f"  NAG (Non-Aggressive): {eval_results['eval_f1_nag']:.4f}")

# Get predictions
predictions = trainer.predict(test_dataset)
y_pred = np.argmax(predictions.predictions, axis=1)

print("\n" + "=" * 80)
print("DETAILED CLASSIFICATION REPORT")
print("=" * 80)
print(classification_report(y_test, y_pred, target_names=['OAG', 'CAG', 'NAG']))

# Save results
results_dict = {
    'Model': 'mBERT-Fast-CPU',
    'Training_Time_Minutes': training_time,
    'Epochs': 1,
    'Max_Length': MAX_LENGTH,
    'Batch_Size': 8,
    'Macro_F1': eval_results['eval_f1_macro'],
    'Accuracy': eval_results['eval_accuracy'],
    'F1_OAG': eval_results['eval_f1_oag'],
    'F1_CAG': eval_results['eval_f1_cag'],
    'F1_NAG': eval_results['eval_f1_nag']
}

results_df = pd.DataFrame([results_dict])
results_df.to_csv('mbert_fast_results.csv', index=False)
print("\n✓ Results saved to 'mbert_fast_results.csv'")

# Save detailed report
report_dict = classification_report(y_test, y_pred, target_names=['OAG', 'CAG', 'NAG'], output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv('mbert_fast_detailed_report.csv')
print("✓ Detailed report saved to 'mbert_fast_detailed_report.csv'")

# Create confusion matrix
print("\n✓ Creating confusion matrix...")
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['OAG', 'CAG', 'NAG'],
            yticklabels=['OAG', 'CAG', 'NAG'],
            annot_kws={'size': 14})
plt.title('mBERT (Fast CPU) - Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('mbert_fast_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: mbert_fast_confusion_matrix.png")
plt.close()

# Save model
print("\n✓ Saving fine-tuned model...")
model.save_pretrained('./mbert_hinglish_fast_model')
tokenizer.save_pretrained('./mbert_hinglish_fast_model')
print("✓ Model saved to './mbert_hinglish_fast_model'")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

print(f"\nDataset: TRAC Hinglish (after cleaning)")
print(f"Total samples: {len(df)}")
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

print(f"\nOptimizations Applied:")
print(f"  ✓ Epochs: 1 (instead of 3)")
print(f"  ✓ Max sequence length: 64 (instead of 128)")
print(f"  ✓ Batch size: 8 (instead of 16)")
print(f"  ✓ Higher learning rate: 5e-5 (instead of 2e-5)")

print(f"\nTraining Time: {training_time:.1f} minutes")

print(f"\nPerformance:")
print(f"  Macro F1: {eval_results['eval_f1_macro']:.4f}")
print(f"  Accuracy: {eval_results['eval_accuracy']:.4f}")
print(f"  OAG F1: {eval_results['eval_f1_oag']:.4f}")
print(f"  CAG F1: {eval_results['eval_f1_cag']:.4f}")
print(f"  NAG F1: {eval_results['eval_f1_nag']:.4f}")

print("\n✓ All files generated:")
print("  - processed_data_mbert_fast.csv")
print("  - mbert_fast_results.csv")
print("  - mbert_fast_detailed_report.csv")
print("  - mbert_fast_confusion_matrix.png")
print("  - ./mbert_hinglish_fast_model/ (fine-tuned model)")

print("\n✓ FAST CPU training complete!")
print("✓ Expected Macro F1: 0.60-0.63 (vs 0.65-0.68 for full 3-epoch training)")
print("✓ Training time: 30-45 minutes (vs 2-3 hours for full training)")

print("\n" + "=" * 80)
