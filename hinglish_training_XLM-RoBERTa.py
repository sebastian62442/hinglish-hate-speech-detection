import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, confusion_matrix, accuracy_score
from transformers import (
    XLMRobertaTokenizer,  # ← CHANGED for XLM-RoBERTa
    XLMRobertaForSequenceClassification,  # ← CHANGED for XLM-RoBERTa
    Trainer,
    TrainingArguments,
    EarlyStoppingCallback
)
from torch.utils.data import Dataset
import warnings

warnings.filterwarnings('ignore')

print("=" * 80)
print("HINGLISH HATE SPEECH DETECTION - XLM-RoBERTa FINE-TUNING")
print("=" * 80)

# Check device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"\n✓ Device: {device}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
else:
    print("✓ Using CPU (training will be slower)")

# ============================================================================
# STEP 1: LOAD TRAC DATA (SAME AS mBERT)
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

print(f"\nFirst few rows:")
print(df.head(3))

# ============================================================================
# STEP 2: CLEAN GARBAGE DATA (SAME AS mBERT)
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
# STEP 3: TEXT PREPROCESSING (SAME AS mBERT)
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

df[['id', 'text', 'cleaned_text', 'label']].to_csv('processed_data_xlmroberta.csv', index=False)
print("\n✓ Processed data saved to 'processed_data_xlmroberta.csv'")

# ============================================================================
# STEP 4: CREATE LABEL MAPPING AND TRAIN-TEST SPLIT (SAME SPLIT)
# ============================================================================
print("\n[4/8] Creating label mapping and splitting data...")

label2id = {'OAG': 0, 'CAG': 1, 'NAG': 2}
id2label = {0: 'OAG', 1: 'CAG', 2: 'NAG'}

print(f"✓ Label mapping: {label2id}")

df['label_id'] = df['label'].map(label2id)

X = df['cleaned_text'].values
y = df['label_id'].values

# SAME 80-20 stratified split with SAME random_state for fair comparison
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42  # ← SAME as mBERT for direct comparison
)

print(f"✓ Training set: {len(X_train)} samples")
print(f"✓ Test set: {len(X_test)} samples")

print("\nTrain set distribution:")
unique, counts = np.unique(y_train, return_counts=True)
for label_id, count in zip(unique, counts):
    print(f"  {id2label[label_id]}: {count} samples")

# ============================================================================
# STEP 5: LOAD XLM-RoBERTa TOKENIZER AND TOKENIZE
# ============================================================================
print("\n[5/8] Loading XLM-RoBERTa tokenizer and tokenizing text...")

# Load XLM-RoBERTa tokenizer (improved multilingual model)
tokenizer = XLMRobertaTokenizer.from_pretrained('xlm-roberta-base')
print("✓ XLM-RoBERTa tokenizer loaded: xlm-roberta-base")
print(f"✓ Vocabulary size: {len(tokenizer)}")

# Same tokenization parameters as mBERT
MAX_LENGTH = 128

print(f"\n✓ Tokenizing with max_length={MAX_LENGTH}...")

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

# Show example tokenization
example_text = X_train[0]
example_tokens = tokenizer.tokenize(example_text)
print(f"\nExample tokenization:")
print(f"Text: {example_text[:80]}")
print(f"Tokens: {example_tokens[:15]}...")
print(f"Number of tokens: {len(example_tokens)}")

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
# STEP 7: LOAD XLM-RoBERTa MODEL AND FINE-TUNE
# ============================================================================
print("\n[7/8] Loading XLM-RoBERTa model and starting fine-tuning...")

# Load XLM-RoBERTa for sequence classification
model = XLMRobertaForSequenceClassification.from_pretrained(
    'xlm-roberta-base',
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

print("✓ XLM-RoBERTa model loaded")
print(f"✓ Model parameters: {model.num_parameters():,}")
print(f"✓ Number of labels: {model.config.num_labels}")

# SAME training arguments as mBERT for fair comparison
training_args = TrainingArguments(
    output_dir='./results_xlmroberta',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    warmup_steps=100,
    logging_dir='./logs_xlmroberta',
    logging_steps=50,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1_macro",
    greater_is_better=True,
    seed=42,
    fp16=torch.cuda.is_available(),
    report_to="none"
)

print("\n✓ Training arguments:")
print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Train batch size: {training_args.per_device_train_batch_size}")
print(f"  Same hyperparameters as mBERT for fair comparison")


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
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
)

print("\n✓ Trainer created")
print("\n" + "=" * 80)
print("STARTING TRAINING...")
print("=" * 80)

# Start training
import time

start_time = time.time()

train_result = trainer.train()

end_time = time.time()
training_time = (end_time - start_time) / 60

print("\n" + "=" * 80)
print("TRAINING COMPLETE!")
print("=" * 80)

print(f"\n✓ Training time: {training_time:.2f} minutes")
print(f"✓ Samples per second: {train_result.metrics['train_samples_per_second']:.2f}")

# ============================================================================
# STEP 8: EVALUATE AND SAVE RESULTS
# ============================================================================
print("\n[8/8] Evaluating model and saving results...")

eval_results = trainer.evaluate()

print("\n" + "=" * 80)
print("XLM-RoBERTa MODEL RESULTS")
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
    'Model': 'XLM-RoBERTa-base',
    'Training_Time_Minutes': training_time,
    'Macro_F1': eval_results['eval_f1_macro'],
    'Accuracy': eval_results['eval_accuracy'],
    'F1_OAG': eval_results['eval_f1_oag'],
    'F1_CAG': eval_results['eval_f1_cag'],
    'F1_NAG': eval_results['eval_f1_nag']
}

results_df = pd.DataFrame([results_dict])
results_df.to_csv('xlmroberta_results.csv', index=False)
print("\n✓ Results saved to 'xlmroberta_results.csv'")

# Save detailed report
report_dict = classification_report(y_test, y_pred, target_names=['OAG', 'CAG', 'NAG'], output_dict=True)
report_df = pd.DataFrame(report_dict).transpose()
report_df.to_csv('xlmroberta_detailed_report.csv')
print("✓ Detailed report saved to 'xlmroberta_detailed_report.csv'")

# Create confusion matrix
print("\n✓ Creating confusion matrix...")
plt.figure(figsize=(10, 8))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', cbar=True,
            xticklabels=['OAG', 'CAG', 'NAG'],
            yticklabels=['OAG', 'CAG', 'NAG'],
            annot_kws={'size': 14})
plt.title('XLM-RoBERTa - Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('xlmroberta_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ Saved: xlmroberta_confusion_matrix.png")
plt.close()

# Save model
print("\n✓ Saving fine-tuned model...")
model.save_pretrained('./xlmroberta_hinglish_model')
tokenizer.save_pretrained('./xlmroberta_hinglish_model')
print("✓ Model saved to './xlmroberta_hinglish_model'")

# ============================================================================
# COMPARISON WITH mBERT
# ============================================================================
print("\n" + "=" * 80)
print("COMPARISON: XLM-RoBERTa vs mBERT")
print("=" * 80)

mbert_f1 = 0.5957  # Your mBERT result
xlm_f1 = eval_results['eval_f1_macro']
improvement = xlm_f1 - mbert_f1
improvement_pct = (improvement / mbert_f1) * 100

print(f"\nmBERT Macro F1:        {mbert_f1:.4f}")
print(f"XLM-RoBERTa Macro F1:  {xlm_f1:.4f}")
print(f"Absolute Improvement:  {improvement:+.4f}")
print(f"Relative Improvement:  {improvement_pct:+.2f}%")

if xlm_f1 > mbert_f1:
    print(f"\n✓ XLM-RoBERTa OUTPERFORMS mBERT! 🎉")
elif xlm_f1 > mbert_f1 - 0.005:
    print(f"\n≈ XLM-RoBERTa performs similarly to mBERT")
else:
    print(f"\n✓ mBERT still the best model")

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

print(f"\nDataset: TRAC Hinglish (after cleaning)")
print(f"Total samples: {len(df)}")
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"Split: 80-20 (stratified, random_state=42)")

print(f"\nModel: XLM-RoBERTa-base")
print(f"Parameters: {model.num_parameters():,}")
print(f"Training time: {training_time:.2f} minutes")

print(f"\nPerformance:")
print(f"  Macro F1: {eval_results['eval_f1_macro']:.4f}")
print(f"  Accuracy: {eval_results['eval_accuracy']:.4f}")
print(f"  OAG F1: {eval_results['eval_f1_oag']:.4f}")
print(f"  CAG F1: {eval_results['eval_f1_cag']:.4f}")
print(f"  NAG F1: {eval_results['eval_f1_nag']:.4f}")

print("\n✓ All files generated:")
print("  - processed_data_xlmroberta.csv")
print("  - xlmroberta_results.csv")
print("  - xlmroberta_detailed_report.csv")
print("  - xlmroberta_confusion_matrix.png")
print("  - ./xlmroberta_hinglish_model/ (fine-tuned model)")

print("\n✓ XLM-RoBERTa training complete!")
print("✓ Same preprocessing and split as mBERT for fair comparison")
print("✓ Ready to compare results!")
print("✓ Next: Try Hing-RoBERTa for potential further improvement")

print("\n" + "=" * 80)
