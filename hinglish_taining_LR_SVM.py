"""
Complete code for Hinglish Hate Speech Detection - TRAC Dataset
Week 10 Project Update

Run this script after placing TRAC dataset file in the same folder
"""

import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, f1_score, confusion_matrix, accuracy_score
import warnings
warnings.filterwarnings('ignore')

print("=" * 60)
print("HINGLISH HATE SPEECH DETECTION - BASELINE MODELS")
print("=" * 60)

# ============================================================================
# STEP 1: LOAD TRAC DATA
# ============================================================================
print("\n[1/7] Loading TRAC dataset...")

# TRAC dataset format: CSV with 3 columns
# Column 1: ID (facebook_corpus_msr_XXXXX)
# Column 2: Text (Hinglish comment with possible line breaks and quotes)
# Column 3: Label (OAG/CAG/NAG)

print("Reading CSV file...")

try:
    # Read CSV properly - handles quotes and line breaks in text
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
    print("Make sure the filename is exactly: agr_hi_train.csv")
    exit()
except Exception as e:
    print(f"ERROR: {e}")
    print("\nTrying alternative method...")

    # Alternative: manual CSV parsing
    import csv
    data = []
    with open('agr_hi_train.csv', 'r', encoding='utf-8', errors='ignore') as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 3:
                # Sometimes text column might have commas, so join middle parts
                id_val = row[0]
                label = row[-1].strip()
                text = ','.join(row[1:-1])
                data.append([id_val, text, label])

    df = pd.DataFrame(data, columns=['id', 'text', 'label'])
    print(f"✓ Dataset loaded (alternative method): {len(df)} samples")

print(f"\nFirst few rows:")
print(df.head())

# ============================================================================
# STEP 2: CLEAN GARBAGE DATA
# ============================================================================
print("\n[2/7] Cleaning garbage data...")

# Remove rows with missing values
df = df.dropna()
print(f"✓ After removing NaN: {len(df)} samples")

# Keep only valid labels (OAG, CAG, NAG)
valid_labels = ['OAG', 'CAG', 'NAG']
df = df[df['label'].isin(valid_labels)]
print(f"✓ After filtering valid labels: {len(df)} samples")

# Remove rows where text is too short (likely garbage)
df = df[df['text'].str.len() > 10]
print(f"✓ After removing short text: {len(df)} samples")

# Remove rows with excessive special characters (likely encoding issues)
def has_excessive_garbage(text):
    """Check if text has too many special/garbage characters"""
    # Count readable characters (letters, numbers, basic punctuation)
    readable_chars = len(re.findall(r'[a-zA-Z0-9\s\.\,\!\?]', str(text)))
    total_chars = len(str(text))

    if total_chars == 0:
        return True

    # If less than 50% readable, consider it garbage
    readable_ratio = readable_chars / total_chars
    return readable_ratio < 0.5

df['is_garbage'] = df['text'].apply(has_excessive_garbage)
garbage_count = df['is_garbage'].sum()
print(f"✓ Found {garbage_count} rows with excessive garbage characters")

# Keep only non-garbage rows
df = df[df['is_garbage'] == False]
df = df.drop('is_garbage', axis=1)
print(f"✓ After removing garbage: {len(df)} samples")

# Check class distribution
print("\nClass distribution:")
print(df['label'].value_counts())
print(f"\nClass distribution (%):")
print(df['label'].value_counts(normalize=True) * 100)

# Show example of each class
print("\nExample from each class:")
for label in valid_labels:
    examples = df[df['label'] == label]
    if len(examples) > 0:
        example = examples.iloc[0]['text']
        print(f"\n{label}: {example[:100]}")
    else:
        print(f"\n{label}: No examples found")

# ============================================================================
# STEP 3: TEXT PREPROCESSING
# ============================================================================
print("\n[3/7] Preprocessing text...")

def clean_hinglish_text(text):
    """Clean Hinglish text while handling encoding issues"""
    # Convert to string
    text = str(text)

    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)

    # Remove user mentions
    text = re.sub(r'@\w+', '', text)

    # Remove hashtags (keep the word)
    text = re.sub(r'#(\w+)', r'\1', text)

    # Remove emojis and special unicode characters (garbage encoding)
    # Keep only: letters (English + common Hindi transliterations), numbers, spaces, basic punctuation
    text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\-]', ' ', text)

    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)

    # Lowercase
    text = text.lower()

    # Remove leading/trailing whitespace
    text = text.strip()

    return text

# Apply preprocessing
df['cleaned_text'] = df['text'].apply(clean_hinglish_text)
print("✓ Text preprocessing complete")

# Remove rows where cleaned text is too short
df = df[df['cleaned_text'].str.len() > 5]
print(f"✓ After removing short cleaned text: {len(df)} samples")

# Show example transformation
print("\nExample transformations:")
for i in range(min(3, len(df))):
    print(f"\nBefore: {df['text'].iloc[i][:80]}")
    print(f"After:  {df['cleaned_text'].iloc[i][:80]}")

# Save processed data
df[['id', 'text', 'cleaned_text', 'label']].to_csv('processed_data.csv', index=False)
print("\n✓ Processed data saved to 'processed_data.csv'")

# Final class distribution
print("\nFinal class distribution:")
print(df['label'].value_counts())

# ============================================================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================================================
print("\n[4/7] Splitting data...")

X = df['cleaned_text']
y = df['label']

# Stratified split to maintain class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print(f"✓ Training set: {len(X_train)} samples")
print(f"✓ Test set: {len(X_test)} samples")

# ============================================================================
# STEP 5: MODEL 1 - LOGISTIC REGRESSION WITH TF-IDF
# ============================================================================
print("\n[5/7] Training Model 1: Logistic Regression + TF-IDF...")

# TF-IDF vectorization (word-level)
tfidf_word = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),  # unigrams and bigrams
    min_df=2  # ignore terms that appear in less than 2 documents
)

X_train_tfidf = tfidf_word.fit_transform(X_train)
X_test_tfidf = tfidf_word.transform(X_test)

print(f"✓ TF-IDF features: {X_train_tfidf.shape[1]} features")

# Train Logistic Regression
lr_model = LogisticRegression(
    class_weight='balanced',  # handles class imbalance
    max_iter=1000,
    random_state=42,
    solver='lbfgs'
)

lr_model.fit(X_train_tfidf, y_train)
print("✓ Logistic Regression trained")

# Predictions
y_pred_lr = lr_model.predict(X_test_tfidf)

# Evaluation
print("\n" + "=" * 60)
print("MODEL 1 RESULTS: Logistic Regression + TF-IDF")
print("=" * 60)
print(classification_report(y_test, y_pred_lr, target_names=['CAG', 'NAG', 'OAG']))

lr_macro_f1 = f1_score(y_test, y_pred_lr, average='macro')
lr_accuracy = accuracy_score(y_test, y_pred_lr)
print(f"\n*** Macro F1 Score: {lr_macro_f1:.4f} ***")
print(f"*** Accuracy: {lr_accuracy:.4f} ***")

# ============================================================================
# STEP 6: MODEL 2 - SVM WITH CHARACTER N-GRAMS
# ============================================================================
print("\n[6/7] Training Model 2: SVM + Character n-grams...")

# Character-level TF-IDF (great for handling spelling variations in Hinglish)
tfidf_char = TfidfVectorizer(
    analyzer='char',
    ngram_range=(3, 5),  # 3-5 character n-grams
    max_features=10000,
    min_df=2
)

X_train_char = tfidf_char.fit_transform(X_train)
X_test_char = tfidf_char.transform(X_test)

print(f"✓ Character n-gram features: {X_train_char.shape[1]} features")

# Train SVM
svm_model = LinearSVC(
    class_weight='balanced',
    max_iter=2000,
    random_state=42,
    dual=False  # recommended when n_samples > n_features
)

svm_model.fit(X_train_char, y_train)
print("✓ SVM trained")

# Predictions
y_pred_svm = svm_model.predict(X_test_char)

# Evaluation
print("\n" + "=" * 60)
print("MODEL 2 RESULTS: SVM + Character N-grams")
print("=" * 60)
print(classification_report(y_test, y_pred_svm, target_names=['CAG', 'NAG', 'OAG']))

svm_macro_f1 = f1_score(y_test, y_pred_svm, average='macro')
svm_accuracy = accuracy_score(y_test, y_pred_svm)
print(f"\n*** Macro F1 Score: {svm_macro_f1:.4f} ***")
print(f"*** Accuracy: {svm_accuracy:.4f} ***")

# ============================================================================
# STEP 7: SAVE RESULTS AND VISUALIZATIONS
# ============================================================================
print("\n[7/7] Saving results and creating visualizations...")

# Create results summary
results_summary = {
    'Model': ['Logistic Regression (TF-IDF)', 'SVM (Character n-grams)'],
    'Macro F1': [lr_macro_f1, svm_macro_f1],
    'Accuracy': [lr_accuracy, svm_accuracy]
}

results_df = pd.DataFrame(results_summary)
results_df.to_csv('model_results.csv', index=False)
print("✓ Results saved to 'model_results.csv'")

# Get detailed classification reports
lr_report = classification_report(y_test, y_pred_lr, target_names=['CAG', 'NAG', 'OAG'], output_dict=True)
svm_report = classification_report(y_test, y_pred_svm, target_names=['CAG', 'NAG', 'OAG'], output_dict=True)

pd.DataFrame(lr_report).transpose().to_csv('lr_detailed_results.csv')
pd.DataFrame(svm_report).transpose().to_csv('svm_detailed_results.csv')
print("✓ Detailed results saved")

# Set style for plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# 1. Class Distribution
plt.figure(figsize=(10, 6))
class_counts = df['label'].value_counts()
colors_dist = ['#e74c3c', '#3498db', '#2ecc71']
class_counts.plot(kind='bar', color=colors_dist)
plt.title('TRAC Dataset - Class Distribution', fontsize=16, fontweight='bold')
plt.xlabel('Aggression Level', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.xticks(rotation=0)
# Add value labels on bars
for i, v in enumerate(class_counts):
    plt.text(i, v + 50, str(v), ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
print("✓ Saved: class_distribution.png")
plt.close()

# 2. Confusion Matrix - Logistic Regression
plt.figure(figsize=(8, 6))
cm_lr = confusion_matrix(y_test, y_pred_lr, labels=['OAG', 'CAG', 'NAG'])
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['OAG', 'CAG', 'NAG'],
            yticklabels=['OAG', 'CAG', 'NAG'])
plt.title('Logistic Regression - Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix_lr.png', dpi=300, bbox_inches='tight')
print("✓ Saved: confusion_matrix_lr.png")
plt.close()

# 3. Confusion Matrix - SVM
plt.figure(figsize=(8, 6))
cm_svm = confusion_matrix(y_test, y_pred_svm, labels=['OAG', 'CAG', 'NAG'])
sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Greens', cbar=True,
            xticklabels=['OAG', 'CAG', 'NAG'],
            yticklabels=['OAG', 'CAG', 'NAG'])
plt.title('SVM - Confusion Matrix', fontsize=16, fontweight='bold')
plt.ylabel('True Label', fontsize=12)
plt.xlabel('Predicted Label', fontsize=12)
plt.tight_layout()
plt.savefig('confusion_matrix_svm.png', dpi=300, bbox_inches='tight')
print("✓ Saved: confusion_matrix_svm.png")
plt.close()

# 4. Model Comparison
plt.figure(figsize=(10, 6))
models = ['Logistic Regression', 'SVM']
macro_f1_scores = [lr_macro_f1, svm_macro_f1]
colors = ['steelblue', 'forestgreen']

bars = plt.bar(models, macro_f1_scores, color=colors, alpha=0.7, edgecolor='black')
plt.title('Model Comparison: Macro F1 Score', fontsize=16, fontweight='bold')
plt.ylabel('Macro F1 Score', fontsize=12)
plt.ylim(0, 1.0)

# Add value labels on bars
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height:.4f}',
             ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("✓ Saved: model_comparison.png")
plt.close()

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print("\n" + "=" * 60)
print("FINAL SUMMARY")
print("=" * 60)
print(f"\nDataset: TRAC Hinglish (after cleaning)")
print(f"Total samples: {len(df)}")
print(f"Train: {len(X_train)} | Test: {len(X_test)}")
print(f"\nClass Labels:")
print(f"  OAG = Overtly Aggressive")
print(f"  CAG = Covertly Aggressive")
print(f"  NAG = Non-Aggressive")
print(f"\nModel 1 - Logistic Regression:")
print(f"  Macro F1: {lr_macro_f1:.4f} | Accuracy: {lr_accuracy:.4f}")
print(f"\nModel 2 - SVM (Character n-grams):")
print(f"  Macro F1: {svm_macro_f1:.4f} | Accuracy: {svm_accuracy:.4f}")

if svm_macro_f1 > lr_macro_f1:
    print(f"\n✓ Best Model: SVM (Character n-grams)")
    print(f"  This makes sense for Hinglish due to spelling variations!")
else:
    print(f"\n✓ Best Model: Logistic Regression")

print("\n✓ All files generated:")
print("  - processed_data.csv")
print("  - model_results.csv")
print("  - lr_detailed_results.csv")
print("  - svm_detailed_results.csv")
print("  - class_distribution.png")
print("  - confusion_matrix_lr.png")
print("  - confusion_matrix_svm.png")
print("  - model_comparison.png")

print("✓ Successfully handled garbage/encoding issues in TRAC dataset")
print("✓ Character n-grams help with Hinglish spelling variations")
print("✓ Class imbalance addressed using balanced class weights")
print("✓ Ready for transformer models in next phase")