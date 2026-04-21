# Assignment 3 Cheat Sheet - BASED ON YOUR FILES

## 📋 What You Need to Know

This assignment is about building a **Naive Bayes Classifier** from scratch for diabetes prediction, then using sklearn.

---

## 🔢 QUESTION 1: Read the Dataset

**Pattern from beach_bayes.ipynb:**
```python
import pandas as pd
import numpy as np

# Read CSV file
df = pd.read_csv('diabetes_binary_5050split_health_indicators_BRFSS2015.csv')

# Pattern from beach_bayes: separate features and label
# beach_bayes uses: X = oe.fit_transform(df.iloc[:,:-1])  # omit class label
#                   y = le.fit_transform(df['Beach?'])

# For this assignment (binary features only):
X = df.iloc[:, 1:].values  # All columns except first (Diabetes_binary)
y = df.iloc[:, 0].values   # First column only (Diabetes_binary)

# Make sure features are binary - filter to only binary columns
# Check unique values: df.columns[df.nunique() == 2]
```

---

## 🎲 QUESTION 2: Train-Test Split (Manual Implementation)

**What it does**: Randomly splits data into training (75%) and test (25%) sets.

**Pattern from human_vs_llm.ipynb:**
```python
# human_vs_llm.ipynb shows:
# SEED = 1234
# df_train, df_test = train_test_split(df, random_state=SEED)

def train_test_split_manual(X, y, train_size=0.75, random_state=None):
    """
    Mimics sklearn.model_selection.train_test_split
    """
    # Set random seed for reproducibility
    if random_state is not None:
        np.random.seed(random_state)
    
    # Get number of samples
    n = X.shape[0]
    n_train = int(n * train_size)
    
    # Generate random permutation of indices
    indices = np.random.permutation(n)
    
    # Split indices
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]
    
    # Split data
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    
    return X_train, X_test, y_train, y_test
```

---

## 🧠 QUESTIONS 3-6: Naive Bayes Classifier (Manual Implementation)

### Core Theory - Naive Bayes

**What is Naive Bayes?**
- Predicts class based on probabilities
- "Naive" because it assumes features are independent
- For binary data: P(class | features) ∝ P(class) × P(feature1|class) × P(feature2|class) × ...

**Key Formulas:**

1. **Prior probability** (how common is each class):
   ```
   P(y=j) = count(y=j) / total_samples
   ```

2. **Likelihood** (probability of feature value given class):
   ```
   P(x_i=k | y=j) = count(x_i=k AND y=j) / count(y=j)
   ```

3. **Laplace Smoothing** (from beach_bayes.ipynb):
   ```python
   # beach_bayes.ipynb pattern:
   # For each feature value given class:
   # (count + alpha) / (class_total + d*alpha)
   # where d = number of distinct values for that feature (2 for binary)
   
   # Formula:
   P(x_i=k | y=j) = (alpha + count(x_i=k AND y=j)) / (n_j + m*alpha)
   
   # where:
   # - alpha = smoothing parameter (1.0 for add-one smoothing)
   # - n_j = total samples in class j
   # - m = number of possible values (2 for binary features)
   ```

### Implementation

**Counting pattern from beach_bayes.ipynb:**
```python
# beach_bayes shows how to count occurrences:
# n_beach = len(df.query('`Beach?` == "Yes"'))
# For binary: count = len(df.query(f'{feature} == @value and `Beach?` == "Yes"'))

# For numpy arrays, use boolean indexing:
# X_c = X[y == c]  # Get all samples where class = c
# count = np.sum(X_c[:, feature_idx] == value)
```

```python
class NaiveBinaryBayes:
    def __init__(self, alpha=1.0):
        self.alpha = alpha  # Store smoothing parameter
    
    def fit(self, X, y):
        """Learn probabilities from training data"""
        n_samples, n_features = X.shape
        self.classes_ = np.unique(y)  # [0, 1]
        n_classes = len(self.classes_)
        
        # Count samples per class
        self.class_counts_ = np.array([np.sum(y == c) for c in self.classes_])
        
        # Prior probabilities P(y=j)
        self.class_log_prior_ = np.log(self.class_counts_ / n_samples)
        
        # Feature likelihoods P(x_i=k | y=j)
        # Shape: (n_classes, n_features, 2) for binary features
        self.feature_log_prob_ = np.zeros((n_classes, n_features, 2))
        
        for c_idx, c in enumerate(self.classes_):
            X_c = X[y == c]  # Data for this class
            
            for f in range(n_features):
                for value in [0, 1]:
                    # Count occurrences with Laplace smoothing
                    count = np.sum(X_c[:, f] == value) + self.alpha
                    total = self.class_counts_[c_idx] + 2 * self.alpha  # 2 values (0,1)
                    self.feature_log_prob_[c_idx, f, value] = np.log(count / total)
        
        return self
    
    def predict_log_proba(self, X):
        """Predict log probabilities for each class"""
        n_samples = X.shape[0]
        n_classes = len(self.classes_)
        log_proba = np.zeros((n_samples, n_classes))
        
        for c_idx in range(n_classes):
            # Start with prior
            log_proba[:, c_idx] = self.class_log_prior_[c_idx]
            
            # Add likelihood for each feature
            for f in range(X.shape[1]):
                for i in range(n_samples):
                    value = int(X[i, f])
                    log_proba[i, c_idx] += self.feature_log_prob_[c_idx, f, value]
        
        return log_proba
    
    def predict_proba(self, X):
        """Predict probabilities (convert from log)"""
        log_proba = self.predict_log_proba(X)
        
        # Normalize: subtract max for numerical stability
        log_proba_normalized = log_proba - np.max(log_proba, axis=1, keepdims=True)
        proba = np.exp(log_proba_normalized)
        
        # Normalize to sum to 1
        proba = proba / np.sum(proba, axis=1, keepdims=True)
        return proba
    
    def predict(self, X):
        """Predict class labels"""
        log_proba = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_proba, axis=1)]
```

---

## 📊 QUESTION 7: Confusion Matrix

**What is it?** A 2×2 table showing prediction results:

```
              Predicted 0  Predicted 1
Actual 0  →      TN            FP
Actual 1  →      FN            TP
```

**Pattern from human_vs_llm.ipynb:**
```python
# human_vs_llm.ipynb shows this pattern:
# tp = ((y_test_inv == 'LLM') & (y_pred_mnb_inv == 'LLM')).sum()
# fp = ((y_test_inv == 'Human') & (y_pred_mnb_inv == 'LLM')).sum()
# fn = ((y_test_inv == 'LLM') & (y_pred_mnb_inv == 'Human')).sum()
# tn = ((y_test_inv == 'Human') & (y_pred_mnb_inv == 'Human')).sum()
# np.array([[tp,fn],[fp,tn]])

# For binary 0/1 labels:
def confusion_matrix_manual(y_true, y_pred):
    """
    Returns confusion matrix C where C[i,j] = count of 
    true class i predicted as class j
    """
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    
    # C[i,j] format: row=actual, col=predicted
    return np.array([[tn, fp],
                     [fn, tp]])
```

---

## 📈 QUESTION 8: Metrics from Confusion Matrix

**Pattern from human_vs_llm.ipynb:**
```python
# human_vs_llm.ipynb shows:
# acc = (tp+tn)/(tp+fp+tn+fn)
# precision = tp/(tp+fp)
# recall = tp/(tp+fn)

def accuracy_score_manual(confusion_matrix):
    """Fraction of correct predictions"""
    # confusion_matrix is [[tn, fp], [fn, tp]]
    tn = confusion_matrix[0, 0]
    fp = confusion_matrix[0, 1]
    fn = confusion_matrix[1, 0]
    tp = confusion_matrix[1, 1]
    
    return (tp + tn) / (tp + tn + fp + fn)

def precision_score_manual(confusion_matrix):
    """Of predicted positives, how many are correct?"""
    fp = confusion_matrix[0, 1]
    tp = confusion_matrix[1, 1]
    
    return tp / (tp + fp)

def recall_score_manual(confusion_matrix):
    """Of actual positives, how many did we find?"""
    fn = confusion_matrix[1, 0]
    tp = confusion_matrix[1, 1]
    
    return tp / (tp + fn)

def f1_score_manual(confusion_matrix):
    """Harmonic mean of precision and recall"""
    precision = precision_score_manual(confusion_matrix)
    recall = recall_score_manual(confusion_matrix)
    
    return 2 * (precision * recall) / (precision + recall)
```

**Remember:**
- **Accuracy**: Overall correctness = (TP + TN) / Total
- **Precision**: "When I predict positive, am I right?" = TP / (TP + FP)
- **Recall**: "Did I find all the positives?" = TP / (TP + FN)
- **F1**: Balance between precision and recall = 2 × (P × R) / (P + R)

---

## 🤔 QUESTION 9: Analysis (Text Answer)

Things to discuss:
- Does your model beat random guessing (50% for balanced data)?
- Does it beat a dummy classifier (always predicting most common class)?
- How does alpha affect results? (Small alpha → sensitive to data, Large alpha → more smoothing)
- What's the trade-off between precision and recall?

---

## 🔧 QUESTION 10: Using sklearn

**Pattern from beach_bayes.ipynb and human_vs_llm.ipynb:**
```python
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB

# beach_bayes shows: nb = CategoricalNB(alpha=1)
# human_vs_llm shows: df_train, df_test = train_test_split(df, random_state=SEED)

# Train-test split with sklearn
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    train_size=0.75, 
    random_state=16445  # Assignment specifies this seed
)

# Fit CategoricalNB
clf = CategoricalNB(alpha=1)
clf.fit(X_train, y_train)

# Predictions
y_pred = clf.predict(X_test)
lp_pred = clf.predict_log_proba(X_test)
```

---

## 📉 QUESTION 11: ROC Curve

**Assignment specifically asks for:**
- Use `sklearn.metrics.roc_curve` to get FPR and TPR
- Use log probabilities as the score
- Use `sklearn.metrics.roc_auc_score` for AUC
- Create axes with `plt.subplots()` and store as `ax`
- Format AUC with 3 decimal digits: `f'{auc:0.3f}'`

**Pattern from roc_example.ipynb (manual) vs Assignment requirement (sklearn):**
```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# Assignment says to use log probabilities as score
# lp_pred is from clf.predict_log_proba(X_test)
# Use the log probability of the POSITIVE class (class 1)

# Get ROC curve - sklearn does the work
fpr, tpr, thresholds = roc_curve(y_test, lp_pred[:, 1])

# Calculate AUC using sklearn
auc = roc_auc_score(y_test, lp_pred[:, 1])

# Plot - assignment requires ax object
fig, ax = plt.subplots()
ax.plot(fpr, tpr, label='ROC curve')
ax.plot([0, 1], [0, 1], 'k--', label='Random classifier')  # Diagonal line
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title(f'ROC Curve (AUC = {auc:.3f})')  # 3 decimal places
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
ax.legend()
```

**Note:** The assignment says to use LOG probabilities, which is unusual but that's what it asks for. Normally you'd use regular probabilities `clf.predict_proba(X_test)[:, 1]`.

---

## 🎯 Quick Test Checklist

Before submitting, test each function:

```python
# Test train_test_split
X_tr, X_te, y_tr, y_te = train_test_split_manual(X, y, random_state=42)
print(f"Train size: {len(X_tr)}, Test size: {len(X_te)}")  # Should be ~75/25

# Test NaiveBinaryBayes
clf = NaiveBinaryBayes(alpha=1.0)
clf.fit(X_tr, y_tr)
y_pred = clf.predict(X_te)
print(f"Predictions shape: {y_pred.shape}")  # Should match y_te

# Test confusion matrix
cm = confusion_matrix_manual(y_te, y_pred)
print(f"Confusion matrix:\n{cm}")  # Should be 2x2

# Test metrics
print(f"Accuracy: {accuracy_score_manual(cm)}")
print(f"Precision: {precision_score_manual(cm)}")
print(f"Recall: {recall_score_manual(cm)}")
print(f"F1: {f1_score_manual(cm)}")
```

---

## 🚨 Common Mistakes to Avoid

1. **Don't import sklearn** in Questions 1-9! Only in Q10+
2. **Use np.log()** not regular division when computing log probabilities
3. **Remember Laplace smoothing** - add alpha to numerator AND denominator
4. **Confusion matrix indexing**: C[i,j] means actual=i, predicted=j
5. **ROC curve**: Use log probabilities or probabilities for the POSITIVE class (class 1)
6. **Array shapes**: X is (n_samples, n_features), y is (n_samples,)

---

## 💡 Key NumPy Operations You'll Need

**Patterns from your files:**

```python
# Boolean indexing (from beach_bayes and human_vs_llm)
X[y == 1]  # Get rows where y equals 1
X_c = X[y == c]  # Subset of X for class c

# Counting with boolean conditions (human_vs_llm pattern)
np.sum(y == 1)  # Count how many times y equals 1
np.sum((y == 1) & (y_pred == 1))  # Count with AND condition - this is TP
np.sum((y == 0) & (y_pred == 1))  # Count - this is FP

# The & operator is AND, | is OR for boolean arrays
tp = np.sum((y_true == 1) & (y_pred == 1))

# Unique values
np.unique(y)  # Get unique values in y - returns [0, 1] for binary

# Random operations
np.random.seed(42)  # Set seed
np.random.permutation(n)  # Random permutation of indices 0 to n-1

# Array operations
np.zeros((2, 2))  # Create 2x2 array of zeros
np.max(arr, axis=1, keepdims=True)  # Max along rows
np.argmax(arr, axis=1)  # Index of max along rows
np.exp(log_arr)  # Exponential (inverse of log)
np.log(arr)  # Natural logarithm

# Array indexing
arr[:, 1]  # All rows, column 1 (for getting class 1 probabilities)
arr[indices]  # Fancy indexing with array of indices
```

---

## 📚 Summary

**Flow of the assignment:**
1. Load data → Split into X and y
2. Implement train-test split manually
3. Build Naive Bayes from scratch (fit, predict, predict_proba)
4. Add Laplace smoothing
5. Implement confusion matrix
6. Implement metrics (accuracy, precision, recall, F1)
7. Analyze your results
8. Use sklearn's version
9. Plot ROC curve

**Good luck! You've got this! 🎓**
