# Assignment 3 Cheat Sheet - Quick Reference

## 📋 What You Need to Know

This assignment is about building a **Naive Bayes Classifier** from scratch for diabetes prediction, then using sklearn.

---

## 🔢 QUESTION 1: Read the Dataset

```python
import pandas as pd
import numpy as np

# Read CSV file
df = pd.read_csv('diabetes_binary_5050split_health_indicators_BRFSS2015.csv')

# Split into X (features) and y (labels)
X = df.iloc[:, 1:].values  # All columns except first (skip Diabetes_binary)
y = df.iloc[:, 0].values   # First column (Diabetes_binary)

# Make sure all features are binary (0 or 1)
# You might need to filter or convert features
```

---

## 🎲 QUESTION 2: Train-Test Split (Manual Implementation)

**What it does**: Randomly splits data into training (75%) and test (25%) sets.

```python
def train_test_split_manual(X, y, train_size=0.75, random_state=None):
    # Set random seed for reproducibility
    if random_state is not None:
        np.random.seed(random_state)
    
    # Get number of samples
    n = X.shape[0]
    n_train = int(n * train_size)
    
    # Generate random indices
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

3. **Laplace Smoothing** (prevents zero probabilities):
   ```
   P(x_i=k | y=j) = (α + count(x_i=k AND y=j)) / (count(y=j) + m*α)
   where m = number of possible values (2 for binary), α = smoothing parameter
   ```

### Implementation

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

```python
def confusion_matrix_manual(y_true, y_pred):
    # Initialize 2x2 matrix
    C = np.zeros((2, 2), dtype=int)
    
    # C[i,j] = count where true class=i, predicted class=j
    for i in range(2):
        for j in range(2):
            C[i, j] = np.sum((y_true == i) & (y_pred == j))
    
    return C

# Alternative simpler version:
def confusion_matrix_manual(y_true, y_pred):
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    tp = np.sum((y_true == 1) & (y_pred == 1))
    
    return np.array([[tn, fp],
                     [fn, tp]])
```

---

## 📈 QUESTION 8: Metrics from Confusion Matrix

```python
def accuracy_score_manual(confusion_matrix):
    """Fraction of correct predictions"""
    tp = confusion_matrix[1, 1]
    tn = confusion_matrix[0, 0]
    total = np.sum(confusion_matrix)
    return (tp + tn) / total

def precision_score_manual(confusion_matrix):
    """Of predicted positives, how many are correct?"""
    tp = confusion_matrix[1, 1]
    fp = confusion_matrix[0, 1]
    return tp / (tp + fp)

def recall_score_manual(confusion_matrix):
    """Of actual positives, how many did we find?"""
    tp = confusion_matrix[1, 1]
    fn = confusion_matrix[1, 0]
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

```python
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB

# Train-test split with sklearn
X_train, X_test, y_train, y_test = train_test_split(
    X, y, 
    train_size=0.75, 
    random_state=16445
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

**What is ROC?** Shows trade-off between True Positive Rate and False Positive Rate.

```python
from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

# Get ROC data
fpr, tpr, thresholds = roc_curve(y_test, lp_pred[:, 1])

# Calculate AUC
auc = roc_auc_score(y_test, lp_pred[:, 1])

# Plot
fig, ax = plt.subplots()
ax.plot(fpr, tpr, label=f'ROC curve')
ax.plot([0, 1], [0, 1], 'k--', label='Random')  # Diagonal line
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title(f'ROC Curve (AUC = {auc:.3f})')
ax.legend()
ax.set_xlim([0, 1])
ax.set_ylim([0, 1])
```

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

```python
# Boolean indexing
X[y == 1]  # Get rows where y equals 1

# Counting
np.sum(y == 1)  # Count how many times y equals 1
np.sum((y == 1) & (X[:, 0] == 0))  # Count with multiple conditions

# Unique values
np.unique(y)  # Get unique values in y

# Random operations
np.random.seed(42)  # Set seed
np.random.permutation(n)  # Random permutation of indices

# Array operations
np.zeros((2, 2))  # Create array of zeros
np.max(arr, axis=1, keepdims=True)  # Max along axis
np.argmax(arr, axis=1)  # Index of max along axis
np.exp(log_arr)  # Exponential
np.log(arr)  # Natural log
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
