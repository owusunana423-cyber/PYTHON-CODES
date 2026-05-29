import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

df = pd.read_csv('student_data.csv')
X = df[['Assignment', 'Engagement', 'Attendance']]
y = df['Performance']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

feat_names = ['Assignment', 'Engagement', 'Attendance']

# LR coefficients
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_sc, y_train)
lr_imp = np.abs(lr.coef_[0])

# DT feature importances
dt = DecisionTreeClassifier(random_state=42, max_depth=4)
dt.fit(X_train_sc, y_train)
dt_imp = dt.feature_importances_

# NB - permutation importance
nb = GaussianNB()
nb.fit(X_train_sc, y_train)
perm_nb = permutation_importance(nb, X_test_sc, y_test, n_repeats=30, random_state=42)
nb_imp = perm_nb.importances_mean
nb_imp = np.clip(nb_imp, 0, None)

# SVM - permutation importance
svm = SVC(kernel='rbf', probability=True, random_state=42)
svm.fit(X_train_sc, y_train)
perm_svm = permutation_importance(svm, X_test_sc, y_test, n_repeats=30, random_state=42)
svm_imp = perm_svm.importances_mean
svm_imp = np.clip(svm_imp, 0, None)

# Normalize
def normalize(arr):
    s = arr.sum()
    return arr/s if s > 0 else arr

all_imps = {
    'Logistic Regression': normalize(lr_imp),
    'Decision Tree': normalize(dt_imp),
    'Naive Bayes': normalize(nb_imp),
    'SVM': normalize(svm_imp)
}

x = np.arange(len(feat_names))
width = 0.2
colors = ['#3498DB', '#E74C3C', '#2ECC71', '#9B59B6']

fig, ax = plt.subplots(figsize=(11, 6))
for i, (name, imp) in enumerate(all_imps.items()):
    offset = (i - 1.5) * width
    ax.bar(x + offset, imp, width, label=name, color=colors[i], edgecolor='black', linewidth=0.6)

ax.set_xticks(x)
ax.set_xticklabels(feat_names, fontsize=12)
ax.set_ylabel('Normalized Importance Score', fontsize=12)
ax.set_title('Feature Importance Across All Models', fontsize=14, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plot8_feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plot8_feature_importance.png")