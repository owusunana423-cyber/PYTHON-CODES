import matplotlib.pyplot as plt
import numpy as np

models = ['Logistic\nRegression', 'Decision\nTree', 'Naive\nBayes', 'SVM']
accuracy = [0.8261, 0.6087, 0.8261, 0.8261]
cv_scores = [0.7835, 0.6989, 0.7549, 0.7835]
auc_scores = [0.8421, 0.5526, 0.7763, 0.8289]

x = np.arange(len(models))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width, accuracy, width, label='Test Accuracy', color='#3498DB', edgecolor='black', linewidth=0.7)
bars2 = ax.bar(x, cv_scores, width, label='CV Accuracy (5-fold)', color='#E67E22', edgecolor='black', linewidth=0.7)
bars3 = ax.bar(x + width, auc_scores, width, label='ROC-AUC', color='#9B59B6', edgecolor='black', linewidth=0.7)

for bar_group in [bars1, bars2, bars3]:
    for bar in bar_group:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.008,
                f'{h:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_title('Machine Learning Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xlabel('Models', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=11)
ax.legend(fontsize=10, loc='lower right')
ax.set_ylim(0, 1.05)
ax.axhline(y=0.80, color='red', linestyle='--', alpha=0.5, label='80% Benchmark')
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plot5_model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plot5_model_comparison.png")