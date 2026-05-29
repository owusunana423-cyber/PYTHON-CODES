import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

cms = {
    'Logistic Regression': np.array([[0,4],[0,19]]),
    'Decision Tree': np.array([[1,3],[6,13]]),
    'Naive Bayes': np.array([[0,4],[0,19]]),
    'SVM': np.array([[0,4],[0,19]])
}

fig, axes = plt.subplots(1, 4, figsize=(18, 4))
fig.suptitle('Confusion Matrices - All Models', fontsize=14, fontweight='bold')

for ax, (name, cm) in zip(axes, cms.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Fail','Pass'], yticklabels=['Fail','Pass'],
                linewidths=0.5, annot_kws={'size': 14, 'weight': 'bold'},
                vmin=0, vmax=20)
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xlabel('Predicted', fontsize=10)
    ax.set_ylabel('Actual', fontsize=10)

plt.tight_layout()
plt.savefig('plot6_confusion_matrices.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plot6_confusion_matrices.png")