import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('student_data.csv')
features = ['Assignment', 'Engagement', 'Attendance']
colors = {'Pass': '#2ECC71', 'Fail': '#E74C3C'}

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Feature Distributions by Performance Category', fontsize=14, fontweight='bold')

for ax, feat in zip(axes, features):
    for label, color in colors.items():
        subset = df[df['Performance_Label'] == label][feat]
        ax.hist(subset, bins=10, alpha=0.65, label=label, color=color, edgecolor='black', linewidth=0.5)
    ax.set_title(f'{feat} Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel(feat, fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('plot2_feature_distributions.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plot2_feature_distributions.png")