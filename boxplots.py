import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('student_data.csv')
features = ['Assignment', 'Engagement', 'Attendance']
palette = {'Pass': '#2ECC71', 'Fail': '#E74C3C'}

fig, axes = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle('Boxplots of Features by Performance (Pass vs Fail)', fontsize=14, fontweight='bold')

for ax, feat in zip(axes, features):
    sns.boxplot(data=df, x='Performance_Label', y=feat, palette=palette, ax=ax,
                order=['Fail', 'Pass'], width=0.5, linewidth=1.5)
    ax.set_title(f'{feat} by Performance', fontsize=12, fontweight='bold')
    ax.set_xlabel('Performance', fontsize=10)
    ax.set_ylabel(feat, fontsize=10)
    ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('plot3_boxplots.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plot3_boxplots.png")