import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

df = pd.read_csv('student_data.csv')
counts = df['Performance_Label'].value_counts()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle('Student Mathematics Performance Distribution', fontsize=15, fontweight='bold', y=1.02)

colors = ['#E74C3C', '#2ECC71']
axes[0].bar(counts.index, counts.values, color=colors, edgecolor='black', linewidth=0.8, width=0.5)
axes[0].set_title('Performance Count (Pass/Fail)', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Performance Category', fontsize=11)
axes[0].set_ylabel('Number of Students', fontsize=11)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 0.5, str(v), ha='center', va='bottom', fontweight='bold', fontsize=12)
axes[0].set_ylim(0, max(counts.values) + 8)
axes[0].grid(axis='y', alpha=0.3)

wedges, texts, autotexts = axes[1].pie(counts.values, labels=counts.index, autopct='%1.1f%%',
                                        colors=colors, startangle=90,
                                        wedgeprops=dict(edgecolor='white', linewidth=2))
for at in autotexts:
    at.set_fontsize(12)
    at.set_fontweight('bold')
axes[1].set_title('Performance Distribution (%)', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('plot1_class_distribution.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plot1_class_distribution.png")