import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('student_data.csv')
colors = {'Pass': '#2ECC71', 'Fail': '#E74C3C'}
markers = {'Pass': 'o', 'Fail': 'X'}

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Engagement & Attendance vs. End-of-Semester Score', fontsize=13, fontweight='bold')

for label, color in colors.items():
    subset = df[df['Performance_Label'] == label]
    axes[0].scatter(subset['Engagement'], subset['End_of_Semester'], 
                    c=color, marker=markers[label], s=80, label=label, alpha=0.8, edgecolors='black', linewidth=0.4)
    axes[1].scatter(subset['Attendance'], subset['End_of_Semester'], 
                    c=color, marker=markers[label], s=80, label=label, alpha=0.8, edgecolors='black', linewidth=0.4)

axes[0].set_xlabel('Engagement Score', fontsize=11)
axes[0].set_ylabel('End-of-Semester Score', fontsize=11)
axes[0].set_title('Engagement vs. Score', fontsize=12, fontweight='bold')
axes[0].axhline(50, color='gray', linestyle='--', alpha=0.5, label='Pass threshold (50)')
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].set_xlabel('Attendance (%)', fontsize=11)
axes[1].set_ylabel('End-of-Semester Score', fontsize=11)
axes[1].set_title('Attendance vs. Score', fontsize=12, fontweight='bold')
axes[1].axhline(50, color='gray', linestyle='--', alpha=0.5, label='Pass threshold (50)')
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig('plot9_scatter_engagement_attendance.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plot9_scatter_engagement_attendance.png")