import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

df = pd.read_csv('student_data.csv')
sem1 = df[df['Semester']==1]
sem2 = df[df['Semester']==2]

features = ['Assignment', 'Engagement', 'Attendance', 'End_of_Semester']
means1 = [sem1[f].mean() for f in features]
means2 = [sem2[f].mean() for f in features]

x = np.arange(len(features))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))
b1 = ax.bar(x - width/2, means1, width, label='Semester 1', color='#3498DB', edgecolor='black', linewidth=0.7)
b2 = ax.bar(x + width/2, means2, width, label='Semester 2', color='#E67E22', edgecolor='black', linewidth=0.7)

for bars in [b1, b2]:
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.3, f'{h:.1f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_title('Average Feature Values: Semester 1 vs Semester 2', fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(features, fontsize=11)
ax.set_ylabel('Mean Value', fontsize=11)
ax.legend(fontsize=11)
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('plot10_semester_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("Saved: plot10_semester_comparison.png")