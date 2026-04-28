import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('results.csv')

plt.figure(figsize=(8, 6))
bars = plt.bar(df['approach'], df['peak_memory_mb'], color=['#E24B4A', '#1D9E75'])
plt.ylabel('Peak Memory (MB)', fontsize=12)
plt.title('GPT-2 Memory Usage: Naive vs Optimized', fontsize=14)

for bar, value in zip(bars, df['peak_memory_mb']):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
             f'{value} MB', ha='center', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig('memory_comparison.png', dpi=150)
plt.show()

print(f"Memory reduction: {df.iloc[0]['peak_memory_mb'] / df.iloc[1]['peak_memory_mb']:.1f}x")