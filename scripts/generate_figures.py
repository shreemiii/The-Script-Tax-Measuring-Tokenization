import matplotlib.pyplot as plt
import numpy as np
import os

# Configuration for Academic Style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Create figures directory
if not os.path.exists('figures'):
    os.makedirs('figures')

# --- DATA (From Run 20251229_130000) ---
models = ['mBERT', 'XLM-R']
fertility_gur = [2.35, 2.10]
fertility_sha = [6.73, 6.85]
gaps = [4.38, 4.75]

# Latency in ms/sentence
# Gur ~3.8 sent/s -> 263ms
# Sha ~0.23 sent/s -> 4348ms
latency_gur = [263, 263] 
latency_sha = [4348, 4348]

bpc_gur = [8.06, 12.19]
bpc_sha = [9.65, 17.94]

# --- FIGURE 1: Tokenization Bottleneck ---
fig1, ax1 = plt.subplots(figsize=(6, 5))
x = np.arange(len(models))
width = 0.35

rects1 = ax1.bar(x - width/2, fertility_gur, width, label='Gurmukhi (Indic)', color='#2E3192')
rects2 = ax1.bar(x + width/2, fertility_sha, width, label='Shahmukhi (P-A)', color='#D4AF37')

# Label exact values on bars with slightly larger font
def autolabel(rects):
    for rect in rects:
        height = rect.get_height()
        ax1.annotate(f'{height:.2f}',
                    xy=(rect.get_x() + rect.get_width() / 2, height),
                    xytext=(0, 5),  # 5 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold', fontsize=10)

autolabel(rects1)
autolabel(rects2)

ax1.set_ylabel('Fertility (Tokens/Word)', fontsize=12)
ax1.set_title('The Tokenization Bottleneck', fontsize=14, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(models, fontsize=12)
ax1.set_ylim(0, 9.5) # Increased headroom for labels
ax1.legend(loc='upper left', frameon=True)

# Explicit Gap Labels for BOTH models
for i in range(len(models)):
    # Arrow placement
    x_pos = x[i] + width/2 + 0.15
    ax1.annotate('', xy=(x_pos, fertility_sha[i]), 
                 xytext=(x_pos, fertility_gur[i]),
                 arrowprops=dict(arrowstyle="<->", lw=1.5, color='black'))
    # Text label
    ax1.text(x_pos + 0.05, (fertility_sha[i] + fertility_gur[i])/2, 
             f'+{gaps[i]:.2f}\nGap', verticalalignment='center', 
             fontweight='bold', fontsize=10, color='black')

plt.tight_layout()
plt.savefig('figures/fertility_gap.pdf', bbox_inches='tight')
plt.savefig('figures/fertility_gap.png', bbox_inches='tight', dpi=300)
plt.close()

# --- FIGURE 2: Script Tax Efficiency ---
fig2, ax2 = plt.subplots(figsize=(6, 5))

# Scatter points
ax2.scatter(latency_gur, bpc_gur, color='#2E3192', s=100, label='Gurmukhi', marker='o', edgecolors='black', zorder=5)
ax2.scatter(latency_sha, bpc_sha, color='#D4AF37', s=100, label='Shahmukhi', marker='s', edgecolors='black', zorder=5)

# Label points
for i, txt in enumerate(['mBERT', 'XLM-R']):
    ax2.annotate(txt, (latency_gur[i], bpc_gur[i]), xytext=(5, 5), textcoords='offset points', fontsize=9)
    ax2.annotate(txt, (latency_sha[i], bpc_sha[i]), xytext=(5, 5), textcoords='offset points', fontsize=9)

# Trend line
all_latency = latency_gur + latency_sha
all_bpc = bpc_gur + bpc_sha
z = np.polyfit(all_latency, all_bpc, 1)
p = np.poly1d(z)
ax2.plot([0, 5000], p([0, 5000]), "k--", alpha=0.3, label='Cost Trend')

# Annotations
ax2.axvspan(3000, 5000, color='red', alpha=0.05)
ax2.text(4000, 16, 'Script Tax Zone', color='darkred', ha='center', fontweight='bold', rotation=90)

# 16.5x Jump Annotation
ax2.annotate('16.5x Latency Jump', xy=(4348, 4), xytext=(263, 4),
             arrowprops=dict(arrowstyle="<-", ls='-', color='black', lw=1.5),
             ha='center', va='center', bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='black', alpha=0.8))

ax2.set_xlabel('Inference Latency (ms/sentence)')
ax2.set_ylabel('Bits per Character (BPC, ↓ better)')
ax2.set_title('The Script Tax: Cost vs. Latency')
ax2.set_xlim(0, 5000)
ax2.set_ylim(0, 22)
ax2.legend()

plt.tight_layout()
plt.savefig('figures/script_tax_efficiency.pdf', bbox_inches='tight')
plt.savefig('figures/script_tax_efficiency.png', bbox_inches='tight', dpi=300)
plt.close()

print("Figures generated successfully in /figures")
