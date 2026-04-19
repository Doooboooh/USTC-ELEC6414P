import numpy as np
import scipy.io as sio
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── 配置 matplotlib 科学论文风格 ──────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 11,
    "axes.labelsize": 13,
    "axes.titlesize": 14,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})

# ── 加载数据 ─────────────────────────────────────────────
def load_svhn_labels(file_path: str) -> np.ndarray:
    data = sio.loadmat(file_path)
    y = data['y'].flatten()
    y[y == 10] = 0  # SVHN 中 0 被标注为 10
    return y

train_y = load_svhn_labels('train_32x32.mat')
test_y  = load_svhn_labels('test_32x32.mat')

# ── 统计各类别样本数 ─────────────────────────────────────
digits = np.arange(10)
train_counts = np.array([(train_y == d).sum() for d in digits])
test_counts  = np.array([(test_y == d).sum() for d in digits])

# ── 绘图 ─────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)

bar_width = 0.55
colors_train = '#4472C4'  # 沉稳蓝
colors_test  = '#C0504D'  # 沉稳红

# --- 子图 (a): 训练集 ---
bars1 = axes[0].bar(digits, train_counts, width=bar_width,
                     color=colors_train, edgecolor='black', linewidth=0.5,
                     zorder=3)
axes[0].set_xlabel('Digit Class')
axes[0].set_ylabel('Number of Samples')
axes[0].set_title('(a) Training Set ($N$ = {:,})'.format(len(train_y)))
axes[0].set_xticks(digits)
axes[0].set_xlim(-0.6, 9.6)
axes[0].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
axes[0].grid(axis='y', linestyle='--', alpha=0.4, zorder=0)

# 柱顶标注
for bar, cnt in zip(bars1, train_counts):
    axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 150,
                 f'{cnt:,}', ha='center', va='bottom', fontsize=8.5)

# --- 子图 (b): 测试集 ---
bars2 = axes[1].bar(digits, test_counts, width=bar_width,
                     color=colors_test, edgecolor='black', linewidth=0.5,
                     zorder=3)
axes[1].set_xlabel('Digit Class')
axes[1].set_ylabel('Number of Samples')
axes[1].set_title('(b) Test Set ($N$ = {:,})'.format(len(test_y)))
axes[1].set_xticks(digits)
axes[1].set_xlim(-0.6, 9.6)
axes[1].yaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
axes[1].grid(axis='y', linestyle='--', alpha=0.4, zorder=0)

for bar, cnt in zip(bars2, test_counts):
    axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 50,
                 f'{cnt:,}', ha='center', va='bottom', fontsize=8.5)

# ── 全局标题与保存 ────────────────────────────────────────
fig.suptitle('Class Distribution of SVHN Format 2 Dataset',
             fontsize=15, fontweight='bold', y=1.03)
plt.tight_layout()
plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight')
plt.savefig('class_distribution.pdf', bbox_inches='tight')  # 论文投稿用矢量图
plt.show()

# ── 打印统计信息 ──────────────────────────────────────────
print(f"{'Digit':>6}  {'Train':>8}  {'Train%':>7}  {'Test':>7}  {'Test%':>7}")
print("-" * 45)
for d in digits:
    tr = train_counts[d]
    te = test_counts[d]
    print(f"{d:>6}  {tr:>8,}  {tr/len(train_y)*100:>6.2f}%  {te:>7,}  {te/len(test_y)*100:>6.2f}%")
print("-" * 45)
print(f"{'Total':>6}  {len(train_y):>8,}  {'100.00%':>7}  {len(test_y):>7,}  {'100.00%':>7}")