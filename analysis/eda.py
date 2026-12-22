"""EDA: distribusi, korelasi, dan temuan duplikat. Jalankan: python analysis/eda.py"""
import json

import numpy as np
import pandas as pd

from common import C_ACCENT, C_BASE, C_DARK, C_TUNED, ROOT, plt, save
from train_model import TARGET_COL, find_dataset_path, load_and_clean_data

csv_path = find_dataset_path()
raw = pd.read_csv(csv_path)
clean = load_and_clean_data(csv_path)  # Person ID dibuang, duplikat dihapus, BP dipecah

NUM = ["Age", "Sleep Duration", "Physical Activity Level", "Stress Level",
       "Heart Rate", "Daily Steps", "Systolic", "Diastolic"]

# ------------------------------------------------------------------ angka ringkasan
feat_cols = [c for c in raw.columns if c not in ("Person ID",)]
x_cols = [c for c in raw.columns if c not in ("Person ID", TARGET_COL, "Sleep Disorder")]
n_raw = len(raw)
n_unique_rows = len(raw[feat_cols].drop_duplicates())
n_unique_feats = len(raw[x_cols].drop_duplicates())
# kombinasi fitur identik tetapi target berbeda -> noise label
grp = raw.groupby(x_cols)[TARGET_COL].nunique()
n_conflict = int((grp > 1).sum())

occ_counts = clean["Occupation"].value_counts()
corr = clean[NUM + [TARGET_COL]].corr()[TARGET_COL].drop(TARGET_COL).sort_values(key=abs, ascending=False)

summary = {
    "baris_mentah": n_raw,
    "baris_unik_tanpa_person_id": n_unique_rows,
    "kombinasi_fitur_unik": n_unique_feats,
    "kombinasi_fitur_dengan_target_berbeda": n_conflict,
    "missing_mentah": {k: int(v) for k, v in raw.isna().sum().items() if v > 0},
    "distribusi_target": {str(int(k)): int(v) for k, v in clean[TARGET_COL].value_counts().sort_index().items()},
    "korelasi_dengan_target": {k: round(float(v), 3) for k, v in corr.items()},
    "pekerjaan_jumlah": {k: int(v) for k, v in occ_counts.items()},
    "statistik": clean[NUM + [TARGET_COL]].describe().round(2).to_dict(),
}
(ROOT / "analysis" / "eda_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

print(f"Baris mentah: {n_raw} | unik (tanpa Person ID): {n_unique_rows} | kombinasi fitur unik: {n_unique_feats}")
print(f"Kombinasi fitur sama tapi target berbeda: {n_conflict}")
print("Missing (mentah):", summary["missing_mentah"])
print("Korelasi dengan target:", summary["korelasi_dengan_target"])
print("Pekerjaan <5 baris:", {k: v for k, v in occ_counts.items() if v < 5})

# ------------------------------------------------------------------ 1. distribusi
fig, axes = plt.subplots(3, 3, figsize=(11, 8.5))
ax = axes.ravel()
vc = clean[TARGET_COL].value_counts().sort_index()
ax[0].bar(vc.index.astype(int).astype(str), vc.values, color=C_ACCENT)
ax[0].set_title("Quality of Sleep (target)")
ax[0].set_ylabel("Jumlah baris")
for i, col in enumerate(NUM, start=1):
    ax[i].hist(clean[col], bins=15, color=C_TUNED, edgecolor="white")
    ax[i].set_title(col)
for a in ax[:9]:
    a.grid(axis="x", visible=False)
fig.suptitle(f"Distribusi target dan fitur numerik (n = {len(clean)} baris unik)", fontweight="bold", y=1.01)
fig.tight_layout()
save(fig, "eda_1_distribusi.png")

# ------------------------------------------------------------------ 2. korelasi
cm = clean[NUM + [TARGET_COL]].corr()
fig, ax_ = plt.subplots(figsize=(8, 6.6))
im = ax_.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax_.set_xticks(range(len(cm))); ax_.set_xticklabels(cm.columns, rotation=40, ha="right")
ax_.set_yticks(range(len(cm))); ax_.set_yticklabels(cm.columns)
ax_.grid(False)
for i in range(len(cm)):
    for j in range(len(cm)):
        v = cm.values[i, j]
        ax_.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                 color="white" if abs(v) > 0.55 else "#0f172a")
fig.colorbar(im, ax=ax_, fraction=0.046, pad=0.03, label="Korelasi Pearson")
ax_.set_title("Matriks korelasi (baris unik)")
save(fig, "eda_2_korelasi.png")

# ------------------------------------------------------------------ 3. kategorikal
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.3, 1.2, 0.8]})
order = clean.groupby("Occupation")[TARGET_COL].median().sort_values().index
data = [clean.loc[clean["Occupation"] == o, TARGET_COL] for o in order]
axes[0].boxplot(data, orientation="horizontal", tick_labels=[f"{o} (n={len(d)})" for o, d in zip(order, data)],
                patch_artist=True, boxprops=dict(facecolor=C_TUNED, alpha=0.55),
                medianprops=dict(color=C_DARK))
axes[0].set_title("Quality of Sleep menurut Pekerjaan")
for a, col in zip(axes[1:], ["BMI Category", "Gender"]):
    cats = sorted(clean[col].unique())
    d = [clean.loc[clean[col] == c, TARGET_COL] for c in cats]
    a.boxplot(d, tick_labels=[f"{c}\n(n={len(x)})" for c, x in zip(cats, d)], patch_artist=True,
              boxprops=dict(facecolor=C_ACCENT, alpha=0.5), medianprops=dict(color=C_DARK))
    a.set_title(f"menurut {col}")
for a in axes:
    a.set_ylabel("") if a is axes[0] else a.set_ylabel("Quality of Sleep")
fig.tight_layout()
save(fig, "eda_3_kategorikal.png")

# ------------------------------------------------------------------ 4. duplikat
fig, ax_ = plt.subplots(figsize=(7, 3.8))
labels = ["Baris pada\ndataset mentah", "Unik tanpa Person ID\n(termasuk Sleep Disorder)", "Unik bagi model\n(dipakai untuk training)"]
vals = [n_raw, n_unique_rows, n_unique_feats]
bars = ax_.bar(labels, vals, color=[C_BASE, C_TUNED, C_ACCENT])
for b, v in zip(bars, vals):
    ax_.text(b.get_x() + b.get_width() / 2, v + 5, str(v), ha="center", fontweight="bold")
ax_.set_ylim(0, n_raw * 1.15)
ax_.set_ylabel("Jumlah")
ax_.set_title(f"Temuan duplikat: hanya {n_unique_feats} dari {n_raw} baris yang unik bagi model")
ax_.grid(axis="x", visible=False)
save(fig, "eda_4_duplikat.png")
