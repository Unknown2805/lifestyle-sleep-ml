"""Grafik hasil model. Jalankan SETELAH train_model.py: python analysis/make_figures.py"""
import json

import numpy as np

from common import C_ACCENT, C_BASE, C_DARK, C_TUNED, FIG_DIR, ROOT, plt, save

meta = json.loads((ROOT / "backend/models/model_metadata.json").read_text(encoding="utf-8"))
ev = json.loads((ROOT / "backend/models/evaluation.json").read_text(encoding="utf-8"))

models = meta["all_models"]
names = [m["model"] for m in models]
y_test = np.array(ev["y_test"])
best = ev["best_model"]
x = np.arange(len(names))
w = 0.36

# ------------------------------------------------------------------ 1. perbandingan model
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
panels = [
    ("CV MAE pada data latih", "cv_mae", "5-fold; lebih kecil lebih baik", None),
    (f"Test R² (n uji = {len(y_test)})", "test_r2", "satu kali split; lebih besar lebih baik", (0.6, 1.0)),
]
for ax, (title, key, note, ylim) in zip(axes[:2], panels):
    base = [m["baseline"][key] for m in models]
    tuned = [m[key] for m in models]
    b1 = ax.bar(x - w / 2, base, w, label="Baseline", color=C_BASE)
    b2 = ax.bar(x + w / 2, tuned, w, label="Setelah tuning", color=C_TUNED)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{b.get_height():.3f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8.5)
    ax.set_title(f"{title}\n({note})", fontsize=10)
    ax.grid(axis="x", visible=False)
    if ylim:
        ax.set_ylim(*ylim)
        ax.set_xlabel("sumbu-y dipotong mulai 0,6", fontsize=8, color="#64748b")
    else:
        ax.set_ylim(0, max(base + tuned) * 1.18)
axes[0].legend(frameon=False, loc="upper left")

rcv_m = [m["repeated_cv"]["r2_mean"] for m in models]
rcv_s = [m["repeated_cv"]["r2_std"] for m in models]
bars = axes[2].bar(x, rcv_m, 0.5, yerr=rcv_s, capsize=5, color=C_ACCENT, ecolor=C_DARK)
for b, mval, sd in zip(bars, rcv_m, rcv_s):
    axes[2].text(b.get_x() + b.get_width() / 2, mval + sd + 0.01, f"{mval:.3f}", ha="center", fontsize=8)
axes[2].set_xticks(x); axes[2].set_xticklabels(names, fontsize=8.5)
axes[2].set_ylim(0.6, 1.0)
axes[2].set_title("R² validasi berulang 5×5-fold (±1 SD)\n(seluruh data, model tuned; lebih stabil)", fontsize=10)
axes[2].set_xlabel("sumbu-y dipotong mulai 0,6", fontsize=8, color="#64748b")
axes[2].grid(axis="x", visible=False)
fig.suptitle("Perbandingan model: baseline vs setelah hyperparameter tuning", fontweight="bold", y=1.04)
fig.tight_layout()
save(fig, "hasil_1_perbandingan_model.png")

# ------------------------------------------------------------------ 2. prediksi vs aktual
rng = np.random.default_rng(42)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), sharex=True, sharey=True)
for ax, m in zip(axes, models):
    pred = np.array(ev["predictions"][m["model"]]["tuned"])
    jitter = rng.uniform(-0.08, 0.08, len(y_test))
    ax.scatter(y_test + jitter, pred, s=42, color=C_TUNED, alpha=0.75, edgecolor="white", linewidth=0.6)
    lo, hi = min(y_test.min(), pred.min()) - 0.4, max(y_test.max(), pred.max()) + 0.4
    ax.plot([lo, hi], [lo, hi], "--", color=C_ACCENT, label="Prediksi sempurna")
    ax.set_title(f"{m['model']}\nR² = {m['test_r2']:.3f} | MAE = {m['test_mae']:.3f}", fontsize=10)
    ax.set_xlabel("Quality of Sleep aktual")
    if m is models[0]:
        ax.set_ylabel("Prediksi")
        ax.legend(frameon=False, loc="upper left", fontsize=8)
fig.suptitle(f"Prediksi vs aktual pada data uji (n = {len(y_test)}, model setelah tuning)", fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "hasil_2_prediksi_vs_aktual.png")

# ------------------------------------------------------------------ 3. residual (model terbaik)
pred = np.array(ev["predictions"][best]["tuned"])
res = y_test - pred
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
axes[0].scatter(pred, res, s=42, color=C_TUNED, alpha=0.75, edgecolor="white", linewidth=0.6)
axes[0].axhline(0, color=C_ACCENT, linestyle="--")
axes[0].set_xlabel("Prediksi"); axes[0].set_ylabel("Residual (aktual − prediksi)")
axes[0].set_title("Residual vs prediksi")
axes[1].hist(res, bins=10, color=C_TUNED, edgecolor="white")
axes[1].axvline(0, color=C_ACCENT, linestyle="--")
axes[1].set_xlabel("Residual"); axes[1].set_ylabel("Jumlah")
axes[1].set_title(f"Distribusi residual (rata-rata {res.mean():+.3f}, simpangan baku {res.std():.3f})")
axes[1].grid(axis="x", visible=False)
fig.suptitle(f"Analisis residual — {best} (data uji, n = {len(y_test)})", fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "hasil_3_residual.png")

# ------------------------------------------------------------------ 4. feature importance
perm = [p for p in ev["permutation_importance"]][:8][::-1]
native = meta["feature_importance"][:8][::-1]
fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].barh([p["feature"] for p in perm], [p["mean"] for p in perm], xerr=[p["std"] for p in perm],
             color=C_TUNED, ecolor=C_DARK, capsize=3)
axes[0].set_xlabel("Kenaikan MAE saat fitur diacak (data uji)")
axes[0].set_title("Permutation importance (fitur asli)")
axes[1].barh([n["feature"] for n in native], [n["importance"] for n in native], color=C_ACCENT)
axes[1].set_xlabel("Kontribusi (%)")
axes[1].set_title("Importance bawaan model (kolom hasil one-hot)")
for a in axes:
    a.grid(axis="y", visible=False)
fig.suptitle(f"Feature importance — {best}", fontweight="bold", y=1.03)
fig.tight_layout()
save(fig, "hasil_4_feature_importance.png")

# ------------------------------------------------------------------ tabel hasil (untuk laporan)
rows = ["| Model | Pencarian | CV MAE baseline | CV MAE tuned | Test MAE | Test RMSE | Test R² | R² validasi berulang (5×5) | Parameter terbaik |",
        "|---|---|---|---|---|---|---|---|---|"]
for m in models:
    params = ", ".join(f"{k}={v}" for k, v in m["best_params"].items())
    rows.append(f"| {m['model']} | {m['search']} | {m['baseline']['cv_mae']:.4f} | {m['cv_mae']:.4f} | "
                f"{m['test_mae']:.4f} | {m['test_rmse']:.4f} | {m['test_r2']:.4f} | "
                f"{m['repeated_cv']['r2_mean']:.3f} ± {m['repeated_cv']['r2_std']:.3f} | {params} |")
(ROOT / "analysis" / "tabel_hasil.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
print("  -> analysis/tabel_hasil.md")
print("Model terbaik:", best)
print("Permutation importance:", [(p["feature"], p["mean"]) for p in ev["permutation_importance"][:5]])
