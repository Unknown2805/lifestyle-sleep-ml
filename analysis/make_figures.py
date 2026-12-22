"""Grafik hasil model dan diagram untuk laporan (Gambar 5-11).

Jalankan SETELAH train_model.py: python analysis/make_figures.py
(Gambar 1-4 dibuat oleh eda.py.)
"""
import json

import joblib
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle
from sklearn.model_selection import train_test_split

from common import ROOT, plt, save
from train_model import (MODEL_PATH, RANDOM_STATE, TARGET_COL, TEST_SIZE,
                         find_dataset_path, load_and_clean_data)

NAVY, TEAL, BROWN, RED = "#1b2a4a", "#3d6e7e", "#b57a41", "#b84a3a"
LIGHT, GREY, MUTED = "#cbd5e1", "#94a3b8", "#475569"

# Ukuran kanvas dipertahankan persis (tanpa bbox "tight") agar pas di laporan.
plt.rcParams.update({
    "savefig.dpi": 300, "savefig.bbox": "standard", "font.size": 7.5,
    "axes.titlesize": 9.5, "axes.titlecolor": NAVY, "axes.labelsize": 8,
    "axes.edgecolor": GREY, "grid.linestyle": "--", "grid.alpha": 0.2,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 6.3,
})

meta = json.loads((ROOT / "backend/models/model_metadata.json").read_text(encoding="utf-8"))
ev = json.loads((ROOT / "backend/models/evaluation.json").read_text(encoding="utf-8"))

models = meta["all_models"]
best = ev["best_model"]
best_m = meta["best_model"]
y_test = np.array(ev["y_test"])
test_index = np.array(ev["test_index"])
n_train, n_test = meta["n_train"], meta["n_test"]
x = np.arange(len(models))
SEARCH = {"RandomizedSearchCV": "RandomSearch", "GridSearchCV": "GridSearch"}
model_labels = [f"{m['model']}\n({SEARCH[m['search']]})" for m in models]


def id_num(value, digits):
    """Format angka dengan koma desimal."""
    return f"{value:.{digits}f}".replace(".", ",")


def title(fig, text):
    fig.suptitle(text, fontsize=11, fontweight="bold", color=NAVY, y=0.975)


# ------------------------------------------------------------------ diagram: alat bantu
def canvas(size, width, height):
    fig = plt.figure(figsize=size)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    return fig, ax


def box(ax, x0, y0, w, h, edge, face="white", radius=14, lw=1.0, ls="-"):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                edgecolor=edge, facecolor=face, linewidth=lw, linestyle=ls))


def text(ax, x0, y0, s, size=7, color=NAVY, **kw):
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    ax.text(x0, y0, s, fontsize=size, color=color, **kw)


def arrow(ax, start, end, color, lw=1.4, style="-|>", ls="-"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls,
                                shrinkA=0, shrinkB=0, mutation_scale=10))


# ------------------------------------------------------------------ Gambar 5: CRISP-DM
def diagram_crispdm():
    fig, ax = canvas((9.323, 4.423), 1568, 744)
    text(ax, 784, 63, "Alur Metodologi CRISP-DM & Pipeline Pemodelan Proyek Lelap", 11.5, fontweight="bold")
    text(ax, 784, 108, f"End-to-End Supervised Regression (Target: {TARGET_COL})", 8.5, MUTED)

    phases = [
        ("1. Business\nUnderstanding", "Masalah kualitas tidur\n& kesiapan fokus;\nformulasi regresi"),
        ("2. Data\nUnderstanding", "Dataset Kaggle;\n13 kolom awal;\nEDA & cek duplikat"),
        ("3. Data\nPreparation", f"Buang Person ID;\ndedup ({meta['rows_after_cleaning']} unik);\nsplit {n_train} / {n_test}"),
        ("4. Modeling", "3 Model + Pipeline:\nRidge, Random Forest,\nCatBoost"),
        ("5. Evaluation", "CV 5-fold, tuning,\nMAE/RMSE/R², Repeated\nCV 5×5 & Perm. Imp."),
        ("6. Deployment", "Serialisasi .joblib;\nREST API Flask &\nWeb Interaktif"),
    ]
    colors = [(NAVY, "#e6ecf6"), (TEAL, "#e5f0f2"), (BROWN, "#fbf3e8")] * 2
    for i, ((head, body), (edge, face)) in enumerate(zip(phases, colors)):
        left = 43 + i * 253.4
        box(ax, left, 146, 239, 200, edge, face, 18, 1.4)
        box(ax, left, 146, 239, 78, edge, edge, 18, 1.4)
        text(ax, left + 119.5, 184, head, 8, "white", fontweight="bold")
        text(ax, left + 119.5, 281, body, 7)
        if i < 5:
            arrow(ax, (left + 236, 246), (left + 256, 246), MUTED, 2)
    arrow(ax, (784, 350), (784, 409), GREY, 1.2, ls="--")

    box(ax, 43, 412, 1482, 268, LIGHT, "#f8fafc", 20, 1.2, "--")
    text(ax, 784, 447, "Detail Pipeline Anti Data-Leakage (backend/train_model.py)", 8.8, fontweight="bold")
    steps = [
        (82, 253, f"Train–Test Split\n(test_size={TEST_SIZE}, seed={RANDOM_STATE})",
         f"X_train: {n_train} baris\nX_test: {n_test} baris\n(dikunci di awal)"),
        (373, 331, "ColumnTransformer\n(fit hanya di train fold)",
         "8 Num → StandardScaler\n3 Kat → OneHotEncoder\n(handle_unknown=ignore)"),
        (741, 331, "Tuning & KFold 5-Fold\n(hanya pada X_train)",
         "Ridge: GridSearchCV (10)\nRF: RandomSearch (40)\nCatBoost: RandomSearch (40)"),
        (1109, 377, "Seleksi & Serialisasi\n(sleep_quality_model.joblib)",
         f"Pilih cv_mae terendah:\n{best} ({id_num(best_m['cv_mae'], 4)}) →\nPipeline + metadata + eval JSON"),
    ]
    for i, (left, width, head, body) in enumerate(steps):
        box(ax, left, 486, width, 156, NAVY)
        text(ax, left + width / 2, 531, head, 6.8, fontweight="bold")
        text(ax, left + width / 2, 597, body, 6.2, MUTED)
        if i < 3:
            arrow(ax, (left + width + 4, 564), (steps[i + 1][0] - 4, 564), TEAL)
    save(fig, "diagram_1_crispdm.png")


# ------------------------------------------------------------------ Gambar 11: arsitektur
def diagram_arsitektur():
    fig, ax = canvas((9.523, 4.073), 1568, 671)
    text(ax, 784, 58, 'Arsitektur Deployment Aplikasi Web Interaktif "Lelap" (Flask + Joblib)',
         11.5, fontweight="bold")

    box(ax, 43, 141, 323, 357, TEAL, "#e5f0f2", 18, 1.4)
    text(ax, 204, 188, "CLIENT / BROWSER", 7.8, TEAL, fontweight="bold")
    text(ax, 204, 262, "frontend/index.html", 7.3, fontweight="bold")
    text(ax, 204, 378, "• Form profil gaya hidup\n   (11 fitur input)\n• Hasil prediksi & skor\n"
         "   kesiapan fokus\n• Komparasi skenario\n   baseline vs saat ini\n• Grafik fitur penting", 6.5)

    box(ax, 455, 109, 591, 463, NAVY, "#e6ecf6", 20, 1.4)
    text(ax, 750, 151, "BACKEND API (backend/app.py — Flask + Gunicorn)", 7.8, fontweight="bold")
    rows = [
        (184, 80, TEAL, "GET /   |   GET /api/health\nGET /api/feature-importance"),
        (281, 76, TEAL, "POST /api/predict   &   POST /api/compare"),
        (374, 77, BROWN, "compute_focus_index()\n[Heuristik: 45% tidur, 25% durasi, 20% stres, 10% aktivitas]"),
        (468, 74, RED, "POST /api/retrain  [Header X-Retrain-Token / HMAC]"),
    ]
    for top, h, color, label in rows:
        box(ax, 488, top, 526, h, color)
        text(ax, 751, top + h / 2, label, 6.4, fontweight="bold")

    # app.py hanya memuat .joblib dan model_metadata.json
    box(ax, 1133, 126, 392, 320, BROWN, "#fbf3e8", 18, 1.4)
    text(ax, 1329, 171, "ARTEFAK MODEL (models/)", 7.8, BROWN, fontweight="bold")
    text(ax, 1329, 290, "sleep_quality_model.joblib\n(StandardScaler + OneHot\n+ CatBoostRegressor)\n\n"
         "model_metadata.json\n(Metrik, CV, Importance)", 6.5)
    box(ax, 1135, 470, 388, 99, MUTED, "#f1f5f9")
    text(ax, 1329, 519, "Konfigurasi Produksi\nProcfile • render.yaml • requirements.txt", 6.3, MUTED)

    arrow(ax, (368, 308), (453, 308), NAVY, 1.6)
    text(ax, 410, 279, "JSON\nRequest", 6)
    arrow(ax, (453, 357), (368, 357), TEAL, 1.6)
    text(ax, 410, 388, "Prediksi\n+ Skor", 6, TEAL)
    arrow(ax, (1049, 305), (1131, 305), BROWN, 1.4, "<|-|>")
    text(ax, 1090, 270, "joblib.\nload()", 6, BROWN)
    text(ax, 784, 623, "Catatan: Output murni ML adalah prediksi_kualitas_tidur (skor 1–10); "
         "indeks_kesiapan_fokus dihitung secara deterministik dari rumus pembobotan.",
         6.8, MUTED, style="italic")
    save(fig, "diagram_2_arsitektur.png")


# ------------------------------------------------------------------ Gambar 6: perbandingan
def fig_perbandingan():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.33, 4.457))
    fig.subplots_adjust(left=0.078, right=0.99, top=0.8, bottom=0.11, wspace=0.23)
    err = dict(ecolor=MUTED, capsize=3, error_kw=dict(lw=0.9))

    def bars(ax, offset, width, values, color, label, offset_label, yerr=None):
        ax.bar(x + offset, values, width, color=color, label=label, yerr=yerr,
               edgecolor=GREY if color == LIGHT else "none", **(err if yerr else {}))
        for i, v in enumerate(values):
            top = v + (yerr[i] if yerr else 0)
            ax.text(x[i] + offset, top + offset_label, f"{v:.4f}", rotation=90,
                    ha="center", va="bottom", fontsize=5.6, color=NAVY)

    w = 0.195
    bars(a, -1.5 * w, w, [m["baseline"]["cv_mae"] for m in models], LIGHT, "CV MAE (Baseline)", 0.008)
    bars(a, -0.5 * w, w, [m["cv_mae"] for m in models], NAVY, "CV MAE (Tuned)", 0.008)
    bars(a, 0.5 * w, w, [m["test_mae"] for m in models], TEAL, f"Test MAE (Tuned, n={n_test})", 0.008)
    bars(a, 1.5 * w, w, [m["repeated_cv"]["mae_mean"] for m in models], BROWN,
         "Repeated CV 5×5 (±SD)", 0.008, [m["repeated_cv"]["mae_std"] for m in models])
    a.set_ylim(0, 0.525)
    a.set_ylabel("Mean Absolute Error (MAE)\n(lebih rendah lebih baik)")
    a.set_title("(a) Perbandingan MAE Antar-Protokol", fontweight="bold")

    w = 0.26
    bars(b, -w, w, [m["baseline"]["test_r2"] for m in models], LIGHT, "Test R² (Baseline)", 0.008)
    bars(b, 0, w, [m["test_r2"] for m in models], TEAL, f"Test R² (Tuned, n={n_test})", 0.008)
    bars(b, w, w, [m["repeated_cv"]["r2_mean"] for m in models], NAVY,
         "Repeated CV 5×5 R² (±SD)", 0.008, [m["repeated_cv"]["r2_std"] for m in models])
    b.set_ylim(0.5, 1.155)
    b.set_ylabel("Koefisien Determinasi (R²)\n(lebih tinggi lebih baik)")
    b.set_title("(b) Perbandingan R² (Test & Repeated CV)", fontweight="bold")

    for ax in (a, b):
        ax.set_xticks(x, model_labels, fontsize=7)
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper left" if ax is a else "upper center", ncol=2)
    title(fig, "Perbandingan Performa Tiga Algoritma Machine Learning")
    save(fig, "hasil_1_perbandingan_model.png")


# ------------------------------------------------------------------ Gambar 7: prediksi vs aktual
def fig_prediksi():
    best_res = np.array(ev["predictions"][best]["tuned"]) - y_test
    k = int(np.argmax(np.abs(best_res)))
    rng = np.random.default_rng(RANDOM_STATE)
    fig, axes = plt.subplots(1, 3, figsize=(9.33, 3.53), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.72, bottom=0.145, wspace=0.07)
    for ax, m, color in zip(axes, models, (NAVY, TEAL, BROWN)):
        pred = np.array(ev["predictions"][m["model"]]["tuned"])
        jitter = rng.uniform(-0.08, 0.08, len(y_test))
        others = np.arange(len(y_test)) != k
        ax.plot([4, 9.45], [4, 9.45], "--", color=GREY, lw=1, label="Prediksi ideal (y = ŷ)")
        ax.scatter((y_test + jitter)[others], pred[others], s=32, color=color, alpha=0.82,
                   edgecolor="white", linewidth=0.5)
        ax.scatter(y_test[k], pred[k], s=62, marker="D", color=RED, edgecolor="white",
                   label=f"idx={test_index[k]}", zorder=4)
        ax.annotate(f"idx={test_index[k]}\n({pred[k]:.2f})", (y_test[k], pred[k]),
                    (y_test[k] + 0.55, pred[k]), fontsize=6.4, fontweight="bold", color=RED,
                    va="center", arrowprops=dict(arrowstyle="-", color=RED, lw=0.8))
        ax.set_xlim(4, 9.45)
        ax.set_ylim(4, 9.45)
        ax.set_title(f"{m['model']} Tuned\nMAE={m['test_mae']:.4f} | R²={m['test_r2']:.4f}",
                     fontweight="bold", fontsize=8.5)
        ax.set_xlabel("Nilai Aktual Quality of Sleep")
    axes[0].set_ylabel("Nilai Prediksi Model (ŷ)")
    axes[0].legend(loc="upper left")
    title(fig, f"Prediksi vs Nilai Aktual pada Data Uji (n = {n_test}, jitter horizontal kecil untuk keterbacaan)")
    save(fig, "hasil_2_prediksi_vs_aktual.png")


# ------------------------------------------------------------------ Gambar 8: residual
def fig_residual():
    pred = np.array(ev["predictions"][best]["tuned"])
    res = pred - y_test  # definisi di Tabel 5: prediksi - aktual
    mae = np.abs(res).mean()
    order = np.argsort(-np.abs(res), kind="stable")
    k = order[0]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.17, 3.787))
    fig.subplots_adjust(left=0.072, right=0.985, top=0.77, bottom=0.14, wspace=0.18)

    others = np.arange(len(res)) != k
    for level in (mae, -mae):
        a.axhline(level, color=GREY, ls=":", lw=1, label=f"±MAE ({id_num(mae, 3)})" if level > 0 else None)
    a.axhline(0, color=NAVY, ls="--", lw=1)
    a.scatter(pred[others], res[others], s=34, color=TEAL, alpha=0.85, edgecolor="white",
              label=f"Sampel uji lain ({n_test - 1} baris)")
    a.scatter(pred[k], res[k], s=64, marker="D", color=RED, edgecolor="white",
              label=f"Pencilan: idx={test_index[k]}")
    for rank, i in enumerate(order[:3]):
        label = f"idx={test_index[i]}\nres = {res[i]:+.2f}".replace(".", ",").replace("-", "−")
        offset = (0.55, 0.12) if rank == 0 else (-1.45, 0.2 if res[i] > 0 else -0.02)
        a.annotate(label, (pred[i], res[i]), (pred[i] + offset[0], res[i] + offset[1]),
                   fontsize=6.3, va="center", color=RED if rank == 0 else MUTED,
                   fontweight="bold" if rank == 0 else "normal",
                   arrowprops=dict(arrowstyle="->", color=RED if rank == 0 else MUTED, lw=0.7))
    a.set_xlim(4.1, 9.25)
    a.set_xlabel(f"Nilai Prediksi {best} Tuned (ŷ)")
    a.set_title("(a) Residual terhadap Nilai Prediksi", fontweight="bold")
    a.legend(loc="lower right")

    colors = [RED if r == 0 else BROWN if r < 4 else NAVY for r in range(len(res))]
    b.bar(range(len(res)), res[order], color=colors, alpha=0.9)
    b.axhline(0, color=NAVY, lw=0.8)
    b.set_xticks(range(len(res)), test_index[order], rotation=90, fontsize=6.3)
    b.set_xlabel("Indeks Data Uji (test_index setelah deduplikasi)")
    b.set_title("(b) Besar Residual per Indeks Data Uji (Terurut)", fontweight="bold")
    sse = 100 * res[k] ** 2 / np.sum(res ** 2)
    sae = 100 * abs(res[k]) / np.abs(res).sum()
    b.text(0.985, 0.06, f"idx={test_index[k]} menyumbang {id_num(sse, 1)}% SSE\ndan {id_num(sae, 1)}% SAE total",
           transform=b.transAxes, ha="right", va="bottom", fontsize=6.3, color=RED,
           bbox=dict(boxstyle="round", fc="#fbedea", ec=RED, lw=0.7))
    for ax in (a, b):
        ax.set_ylim(-2.0, 1.15)
        ax.set_ylabel("Residual (ŷ − y)")
    title(fig, f"Analisis Residual Model Terpilih ({best} Tuned, n = {n_test})")
    save(fig, "hasil_3_residual.png")


# ------------------------------------------------------------------ Gambar 10: feature importance
def fig_importance():
    native = meta["feature_importance"][::-1]
    perm = ev["permutation_importance"][::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.33, 4.247))
    fig.subplots_adjust(left=0.155, right=0.99, top=0.76, bottom=0.11, wspace=0.44)

    values = [f["importance"] for f in native]
    a.barh([f["feature"] for f in native], values, height=0.75,
           color=[NAVY if v > 20 else TEAL for v in values])
    for i, v in enumerate(values):
        a.text(v + 0.6, i, f"{v:.2f}%", va="center", fontsize=6.3, color=NAVY)
    a.set_xlim(0, max(values) * 1.2)
    a.set_xlabel("Kontribusi Relatif (%)")
    a.set_title(f"(a) Built-in Feature Importance\n(Top {len(native)} Kolom Pasca One-Hot, "
                f"Total {id_num(sum(values), 2)}%)", fontweight="bold", fontsize=8)

    mean = [p["mean"] for p in perm]
    std = [p["std"] for p in perm]
    b.barh([p["feature"] for p in perm], mean, height=0.7, xerr=std, capsize=2.5, ecolor=MUTED,
           color=[NAVY if v > 0.2 else RED if v < 0 else BROWN for v in mean], error_kw=dict(lw=0.9))
    for i, (v, s) in enumerate(zip(mean, std)):
        b.text(max(v, 0) + s + 0.008, i, f"{v:.4f}", va="center", fontsize=6.2,
               color=RED if v < 0 else NAVY)
    b.axvline(0, color=NAVY, lw=0.8)
    b.set_xlim(-0.025, max(mean) * 1.37)
    b.set_xlabel("Peningkatan MAE saat Fitur Diacak (±SD)")
    b.set_title(f"(b) Permutation Importance\n({len(perm)} Fitur Asli, Data Uji, n_repeats = 30)",
                fontweight="bold", fontsize=8)
    for ax in (a, b):
        ax.grid(axis="y", visible=False)
    title(fig, f"Interpretasi Fitur Dominan pada Model {best} Tuned")
    save(fig, "hasil_4_feature_importance.png")


# ------------------------------------------------------------------ Gambar 9: konvergensi
def fig_konvergensi():
    df = load_and_clean_data(find_dataset_path())
    X = df.drop(columns=[TARGET_COL, "Sleep Disorder"], errors="ignore")
    y = df[TARGET_COL].astype(float)
    X_train, _, y_train, _ = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    pipeline = joblib.load(MODEL_PATH)["model"]
    Xt = pipeline.named_steps["preprocessor"].transform(X_train)
    rmse = np.array([np.sqrt(np.mean((y_train.to_numpy() - p) ** 2))
                     for p in pipeline.named_steps["model"].staged_predict(Xt)])
    n = len(rmse)
    it = np.arange(1, n + 1)
    tuned, base = best_m["test_rmse"], best_m["baseline"]["test_rmse"]

    fig, ax = plt.subplots(figsize=(8.33, 3.23))
    fig.subplots_adjust(left=0.067, right=0.988, top=0.89, bottom=0.14)
    ax.plot(it, rmse, color=NAVY, lw=2, label=f"Training RMSE (n_train = {n_train})")
    ax.axhline(tuned, color=RED, ls="--", lw=1.2,
               label=f"Test RMSE Tuned = {id_num(tuned, 4)} (n_test = {n_test})")
    ax.axhline(base, color=BROWN, ls=":", lw=1.4, label=f"Test RMSE Baseline = {id_num(base, 4)}")
    ax.fill_between(it, rmse, tuned, where=rmse < tuned, color=RED, alpha=0.07,
                    label="Celah generalisasi (indikasi overfitting)")
    marks = [(1, f"Iter 1\n{rmse[0]:.3f}", (14, 1.19)),
             (100, f"Iter 100\n{rmse[99]:.3f}", (105, 0.29)),
             (n, f"Iter {n}\n{rmse[-1]:.4f}", (n - 45, 0.18))]
    for i, label, pos in marks:
        ax.scatter(i, rmse[i - 1], s=24, color=NAVY, zorder=4)
        ax.annotate(label, (i, rmse[i - 1]), pos, fontsize=6.5, color=NAVY, va="center",
                    fontweight="bold" if i == n else "normal",
                    arrowprops=None if i == 1 else dict(arrowstyle="->", color=NAVY, lw=0.7))
    ax.set_xlim(0, n + 10)
    ax.set_ylim(0, 1.33)
    ax.set_xlabel("Iterasi Boosting (Tree)")
    ax.set_ylabel("RMSE")
    ax.legend(loc="upper right")
    ax.set_title(f"Kurva Konvergensi Training RMSE {best} Tuned vs Test RMSE ({n} Iterasi)",
                 fontweight="bold")
    save(fig, "hasil_5_konvergensi.png")


def tabel_hasil():
    rows = ["| Model | Pencarian | CV MAE baseline | CV MAE tuned | Test MAE | Test RMSE | Test R² | R² validasi berulang (5×5) | Parameter terbaik |",
            "|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        params = ", ".join(f"{k}={v}" for k, v in m["best_params"].items())
        rows.append(f"| {m['model']} | {m['search']} | {m['baseline']['cv_mae']:.4f} | {m['cv_mae']:.4f} | "
                    f"{m['test_mae']:.4f} | {m['test_rmse']:.4f} | {m['test_r2']:.4f} | "
                    f"{m['repeated_cv']['r2_mean']:.3f} ± {m['repeated_cv']['r2_std']:.3f} | {params} |")
    (ROOT / "analysis" / "tabel_hasil.md").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("  -> analysis/tabel_hasil.md")


if __name__ == "__main__":
    diagram_crispdm()        # Gambar 5
    fig_perbandingan()       # Gambar 6
    fig_prediksi()           # Gambar 7
    fig_residual()           # Gambar 8
    fig_konvergensi()        # Gambar 9
    fig_importance()         # Gambar 10
    diagram_arsitektur()     # Gambar 11
    tabel_hasil()
