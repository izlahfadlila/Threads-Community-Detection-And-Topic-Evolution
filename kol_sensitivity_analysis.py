import re
from pathlib import Path
import pandas as pd


# ============================================================
# 1. KONFIGURASI FOLDER & 25 SKENARIO BOBOT SENSITIVITAS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
COMMUNITY_DIR = BASE_DIR / "Community"
OUTPUT_DIR = COMMUNITY_DIR / "hasil_kol_sensitivitas"

# 25 Skenario Bobot: (w_in_strength, w_pagerank, w_betweenness)
# Syarat: w1 + w2 + w3 = 1.0 (simetris & adil untuk ketiga metrik)
WEIGHT_SCENARIOS = [
    # 1. Baseline Seimbang
    ("S01_Baseline_Equal",       1/3,  1/3,  1/3),
    # 2-7. Perturbasi Halus di Sekitar Baseline
    ("S02_Slight_InStr",         0.40, 0.30, 0.30),
    ("S03_Slight_PageRank",      0.30, 0.40, 0.30),
    ("S04_Slight_Betweenness",   0.30, 0.30, 0.40),
    ("S05_Pair_InStr_PR",        0.35, 0.35, 0.30),
    ("S06_Pair_InStr_Btw",       0.35, 0.30, 0.35),
    ("S07_Pair_PR_Btw",          0.30, 0.35, 0.35),
    # 8-13. Dominan In-Strength (Popularitas & Bobot Interaksi)
    ("S08_Dom_InStr_50a",        0.50, 0.25, 0.25),
    ("S09_Dom_InStr_50b",        0.50, 0.30, 0.20),
    ("S10_Dom_InStr_50c",        0.50, 0.20, 0.30),
    ("S11_Dom_InStr_60a",        0.60, 0.20, 0.20),
    ("S12_Dom_InStr_60b",        0.60, 0.30, 0.10),
    ("S13_Dom_InStr_70",         0.70, 0.20, 0.10),
    # 14-19. Dominan PageRank (Otoritas & Prestise)
    ("S14_Dom_PR_50a",           0.25, 0.50, 0.25),
    ("S15_Dom_PR_50b",           0.30, 0.50, 0.20),
    ("S16_Dom_PR_50c",           0.20, 0.50, 0.30),
    ("S17_Dom_PR_60a",           0.20, 0.60, 0.20),
    ("S18_Dom_PR_60b",           0.30, 0.60, 0.10),
    ("S19_Dom_PR_70",            0.20, 0.70, 0.10),
    # 20-25. Dominan Betweenness (Jembatan Informasi)
    ("S20_Dom_Btw_50a",          0.25, 0.25, 0.50),
    ("S21_Dom_Btw_50b",          0.30, 0.20, 0.50),
    ("S22_Dom_Btw_50c",          0.20, 0.30, 0.50),
    ("S23_Dom_Btw_60a",          0.20, 0.20, 0.60),
    ("S24_Dom_Btw_60b",          0.10, 0.30, 0.60),
    ("S25_Dom_Btw_70",           0.10, 0.20, 0.70),
]

N_SIM = len(WEIGHT_SCENARIOS)


# ============================================================
# 2. FUNGSI BANTUAN
# ============================================================

def find_community_files(community_dir):
    """Mencari dan mengurutkan file community_Q<1-4>_<YYYY>.csv secara kronologis."""
    found = []
    pattern = re.compile(r"^community_(Q([1-4])_(\d{4}))\.csv$", re.IGNORECASE)

    for file_path in community_dir.glob("community_Q*_*.csv"):
        match = pattern.match(file_path.name)
        if match:
            label = match.group(1).upper()
            q_num = int(match.group(2))
            year = int(match.group(3))
            found.append((year, q_num, label, file_path))

    found.sort(key=lambda x: (x[0], x[1]))
    return [(label, path) for _, _, label, path in found]


def minmax_norm(series):
    """Normalisasi Min-Max ke rentang [0, 1]."""
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    s_min, s_max = s.min(), s.max()
    if s_max == s_min:
        return pd.Series(0.0, index=s.index)
    return (s - s_min) / (s_max - s_min)


def load_normalized_quarter(file_path, label):
    """Membaca file kuartal dan menghitung normalisasi Min-Max ketiga metrik."""
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    df["username"] = df["username"].astype(str).str.strip().str.lower()

    for col in ["in_strength", "out_strength", "pagerank", "betweenness_normalized"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if df["username"].duplicated().any():
        df = df.sort_values("in_strength", ascending=False).drop_duplicates("username").reset_index(drop=True)

    df["norm_in_strength"] = minmax_norm(df["in_strength"])
    df["norm_pagerank"] = minmax_norm(df["pagerank"])
    df["norm_betweenness"] = minmax_norm(df["betweenness_normalized"])
    return df


# ============================================================
# 3. ANALISIS SENSITIVITAS 25 SIMULASI PER KUARTAL
# ============================================================

def run_sensitivity_for_quarter(label, file_path):
    df = load_normalized_quarter(file_path, label)

    # Kumpulkan skor dan ranking dari seluruh 25 simulasi
    sim_records = []
    rank_matrix = pd.DataFrame({"username": df["username"]})
    score_matrix = pd.DataFrame({"username": df["username"]})

    baseline_scores = None
    spearman_list = []

    for idx, (sc_name, w_in, w_pr, w_btw) in enumerate(WEIGHT_SCENARIOS, start=1):
        scores = (
            w_in * df["norm_in_strength"]
            + w_pr * df["norm_pagerank"]
            + w_btw * df["norm_betweenness"]
        )
        ranks = scores.rank(ascending=False, method="min").astype(int)

        score_matrix[sc_name] = scores
        rank_matrix[sc_name] = ranks

        # Ambil Top 5 pada simulasi ini
        order = scores.sort_values(ascending=False).index
        top5_users = df.loc[order[:5], "username"].tolist()
        top1_score = float(scores.loc[order[0]])

        # Korelasi Spearman terhadap baseline (Simulasi 1) pada Top 50 kandidat baseline
        if idx == 1:
            baseline_scores = scores
            top50_idx = order[:50]
            spearman_rho = 1.0
        else:
            spearman_rho = float(baseline_scores.loc[top50_idx].corr(scores.loc[top50_idx], method="spearman"))
        spearman_list.append(spearman_rho)

        sim_records.append({
            "simulasi": idx,
            "skenario": sc_name,
            "w_in_strength": round(w_in, 4),
            "w_pagerank": round(w_pr, 4),
            "w_betweenness": round(w_btw, 4),
            "kol_terpilih_rank1": top5_users[0],
            "skor_rank1": round(top1_score, 4),
            "rank2": top5_users[1],
            "rank3": top5_users[2],
            "rank4": top5_users[3],
            "rank5": top5_users[4],
            "spearman_vs_baseline_top50": round(spearman_rho, 4),
        })

    df_sim = pd.DataFrame(sim_records)

    # --------------------------------------------------------
    # HITUNG STABILITAS TIAP AKUN (SEPERTI SHEET SIMULASI DOSEN)
    # --------------------------------------------------------
    sim_cols = [s[0] for s in WEIGHT_SCENARIOS]
    ranks_only = rank_matrix[sim_cols]
    scores_only = score_matrix[sim_cols]

    stability = pd.DataFrame({
        "quarter": label,
        "username": df["username"],
        "community_id": df["community_id"],
        "in_strength": df["in_strength"],
        "out_strength": df["out_strength"],
        "pagerank": df["pagerank"].round(6),
        "betweenness_normalized": df["betweenness_normalized"].round(6),
        "frekuensi_menang_rank1": (ranks_only == 1).sum(axis=1),
        "stabilitas_rank1": ((ranks_only == 1).sum(axis=1) / N_SIM).round(4),
        "frekuensi_top3": (ranks_only <= 3).sum(axis=1),
        "stabilitas_top3": ((ranks_only <= 3).sum(axis=1) / N_SIM).round(4),
        "frekuensi_top5": (ranks_only <= 5).sum(axis=1),
        "stabilitas_top5": ((ranks_only <= 5).sum(axis=1) / N_SIM).round(4),
        "frekuensi_top10": (ranks_only <= 10).sum(axis=1),
        "stabilitas_top10": ((ranks_only <= 10).sum(axis=1) / N_SIM).round(4),
        "mean_rank": ranks_only.mean(axis=1).round(2),
        "std_rank": ranks_only.std(axis=1).round(2),
        "best_rank": ranks_only.min(axis=1),
        "worst_rank": ranks_only.max(axis=1),
        "mean_kol_score": scores_only.mean(axis=1).round(4),
    })

    # Fokus ke kandidat yang pernah masuk Top 10 minimal 1 kali
    stability_top = stability[stability["frekuensi_top10"] >= 1].sort_values(
        by=["frekuensi_menang_rank1", "frekuensi_top5", "mean_rank", "mean_kol_score"],
        ascending=[False, False, True, False]
    ).reset_index(drop=True)

    # Klasifikasi ketahanan (Robustness)
    def classify_robustness(row):
        if row["stabilitas_rank1"] >= 0.60:
            return "Sangat Stabil (Dominan Rank #1)"
        if row["stabilitas_top5"] >= 0.80:
            return "Stabil (Konsisten Top 5)"
        if row["stabilitas_top10"] >= 0.80:
            return "Cukup Stabil (Konsisten Top 10)"
        return "Sensitif terhadap Bobot"

    stability_top["kategori_stabilitas"] = stability_top.apply(classify_robustness, axis=1)

    # Simpan file hasil per kuartal
    sim_out = OUTPUT_DIR / f"simulasi_25_skenario_{label}.csv"
    stab_out = OUTPUT_DIR / f"stabilitas_kol_{label}.csv"

    df_sim.to_csv(sim_out, index=False, encoding="utf-8-sig")
    stability_top.to_csv(stab_out, index=False, encoding="utf-8-sig")

    # Ringkasan kuartal
    winner_counts = df_sim["kol_terpilih_rank1"].value_counts()
    main_winner = winner_counts.index[0]
    main_winner_freq = int(winner_counts.iloc[0])
    main_winner_stab = round(main_winner_freq / N_SIM, 4)
    avg_spearman = round(sum(spearman_list) / len(spearman_list), 4)
    n_consistent_top5 = int((stability_top["stabilitas_top5"] >= 0.80).sum())

    print("\n" + "=" * 75)
    print(f"ANALISIS SENSITIVITAS ({N_SIM} SIMULASI) - {label}")
    print("=" * 75)
    print(f"KOL Paling Sering Rank #1 : @{main_winner} ({main_winner_freq}/{N_SIM} simulasi | Stabilitas = {main_winner_stab*100:.1f}%)")
    winner_dict = {k: int(v) for k, v in winner_counts.items()}
    print(f"Jumlah Aktor Pernah #1    : {len(winner_counts)} akun -> {winner_dict}")
    print(f"Rata-rata Spearman (Top50): {avg_spearman}")
    print("\nTop 8 Kandidat Berdasarkan Stabilitas Peringkat:")
    print(
        stability_top[
            ["username", "frekuensi_menang_rank1", "stabilitas_rank1",
             "frekuensi_top5", "stabilitas_top5", "mean_rank", "std_rank", "kategori_stabilitas"]
        ]
        .head(8)
        .to_string(index=False)
    )

    return {
        "quarter": label,
        "jumlah_simulasi": N_SIM,
        "kol_terkuat_rank1": main_winner,
        "frekuensi_menang_rank1": main_winner_freq,
        "stabilitas_rank1": main_winner_stab,
        "jumlah_pemenang_berbeda": len(winner_counts),
        "aktor_konsisten_top5_min80pct": n_consistent_top5,
        "rata_rata_spearman_top50": avg_spearman,
    }


# ============================================================
# 4. MAIN PROGRAM
# ============================================================

def main():
    if not COMMUNITY_DIR.exists():
        raise FileNotFoundError(f"Folder Community tidak ditemukan: {COMMUNITY_DIR}")

    files = find_community_files(COMMUNITY_DIR)
    if not files:
        raise FileNotFoundError(f"Tidak ditemukan file community_Q*_YYYY.csv di {COMMUNITY_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print(f"ANALISIS SENSITIVITAS BOBOT IDENTIFIKASI KOL ({N_SIM} SIMULASI)")
    print(f"Input  : {COMMUNITY_DIR}")
    print(f"Output : {OUTPUT_DIR}")
    print("=" * 75)

    summaries = []
    for label, path in files:
        res = run_sensitivity_for_quarter(label, path)
        summaries.append(res)

    df_summary = pd.DataFrame(summaries)
    summary_out = OUTPUT_DIR / "ringkasan_sensitivitas_semua_kuartal.csv"
    df_summary.to_csv(summary_out, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 75)
    print("RINGKASAN SENSITIVITAS KOL SELURUH KUARTAL (25 SIMULASI / KUARTAL)")
    print("=" * 75)
    print(df_summary.to_string(index=False))
    print(f"\nSELESAI! Seluruh file tersimpan di:\n{OUTPUT_DIR}")


if __name__ == "__main__":
    main()
