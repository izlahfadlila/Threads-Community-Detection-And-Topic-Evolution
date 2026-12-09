import re
from pathlib import Path
import pandas as pd


# ============================================================
# 1. KONFIGURASI FOLDER & PARAMETER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
COMMUNITY_DIR = BASE_DIR / "Community"
OUTPUT_DIR = COMMUNITY_DIR / "hasil_kol"

# Bobot sama rata (equal weighting) untuk Composite KOL Score
W_IN_STRENGTH = 1 / 3
W_PAGERANK = 1 / 3
W_BETWEENNESS = 1 / 3

TOP_N_PER_QUARTER = 20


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
    s_min = s.min()
    s_max = s.max()
    if s_max == s_min:
        return pd.Series(0.0, index=s.index)
    return (s - s_min) / (s_max - s_min)


def load_and_score_quarter(file_path, label):
    """Membaca file kuartal, menormalisasi metrik, dan menghitung Composite KOL Score."""
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    df["username"] = df["username"].astype(str).str.strip().str.lower()
    df["quarter"] = label

    for col in ["in_degree", "out_degree", "in_strength", "out_strength", "betweenness_normalized", "pagerank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Jika ada duplikat username dalam 1 file, ambil yang in_strength terbesar
    if df["username"].duplicated().any():
        df = df.sort_values("in_strength", ascending=False).drop_duplicates("username").reset_index(drop=True)

    # Normalisasi Min-Max per kuartal agar antar-metrik setara (skala 0-1)
    df["norm_in_strength"] = minmax_norm(df["in_strength"])
    df["norm_pagerank"] = minmax_norm(df["pagerank"])
    df["norm_betweenness"] = minmax_norm(df["betweenness_normalized"])

    # Composite KOL Score
    df["kol_score"] = (
        W_IN_STRENGTH * df["norm_in_strength"]
        + W_PAGERANK * df["norm_pagerank"]
        + W_BETWEENNESS * df["norm_betweenness"]
    )

    # Rasio dialog (proporsi out_strength terhadap total interaksi)
    total_str = df["in_strength"] + df["out_strength"]
    df["out_ratio"] = (df["out_strength"] / total_str.replace(0, pd.NA)).fillna(0.0)

    # Klasifikasi tipe peran KOL pada kuartal tersebut
    def classify_role(row):
        if row["norm_betweenness"] >= 0.30 and row["norm_betweenness"] >= row["norm_in_strength"]:
            return "Information Broker (Bridge)"
        if row["out_ratio"] < 0.15:
            return "Broadcaster / Content Hub"
        return "Conversational KOL"

    df["kol_role"] = df.apply(classify_role, axis=1)

    # Urutkan dari KOL Score tertinggi dan beri peringkat
    df = df.sort_values(
        by=["kol_score", "in_strength", "pagerank"],
        ascending=[False, False, False]
    ).reset_index(drop=True)
    df["kol_rank"] = df.index + 1

    # Pembulatan kolom skor agar rapi saat dibaca di Excel/skripsi
    for col in ["norm_in_strength", "norm_pagerank", "norm_betweenness", "kol_score", "out_ratio"]:
        df[col] = df[col].round(4)

    return df


# ============================================================
# 3. ANALISIS LONGITUDINAL (SUSTAINED KOL VS VIRAL KOL)
# ============================================================

def build_longitudinal_kol(all_quarters_df):
    """
    Menggabungkan seluruh kuartal untuk mengidentifikasi:
    - Sustained KOL (berpengaruh lintas banyak kuartal)
    - Event-Driven / Viral KOL (sangat dominan tetapi hanya di 1 kuartal)
    """
    df = all_quarters_df.copy()
    df["is_top20"] = (df["kol_rank"] <= TOP_N_PER_QUARTER).astype(int)
    df["is_top10"] = (df["kol_rank"] <= 10).astype(int)

    agg = (
        df.groupby("username")
        .agg(
            quarters_active=("quarter", "nunique"),
            times_in_top20=("is_top20", "sum"),
            times_in_top10=("is_top10", "sum"),
            best_rank=("kol_rank", "min"),
            quarters_list=("quarter", lambda s: ", ".join(s)),
            dominant_role=("kol_role", lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]),
            total_in_strength=("in_strength", "sum"),
            total_out_strength=("out_strength", "sum"),
            avg_pagerank=("pagerank", "mean"),
            max_betweenness_norm=("betweenness_normalized", "max"),
            sum_kol_score=("kol_score", "sum"),
            avg_kol_score=("kol_score", "mean"),
        )
        .reset_index()
    )

    total_str = agg["total_in_strength"] + agg["total_out_strength"]
    agg["overall_out_ratio"] = (agg["total_out_strength"] / total_str.replace(0, pd.NA)).fillna(0.0).round(4)

    # Klasifikasi KOL Longitudinal (khusus aktor yang pernah masuk Top 20 atau aktif >= 3 kuartal)
    def classify_longitudinal(row):
        if row["quarters_active"] >= 3 and row["times_in_top20"] >= 2:
            return "Sustained Core KOL (Multi-Kuartal)"
        if row["quarters_active"] >= 2 and row["times_in_top20"] >= 1:
            return "Emerging / Recurring KOL"
        if row["quarters_active"] == 1 and row["times_in_top20"] >= 1:
            return "Event-Driven / Viral KOL (Sesaat)"
        if row["quarters_active"] >= 3:
            return "Loyal Core Participant (Non-Top20)"
        return "Regular / Transient User"

    agg["kol_type_longitudinal"] = agg.apply(classify_longitudinal, axis=1)

    agg["avg_pagerank"] = agg["avg_pagerank"].round(6)
    agg["max_betweenness_norm"] = agg["max_betweenness_norm"].round(6)
    agg["sum_kol_score"] = agg["sum_kol_score"].round(4)
    agg["avg_kol_score"] = agg["avg_kol_score"].round(4)

    # Simpan ranking KOL utama (yang pernah masuk Top 20 ATAU aktif >= 3 kuartal)
    kol_candidates = agg[
        (agg["times_in_top20"] >= 1) | (agg["quarters_active"] >= 3)
    ].sort_values(
        by=["sum_kol_score", "quarters_active", "total_in_strength"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    return kol_candidates, agg


# ============================================================
# 4. PROGRAM UTAMA
# ============================================================

def main():
    if not COMMUNITY_DIR.exists():
        raise FileNotFoundError(f"Folder Community tidak ditemukan: {COMMUNITY_DIR}")

    files = find_community_files(COMMUNITY_DIR)
    if not files:
        raise FileNotFoundError(f"Tidak ditemukan file community_Q*_YYYY.csv di {COMMUNITY_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("IDENTIFIKASI KEY OPINION LEADER (KOL) BERBASIS SNA MULTI-KRITERIA")
    print(f"Formula  : (Norm In-Strength + Norm PageRank + Norm Betweenness) / 3")
    print(f"Kuartal  : {[label for label, _ in files]}")
    print("=" * 75)

    all_dfs = []
    top10_frames = []

    export_cols = [
        "quarter", "kol_rank", "username", "community_id", "community_size",
        "in_degree", "out_degree", "in_strength", "out_strength",
        "pagerank", "betweenness_normalized",
        "norm_in_strength", "norm_pagerank", "norm_betweenness",
        "kol_score", "out_ratio", "kol_role"
    ]

    for label, file_path in files:
        df_q = load_and_score_quarter(file_path, label)
        all_dfs.append(df_q)

        # Simpan Top 20 KOL per kuartal
        top20 = df_q[export_cols].head(TOP_N_PER_QUARTER)
        top20.to_csv(OUTPUT_DIR / f"kol_top20_{label}.csv", index=False, encoding="utf-8-sig")

        top10_frames.append(df_q[export_cols].head(10))

        print(f"\n--- TOP 5 KOL {label} ---")
        print(
            df_q[["kol_rank", "username", "community_id", "in_strength", "out_strength",
                  "betweenness_normalized", "pagerank", "kol_score", "kol_role"]]
            .head(5)
            .to_string(index=False)
        )

    # Simpan gabungan Top 10 seluruh kuartal (praktis untuk tabel Bab 4)
    df_top10_all = pd.concat(top10_frames, ignore_index=True)
    df_top10_all.to_csv(OUTPUT_DIR / "kol_top10_semua_kuartal.csv", index=False, encoding="utf-8-sig")

    # Analisis KOL Longitudinal
    all_combined = pd.concat(all_dfs, ignore_index=True)
    kol_longitudinal, full_agg = build_longitudinal_kol(all_combined)

    kol_longitudinal.to_csv(OUTPUT_DIR / "kol_longitudinal_ranking.csv", index=False, encoding="utf-8-sig")

    # Ringkasan kategori KOL
    cat_summary = (
        kol_longitudinal["kol_type_longitudinal"]
        .value_counts()
        .reset_index()
    )
    cat_summary.columns = ["kol_type_longitudinal", "jumlah_akun"]
    cat_summary.to_csv(OUTPUT_DIR / "ringkasan_kategori_kol.csv", index=False, encoding="utf-8-sig")

    print("\n" + "=" * 75)
    print("RINGKASAN KATEGORI KOL LINTAS 6 KUARTAL")
    print("=" * 75)
    print(cat_summary.to_string(index=False))

    print("\n" + "=" * 75)
    print("TOP 15 KOL LONGITUDINAL (BERDASARKAN AKUMULASI KOL SCORE)")
    print("=" * 75)
    print(
        kol_longitudinal[
            ["username", "quarters_active", "times_in_top20", "best_rank",
             "total_in_strength", "total_out_strength", "sum_kol_score", "kol_type_longitudinal"]
        ]
        .head(15)
        .to_string(index=False)
    )

    print("\n" + "=" * 75)
    print("DAFTAR SUSTAINED CORE KOL (AKTIF >= 3 KUARTAL & MIN. 2x TOP 20)")
    print("=" * 75)
    sustained = kol_longitudinal[kol_longitudinal["kol_type_longitudinal"] == "Sustained Core KOL (Multi-Kuartal)"]
    if not sustained.empty:
        print(
            sustained[
                ["username", "quarters_active", "times_in_top20", "quarters_list",
                 "total_in_strength", "total_out_strength", "sum_kol_score", "dominant_role"]
            ]
            .to_string(index=False)
        )
    else:
        print("Tidak ada akun yang memenuhi kriteria Sustained Core KOL.")

    print("\n" + "=" * 75)
    print(f"SELESAI! Seluruh hasil KOL tersimpan di:\n{OUTPUT_DIR}")
    print("=" * 75)


if __name__ == "__main__":
    main()
