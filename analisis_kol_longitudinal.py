import re
from pathlib import Path
import pandas as pd

# ============================================================
# 1. KONFIGURASI FOLDER & PARAMETER
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
GRAPH_DIR = BASE_DIR / "hasil_network" / "graph"
OUTPUT_DIR = BASE_DIR / "hasil_kol"

MIN_COMMUNITY_SIZE = 5
TOP_N_PER_QUARTER = 20

W_IN_STRENGTH = 1 / 3
W_PAGERANK = 1 / 3
W_BETWEENNESS = 1 / 3


# ============================================================
# 2. FUNGSI BANTUAN
# ============================================================
def find_community_files(graph_dir: Path):
    """Mencari seluruh file community_Q*_YYYY.csv di subfolder hasil_network/graph/Q*."""
    found = []
    pattern = re.compile(r"^community_(Q([1-4])_(\d{4}))\.csv$", re.IGNORECASE)

    for file_path in graph_dir.glob("Q*/community_Q*_*.csv"):
        match = pattern.match(file_path.name)
        if match:
            label = match.group(1).upper()
            q_num = int(match.group(2))
            year = int(match.group(3))
            found.append((year, q_num, label, file_path))

    found.sort(key=lambda x: (x[0], x[1]))
    return [(label, path) for _, _, label, path in found]


def minmax_norm(series: pd.Series) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce").fillna(0.0)
    s_min, s_max = s.min(), s.max()
    if s_max == s_min:
        return pd.Series(0.0, index=s.index)
    return (s - s_min) / (s_max - s_min)


def load_and_score_core_quarter(file_path: Path, label: str) -> pd.DataFrame:
    """Membaca data kuartal, memfilter komunitas inti (>= 5), dan menghitung Composite KOL Score."""
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    df["username"] = df["username"].astype(str).str.strip().str.lower()
    df["quarter"] = label

    for col in ["community_size", "in_degree", "out_degree", "in_strength", "out_strength", "betweenness_normalized", "pagerank"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    # Filter KHUSUS Komunitas Inti (|Ck| >= 5)
    df = df[df["community_size"] >= MIN_COMMUNITY_SIZE].copy()

    # Deduplikasi username jika ada, ambil in_strength terbesar
    if df["username"].duplicated().any():
        df = df.sort_values("in_strength", ascending=False).drop_duplicates("username").reset_index(drop=True)

    # Normalisasi Min-Max per kuartal (pada populasi komunitas inti)
    df["norm_in_strength"] = minmax_norm(df["in_strength"])
    df["norm_pagerank"] = minmax_norm(df["pagerank"])
    df["norm_betweenness"] = minmax_norm(df["betweenness_normalized"])

    # Composite KOL Score (bobot seimbang 1/3)
    df["kol_score"] = (
        W_IN_STRENGTH * df["norm_in_strength"]
        + W_PAGERANK * df["norm_pagerank"]
        + W_BETWEENNESS * df["norm_betweenness"]
    )

    df = df.sort_values(
        by=["kol_score", "in_strength", "pagerank"],
        ascending=[False, False, False]
    ).reset_index(drop=True)
    df["kol_rank"] = df.index + 1

    for col in ["norm_in_strength", "norm_pagerank", "norm_betweenness", "kol_score"]:
        df[col] = df[col].round(4)

    return df


# ============================================================
# 3. ANALISIS LONGITUDINAL (4 KATEGORI SESUAI REVISI)
# ============================================================
def build_longitudinal_kol(all_quarters_df: pd.DataFrame):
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
            total_in_strength=("in_strength", "sum"),
            total_out_strength=("out_strength", "sum"),
            avg_pagerank=("pagerank", "mean"),
            max_betweenness_norm=("betweenness_normalized", "max"),
            sum_kol_score=("kol_score", "sum"),
            avg_kol_score=("kol_score", "mean"),
        )
        .reset_index()
    )

    # Klasifikasi 4 Kategori (Recurring KOL digabung ke Sustained Core KOL)
    def classify_longitudinal(row):
        if row["quarters_active"] >= 2 and row["times_in_top20"] >= 1:
            return "Sustained Core KOL"
        if row["quarters_active"] == 1 and row["times_in_top20"] >= 1:
            return "KOL Satu Kuartal"
        if row["quarters_active"] >= 3:
            return "Partisipan Aktif Multi-Kuartal (Non-Top20)"
        return "Regular"

    agg["kategori_longitudinal"] = agg.apply(classify_longitudinal, axis=1)
    agg["avg_pagerank"] = agg["avg_pagerank"].round(6)
    agg["max_betweenness_norm"] = agg["max_betweenness_norm"].round(6)
    agg["sum_kol_score"] = agg["sum_kol_score"].round(4)
    agg["avg_kol_score"] = agg["avg_kol_score"].round(4)

    # Urutan kategori untuk ringkasan
    order_cats = [
        "Sustained Core KOL",
        "KOL Satu Kuartal",
        "Partisipan Aktif Multi-Kuartal (Non-Top20)",
        "Regular",
    ]

    total_users = len(agg)
    summary_rows = []
    for cat in order_cats:
        sub = agg[agg["kategori_longitudinal"] == cat].sort_values(
            by=["times_in_top20", "quarters_active", "sum_kol_score"],
            ascending=[False, False, False]
        )
        cnt = len(sub)
        pct = round((cnt / total_users * 100), 2) if total_users else 0.0
        examples = ", ".join(sub["username"].head(5).tolist()) if cat != "Regular" else "-"
        summary_rows.append({
            "kategori_longitudinal": cat,
            "jumlah_akun": cnt,
            "persentase": pct,
            "contoh_aktor_teratas": examples,
        })

    df_summary = pd.DataFrame(summary_rows)

    kol_candidates = agg[
        (agg["times_in_top20"] >= 1) | (agg["quarters_active"] >= 3)
    ].sort_values(
        by=["sum_kol_score", "quarters_active", "total_in_strength"],
        ascending=[False, False, False]
    ).reset_index(drop=True)

    return df_summary, kol_candidates, agg


# ============================================================
# 4. MAIN PROGRAM
# ============================================================
def main():
    files = find_community_files(GRAPH_DIR)
    if not files:
        raise FileNotFoundError(f"Tidak ditemukan file community_Q*_YYYY.csv di {GRAPH_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_dfs = []
    top20_frames = []

    export_cols = [
        "quarter", "kol_rank", "username", "community_id", "community_size",
        "in_strength", "out_strength", "pagerank", "betweenness_normalized",
        "norm_in_strength", "norm_pagerank", "norm_betweenness", "kol_score"
    ]

    for label, path in files:
        df_q = load_and_score_core_quarter(path, label)
        all_dfs.append(df_q)
        top20_frames.append(df_q[export_cols].head(TOP_N_PER_QUARTER))

    # Simpan Top 20 semua kuartal
    pd.concat(top20_frames, ignore_index=True).to_csv(
        OUTPUT_DIR / "kol_top20_semua_kuartal.csv", index=False, encoding="utf-8-sig"
    )

    all_combined = pd.concat(all_dfs, ignore_index=True)
    df_summary, kol_candidates, full_agg = build_longitudinal_kol(all_combined)

    df_summary.to_csv(OUTPUT_DIR / "ringkasan_kategori_kol.csv", index=False, encoding="utf-8-sig")
    kol_candidates.to_csv(OUTPUT_DIR / "kol_longitudinal_ranking.csv", index=False, encoding="utf-8-sig")

    print("=" * 75)
    print("RINGKASAN KATEGORI LONGITUDINAL KOL (KHUSUS KOMUNITAS INTI >= 5)")
    print(f"Total Akun Unik (Komunitas Inti): {len(full_agg)}")
    print("=" * 75)
    print(df_summary.to_string(index=False))
    print(f"\nFile tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
