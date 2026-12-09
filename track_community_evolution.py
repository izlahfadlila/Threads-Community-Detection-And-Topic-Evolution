import re
from pathlib import Path
import pandas as pd


# ============================================================
# 1. KONFIGURASI FOLDER & PARAMETER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
COMMUNITY_DIR = BASE_DIR / "Community"
OUTPUT_DIR = COMMUNITY_DIR / "hasil_evolusi"

# Batas minimal anggota komunitas inti (sesuai Bab 3: abaikan noise <= 4 user)
MIN_COMMUNITY_SIZE = 5


# ============================================================
# 2. MENCARI & MENGURUTKAN FILE KUARTAL SECARA KRONOLOGIS
# ============================================================

def find_community_files(community_dir):
    """
    Mencari seluruh file community_Q<1-4>_<YYYY>.csv di folder Community
    lalu mengurutkannya secara kronologis (tahun, lalu kuartal).
    """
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


def load_community_df(file_path, label):
    """Membaca file komunitas dan menormalisasi username agar konsisten lintas kuartal."""
    df = pd.read_csv(file_path, encoding="utf-8-sig")
    df["username"] = df["username"].astype(str).str.strip().str.lower()
    df["quarter_label"] = label

    # Pastikan community_size tersedia dan numerik
    if "community_size" not in df.columns:
        sizes = df["community_id"].value_counts().to_dict()
        df["community_size"] = df["community_id"].map(sizes)

    # Jika ada duplikat username dalam 1 file, ambil yang total strength terbesar
    if df["username"].duplicated().any():
        df["_tot"] = df["in_strength"].fillna(0) + df["out_strength"].fillna(0)
        df = df.sort_values("_tot", ascending=False).drop_duplicates("username").drop(columns=["_tot"])

    return df


def get_top_influencers_map(df):
    """Mengambil Top 3 username berdasarkan PageRank/In-Strength di tiap community_id."""
    rank_col = "pagerank" if "pagerank" in df.columns else "in_strength"
    top_map = {}
    for cid, grp in df.groupby("community_id"):
        top_users = (
            grp.sort_values(by=rank_col, ascending=False)["username"]
            .head(3)
            .tolist()
        )
        top_map[cid] = ", ".join(top_users)
    return top_map


def classify_actor_trend(row, q_prev, q_next):
    """Klasifikasi singkat dinamika interaksi aktor antar dua kuartal berurutan."""
    prev_in = row[f"{q_prev}_in_strength"]
    prev_out = row[f"{q_prev}_out_strength"]
    next_in = row[f"{q_next}_in_strength"]
    next_out = row[f"{q_next}_out_strength"]

    prev_tot = prev_in + prev_out
    next_tot = next_in + next_out

    if prev_out == 0 and next_out == 0:
        return "One-Way Broadcaster"
    if prev_in == 0 and next_in > 0 and next_tot > prev_tot * 1.5:
        return "Role Shift (Komentator -> Aktor Inti)"
    if next_tot >= prev_tot * 1.5:
        return "Rising (Meningkat)"
    if next_tot <= prev_tot * 0.5:
        return "Declining (Menurun)"
    return "Stable (Stabil)"


# ============================================================
# 3. ANALISIS TRANSISI ANTAR DUA KUARTAL BERURUTAN
# ============================================================

def analyze_pair(q_prev, df_prev, q_next, df_next):
    inf_prev = get_top_influencers_map(df_prev)
    inf_next = get_top_influencers_map(df_next)

    users_prev = set(df_prev["username"])
    users_next = set(df_next["username"])
    shared_users = users_prev & users_next

    retention_pct = round((len(shared_users) / len(users_prev) * 100), 2) if users_prev else 0.0
    total_comm_prev = df_prev["community_id"].nunique()
    core_comm_prev = df_prev[df_prev["community_size"] >= MIN_COMMUNITY_SIZE]["community_id"].nunique()
    total_comm_next = df_next["community_id"].nunique()
    core_comm_next = df_next[df_next["community_size"] >= MIN_COMMUNITY_SIZE]["community_id"].nunique()

    print("\n" + "=" * 72)
    print(f"TRANSISI: {q_prev} -> {q_next}")
    print("=" * 72)
    print(f"User {q_prev}: {len(users_prev)} (Komunitas inti: {core_comm_prev}/{total_comm_prev})")
    print(f"User {q_next}: {len(users_next)} (Komunitas inti: {core_comm_next}/{total_comm_next})")
    print(f"User Persisten: {len(shared_users)} akun ({retention_pct}% dari {q_prev})")

    if not shared_users:
        return {
            "transisi": f"{q_prev} -> {q_next}",
            "user_awal": len(users_prev),
            "user_tujuan": len(users_next),
            "komunitas_inti_awal": core_comm_prev,
            "komunitas_inti_tujuan": core_comm_next,
            "user_persisten": 0,
            "retensi_persen": 0.0,
            "pasangan_transisi_inti": 0,
            "max_shared_user": 0,
            "max_jaccard_inti": 0.0,
            "max_overlap_inti": 0.0,
        }

    # --- A. TABEL AKTOR PERSISTEN ---
    base_cols = [
        "username", "community_id", "community_size",
        "in_degree", "out_degree", "in_strength", "out_strength",
        "betweenness_normalized", "pagerank"
    ]
    cols_prev = [c for c in base_cols if c in df_prev.columns]
    cols_next = [c for c in base_cols if c in df_next.columns]

    m_prev = df_prev[df_prev["username"].isin(shared_users)][cols_prev].rename(
        columns=lambda c: f"{q_prev}_{c}" if c != "username" else c
    )
    m_next = df_next[df_next["username"].isin(shared_users)][cols_next].rename(
        columns=lambda c: f"{q_next}_{c}" if c != "username" else c
    )

    df_actors = pd.merge(m_prev, m_next, on="username")
    df_actors[f"{q_prev}_total_strength"] = (
        df_actors[f"{q_prev}_in_strength"] + df_actors[f"{q_prev}_out_strength"]
    )
    df_actors[f"{q_next}_total_strength"] = (
        df_actors[f"{q_next}_in_strength"] + df_actors[f"{q_next}_out_strength"]
    )
    df_actors["total_in_strength"] = (
        df_actors[f"{q_prev}_in_strength"] + df_actors[f"{q_next}_in_strength"]
    )
    df_actors["total_out_strength"] = (
        df_actors[f"{q_prev}_out_strength"] + df_actors[f"{q_next}_out_strength"]
    )
    df_actors["total_interaction_strength"] = (
        df_actors[f"{q_prev}_total_strength"] + df_actors[f"{q_next}_total_strength"]
    )
    df_actors["strength_delta"] = (
        df_actors[f"{q_next}_total_strength"] - df_actors[f"{q_prev}_total_strength"]
    )
    df_actors["trend_pattern"] = df_actors.apply(
        lambda r: classify_actor_trend(r, q_prev, q_next), axis=1
    )

    df_actors = df_actors.sort_values(
        by=["total_interaction_strength", "total_in_strength"],
        ascending=[False, False]
    ).reset_index(drop=True)

    actors_out = OUTPUT_DIR / f"persistent_actors_{q_prev}_to_{q_next}.csv"
    df_actors.to_csv(actors_out, index=False, encoding="utf-8-sig")

    # --- B. TABEL TRANSISI KOMUNITAS INTI (SIZE >= 5) ---
    t_prev = df_prev[df_prev["username"].isin(shared_users)][
        ["username", "community_id", "community_size"]
    ].rename(columns={"community_id": f"{q_prev}_comm", "community_size": f"{q_prev}_size"})

    t_next = df_next[df_next["username"].isin(shared_users)][
        ["username", "community_id", "community_size"]
    ].rename(columns={"community_id": f"{q_next}_comm", "community_size": f"{q_next}_size"})

    merged_t = pd.merge(t_prev, t_next, on="username")

    core_merged = merged_t[
        (merged_t[f"{q_prev}_size"] >= MIN_COMMUNITY_SIZE) &
        (merged_t[f"{q_next}_size"] >= MIN_COMMUNITY_SIZE)
    ].copy()

    if not core_merged.empty:
        transitions = (
            core_merged
            .groupby([f"{q_prev}_comm", f"{q_next}_comm", f"{q_prev}_size", f"{q_next}_size"])
            .agg(
                shared_count=("username", "count"),
                shared_users=("username", lambda u: ", ".join(sorted(u)[:5]))
            )
            .reset_index()
        )

        transitions["jaccard"] = (
            transitions["shared_count"]
            / (transitions[f"{q_prev}_size"] + transitions[f"{q_next}_size"] - transitions["shared_count"])
        ).round(4)

        transitions["overlap_ratio"] = (
            transitions["shared_count"]
            / transitions[[f"{q_prev}_size", f"{q_next}_size"]].min(axis=1)
        ).round(4)

        transitions[f"{q_prev}_top_influencers"] = transitions[f"{q_prev}_comm"].map(inf_prev).fillna("")
        transitions[f"{q_next}_top_influencers"] = transitions[f"{q_next}_comm"].map(inf_next).fillna("")

        transitions = transitions.sort_values(
            by=["shared_count", "jaccard"],
            ascending=[False, False]
        ).reset_index(drop=True)
    else:
        transitions = pd.DataFrame(columns=[
            f"{q_prev}_comm", f"{q_next}_comm", f"{q_prev}_size", f"{q_next}_size",
            "shared_count", "shared_users", "jaccard", "overlap_ratio",
            f"{q_prev}_top_influencers", f"{q_next}_top_influencers"
        ])

    trans_out = OUTPUT_DIR / f"community_transitions_core_{q_prev}_to_{q_next}.csv"
    transitions.to_csv(trans_out, index=False, encoding="utf-8-sig")

    if not transitions.empty:
        print("\nTop 5 Transisi Komunitas Inti:")
        print(
            transitions[
                [f"{q_prev}_comm", f"{q_prev}_size", f"{q_next}_comm", f"{q_next}_size",
                 "shared_count", "jaccard", "overlap_ratio"]
            ]
            .head(5)
            .to_string(index=False)
        )

    print("\nTop 5 Aktor Persisten:")
    print(
        df_actors[
            ["username", f"{q_prev}_community_id", f"{q_next}_community_id",
             "total_in_strength", "total_out_strength", "total_interaction_strength", "trend_pattern"]
        ]
        .head(5)
        .to_string(index=False)
    )

    return {
        "transisi": f"{q_prev} -> {q_next}",
        "user_awal": len(users_prev),
        "user_tujuan": len(users_next),
        "komunitas_inti_awal": core_comm_prev,
        "komunitas_inti_tujuan": core_comm_next,
        "user_persisten": len(shared_users),
        "retensi_persen": retention_pct,
        "pasangan_transisi_inti": len(transitions),
        "max_shared_user": int(transitions["shared_count"].max()) if not transitions.empty else 0,
        "max_jaccard_inti": float(transitions["jaccard"].max()) if not transitions.empty else 0.0,
        "max_overlap_inti": float(transitions["overlap_ratio"].max()) if not transitions.empty else 0.0,
    }


# ============================================================
# 4. PELACAKAN AKTOR LINTAS BANYAK KUARTAL (MULTI-QUARTER)
# ============================================================

def build_multiquarter_persistent_actors(quarter_dfs):
    """
    Melacak seluruh akun yang hadir di >= 2 kuartal sepanjang periode penelitian
    (termasuk akun paling loyal yang muncul di 3, 4, 5, atau 6 kuartal).
    """
    records = []
    for label, df in quarter_dfs:
        sub = df[["username", "community_id", "in_strength", "out_strength", "pagerank"]].copy()
        sub["quarter"] = label
        sub["total_strength"] = sub["in_strength"] + sub["out_strength"]
        records.append(sub)

    all_df = pd.concat(records, ignore_index=True)

    summary = (
        all_df.groupby("username")
        .agg(
            quarters_active_count=("quarter", "nunique"),
            quarters_list=("quarter", lambda s: ", ".join(s)),
            community_trajectory=("community_id", lambda s: " -> ".join(str(x) for x in s)),
            total_in_strength=("in_strength", "sum"),
            total_out_strength=("out_strength", "sum"),
            total_interaction_strength=("total_strength", "sum"),
            avg_pagerank=("pagerank", "mean")
        )
        .reset_index()
    )

    # Filter akun yang aktif minimal 2 kuartal
    multi_df = summary[summary["quarters_active_count"] >= 2].copy()
    multi_df["avg_pagerank"] = multi_df["avg_pagerank"].round(6)
    multi_df = multi_df.sort_values(
        by=["quarters_active_count", "total_interaction_strength"],
        ascending=[False, False]
    ).reset_index(drop=True)

    out_path = OUTPUT_DIR / "persistent_actors_all_quarters.csv"
    multi_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("DISTRIBUSI LOYALITAS AKTOR LINTAS SELURUH KUARTAL")
    print("=" * 72)
    dist = summary["quarters_active_count"].value_counts().sort_index()
    for n_q, cnt in dist.items():
        print(f"  Hadir di {n_q} kuartal : {cnt} akun")

    print("\nTOP 15 SUPER-PERSISTENT ACTORS (AKTIF DI PALING BANYAK KUARTAL):")
    print(
        multi_df[
            ["username", "quarters_active_count", "quarters_list",
             "total_in_strength", "total_out_strength", "total_interaction_strength"]
        ]
        .head(15)
        .to_string(index=False)
    )

    return multi_df


# ============================================================
# 5. MAIN PROGRAM
# ============================================================

def main():
    if not COMMUNITY_DIR.exists():
        raise FileNotFoundError(f"Folder Community tidak ditemukan: {COMMUNITY_DIR}")

    files = find_community_files(COMMUNITY_DIR)
    if len(files) < 2:
        raise FileNotFoundError(
            f"Minimal butuh 2 file community_Q*_YYYY.csv di {COMMUNITY_DIR}. Ditemukan: {len(files)}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("ANALISIS EVOLUSI KOMUNITAS LONGITUDINAL (MULTI-KUARTAL)")
    print(f"Folder Input  : {COMMUNITY_DIR}")
    print(f"Folder Output : {OUTPUT_DIR}")
    print(f"Urutan Kuartal: {[label for label, _ in files]}")
    print("=" * 72)

    quarter_dfs = [(label, load_community_df(path, label)) for label, path in files]

    # 1. Analisis pasangan kuartal berurutan
    pair_summaries = []
    for i in range(len(quarter_dfs) - 1):
        q_prev, df_prev = quarter_dfs[i]
        q_next, df_next = quarter_dfs[i + 1]
        stat = analyze_pair(q_prev, df_prev, q_next, df_next)
        pair_summaries.append(stat)

    # Simpan tabel rekap seluruh transisi
    summary_df = pd.DataFrame(pair_summaries)
    summary_out = OUTPUT_DIR / "ringkasan_evolusi_antar_kuartal.csv"
    summary_df.to_csv(summary_out, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 72)
    print("RINGKASAN EVOLUSI SELURUH TRANSISI KUARTAL")
    print("=" * 72)
    print(summary_df.to_string(index=False))

    # 2. Analisis aktor persisten lintas seluruh kuartal (2 s/d 6 kuartal)
    build_multiquarter_persistent_actors(quarter_dfs)

    print("\n" + "=" * 72)
    print(f"SELESAI! Seluruh file tersimpan di: {OUTPUT_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    main()
