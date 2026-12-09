import re
from pathlib import Path
import pandas as pd


# ============================================================
# KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
COMMUNITY_DIR = BASE_DIR / "Community"
TOPIC_INTEGRATION_FILE = BASE_DIR / "topik" / "hasil_integrasi_fixed" / "hasil_integrasi_topik_komunitas_fixed.csv"
OUTPUT_DIR = COMMUNITY_DIR / "komunitas_inti"

MIN_COMMUNITY_SIZE = 5

TOPIC_LABELS = {
    -1: "Outlier / Tidak Terklasifikasi",
    0: "Pemanfaatan AI",
    1: "Perkembangan dan dampak AI",
    2: "Tren AI generatif",
    3: "Tutorial & prompt foto AI",
    4: "Kreasi visual berbasis Gemini AI",
}


def find_community_files(community_dir):
    found = []
    pattern = re.compile(r"^community_(Q([1-4])_(\d{4}))\.csv$", re.IGNORECASE)
    for f in community_dir.glob("community_Q*_*.csv"):
        m = pattern.match(f.name)
        if m:
            found.append((int(m.group(3)), int(m.group(2)), m.group(1).upper(), f))
    found.sort(key=lambda x: (x[0], x[1]))
    return [(label, path) for _, _, label, path in found]


def main():
    if not COMMUNITY_DIR.exists():
        raise FileNotFoundError(f"Folder Community tidak ditemukan: {COMMUNITY_DIR}")

    files = find_community_files(COMMUNITY_DIR)
    if not files:
        raise FileNotFoundError(f"Tidak ada file community_Q*_YYYY.csv di {COMMUNITY_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Baca integrasi topik (jika ada) agar komunitas inti langsung dilengkapi topik dominan
    df_topic = None
    if TOPIC_INTEGRATION_FILE.exists():
        df_topic = pd.read_csv(TOPIC_INTEGRATION_FILE, encoding="utf-8-sig")
        df_topic = df_topic[df_topic["community_id"].notna()].copy()
        df_topic["community_id"] = df_topic["community_id"].astype(int)
        df_topic["topic_id"] = pd.to_numeric(df_topic["topic_id"], errors="coerce").fillna(-1).astype(int)

    all_core_summaries = []
    quarter_overviews = []

    print("=" * 72)
    print(f"EKSPOR KHUSUS KOMUNITAS INTI (community_size >= {MIN_COMMUNITY_SIZE})")
    print(f"Output: {OUTPUT_DIR}")
    print("=" * 72)

    for q_label, file_path in files:
        df = pd.read_csv(file_path, encoding="utf-8-sig")
        df["quarter"] = q_label

        if "community_size" not in df.columns:
            sizes = df["community_id"].value_counts().to_dict()
            df["community_size"] = df["community_id"].map(sizes)

        total_nodes = len(df)
        total_comm = int(df["community_id"].nunique())

        # Filter hanya komunitas inti (size >= 5)
        df_core = df[df["community_size"] >= MIN_COMMUNITY_SIZE].copy()
        core_nodes = len(df_core)
        core_comm = int(df_core["community_id"].nunique())
        micro_comm = total_comm - core_comm

        # Simpan file node khusus komunitas inti per kuartal
        node_out = OUTPUT_DIR / f"community_inti_{q_label}.csv"
        df_core.to_csv(node_out, index=False, encoding="utf-8-sig")

        quarter_overviews.append({
            "quarter": q_label,
            "total_nodes": total_nodes,
            "total_komunitas": total_comm,
            "komunitas_inti_ge5": core_comm,
            "nodes_komunitas_inti": core_nodes,
            "cakupan_populasi_inti_persen": round(core_nodes / total_nodes * 100, 2) if total_nodes else 0.0,
            "komunitas_mikro_dibuang": micro_comm,
        })

        # Ringkasan tiap komunitas inti
        q_topic = df_topic[df_topic["quarter"] == q_label] if df_topic is not None else None

        for cid, grp in df_core.groupby("community_id"):
            cid_int = int(cid)
            c_size = len(grp)
            top3 = (
                grp.sort_values("pagerank", ascending=False)["username"]
                .astype(str)
                .head(3)
                .tolist()
            )
            tot_in = float(grp["in_strength"].sum()) if "in_strength" in grp.columns else 0.0
            tot_out = float(grp["out_strength"].sum()) if "out_strength" in grp.columns else 0.0

            n_posts = 0
            dom_tid = ""
            dom_label = ""
            dom_pct = 0.0
            if q_topic is not None:
                c_posts = q_topic[q_topic["community_id"] == cid_int]
                n_posts = len(c_posts)
                if n_posts > 0:
                    vc = c_posts["topic_id"].value_counts()
                    dom_tid = int(vc.index[0])
                    dom_label = TOPIC_LABELS.get(dom_tid, str(dom_tid))
                    dom_pct = round(vc.iloc[0] / n_posts * 100, 1)

            all_core_summaries.append({
                "quarter": q_label,
                "community_id": cid_int,
                "community_size": c_size,
                "persen_populasi": round(c_size / total_nodes * 100, 2) if total_nodes else 0.0,
                "total_in_strength": round(tot_in, 1),
                "total_out_strength": round(tot_out, 1),
                "top_3_influencers": ", ".join(top3),
                "jumlah_post_bertopic": n_posts,
                "topik_dominan_id": dom_tid,
                "topik_dominan_label": dom_label,
                "persen_topik_dominan": dom_pct,
            })

        print(
            f"  {q_label}: {core_comm}/{total_comm} komunitas inti "
            f"({core_nodes}/{total_nodes} user = {core_nodes/total_nodes*100:.1f}%) -> {node_out.name}"
        )

    # Simpan ringkasan semua komunitas inti (diurutkan per kuartal lalu ukuran terbesar)
    q_order = {label: i for i, (label, _) in enumerate(files)}
    df_all_core = pd.DataFrame(all_core_summaries)
    df_all_core["_q_ord"] = df_all_core["quarter"].map(q_order)
    df_all_core = (
        df_all_core.sort_values(["_q_ord", "community_size"], ascending=[True, False])
        .drop(columns=["_q_ord"])
        .reset_index(drop=True)
    )

    summary_all_out = OUTPUT_DIR / "ringkasan_komunitas_inti_semua_kuartal.csv"
    df_all_core.to_csv(summary_all_out, index=False, encoding="utf-8-sig")

    df_overview = pd.DataFrame(quarter_overviews)
    overview_out = OUTPUT_DIR / "ringkasan_komunitas_inti_per_kuartal.csv"
    df_overview.to_csv(overview_out, index=False, encoding="utf-8-sig")

    print("\nRINGKASAN PER KUARTAL:")
    print(df_overview.to_string(index=False))
    print(f"\nTotal seluruh komunitas inti (6 kuartal): {len(df_all_core)} komunitas")
    print(f"[SUKSES] Tersimpan di: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
