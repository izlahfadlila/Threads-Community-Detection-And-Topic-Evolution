import pandas as pd
from pathlib import Path

# ============================================================
# 1. KONFIGURASI FOLDER DAN FILE
# ============================================================

# Jika script berada di folder "Preprocessing Projek", sedangkan
# "hasil_cleaning" berada satu tingkat di atasnya, gunakan .parent.parent.
# Jika keduanya berada dalam folder yang sama, gunakan .parent.
BASE_DIR = Path(__file__).resolve().parent

CLEANING_DIR = BASE_DIR / "hasil_filter_unrelevan"
OUTPUT_DIR = BASE_DIR / "hasil_interaksi"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

QUARTERS = {
    "Q3_2025": {
        "comments": "comments_Q3_2025_cleaned.csv",
        "replies": "replies_Q3_2025_cleaned.csv"
    },
    "Q4_2025": {
        "comments": "comments_Q4_2025_cleaned.csv",
        "replies": "replies_Q4_2025_cleaned.csv"
    }
}

# Bobot tetap untuk setiap tipe interaksi
COMMENT_WEIGHT = 1.0
REPLY_WEIGHT = 2.0


# ============================================================
# 2. FUNGSI MEMBACA DATA
# ============================================================

def read_data(file_path):
    if not file_path.exists():
        print(f"FILE TIDAK DITEMUKAN: {file_path}")
        return None

    return pd.read_csv(
        file_path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 3. MEMBENTUK EDGE COMMENTS DAN REPLIES
# ============================================================

def create_comment_edges(df):
    required_columns = [
        "author_username",
        "post_author_username"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Kolom '{col}' tidak ditemukan pada data comments."
            )

    edges = df[required_columns].copy()
    edges.columns = ["Source", "Target"]
    edges["Interaction_Type"] = "comment"
    return edges


def create_reply_edges(df):
    required_columns = [
        "author_username",
        "comment_author_username"
    ]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Kolom '{col}' tidak ditemukan pada data replies."
            )

    edges = df[required_columns].copy()
    edges.columns = ["Source", "Target"]
    edges["Interaction_Type"] = "reply"
    return edges


# ============================================================
# 4. MEMBERSIHKAN EDGE DAN MENGHITUNG SELF-LOOP
# ============================================================

def prepare_interactions(comments_df, replies_df):
    comment_edges = create_comment_edges(comments_df)
    reply_edges = create_reply_edges(replies_df)

    all_edges = pd.concat(
        [comment_edges, reply_edges],
        ignore_index=True
    )

    all_edges["Source"] = all_edges["Source"].astype(str).str.strip()
    all_edges["Target"] = all_edges["Target"].astype(str).str.strip()

    # Hapus baris dengan username kosong
    valid_mask = (
        all_edges["Source"].ne("") &
        all_edges["Target"].ne("")
    )
    invalid_username_rows = int((~valid_mask).sum())
    all_edges = all_edges.loc[valid_mask].copy()

    # Hitung self-loop per tipe interaksi, lalu keluarkan dari jaringan
    self_loop_mask = all_edges["Source"].eq(all_edges["Target"])

    self_loop_summary = (
        all_edges.loc[self_loop_mask]
        .groupby("Interaction_Type")
        .size()
        .to_dict()
    )

    self_loop_comment = int(self_loop_summary.get("comment", 0))
    self_loop_reply = int(self_loop_summary.get("reply", 0))

    valid_non_self = all_edges.loc[~self_loop_mask].copy()

    return (
        valid_non_self,
        invalid_username_rows,
        self_loop_comment,
        self_loop_reply
    )


# ============================================================
# 5. MENGHITUNG WEIGHT GABUNGAN KOMENTAR DAN REPLY
# ============================================================

def aggregate_weighted_network(valid_edges):
    # Hitung frekuensi komentar dan reply secara terpisah
    detail = (
        valid_edges
        .groupby(["Source", "Target", "Interaction_Type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    # Pastikan kedua kolom tersedia
    if "comment" not in detail.columns:
        detail["comment"] = 0

    if "reply" not in detail.columns:
        detail["reply"] = 0

    detail = detail.rename(columns={
        "comment": "Comment_Count",
        "reply": "Reply_Count"
    })

    detail["Comment_Count"] = detail["Comment_Count"].astype(int)
    detail["Reply_Count"] = detail["Reply_Count"].astype(int)

    # Hitung kontribusi bobot setiap tipe interaksi
    # Weight akhir = (jumlah komentar x 1) + (jumlah reply x 2)
    detail["Weight"] = (
        detail["Comment_Count"] * COMMENT_WEIGHT
        + detail["Reply_Count"] * REPLY_WEIGHT
    )

    detail = detail[
        ["Source", "Target", "Comment_Count", "Reply_Count", "Weight"]
    ].sort_values(
        by=["Weight", "Source", "Target"],
        ascending=[False, True, True]
    ).reset_index(drop=True)

    # File output ini sekaligus menjadi input iGraph dan Leiden.
    network = detail.copy()

    return network, detail


# ============================================================
# 6. MEMBENTUK INTERACTION NETWORK PER KUARTAL
# ============================================================

def create_interaction_network(comments_df, replies_df, quarter):
    print("\nMembentuk interaction network:", quarter)

    (
        valid_edges,
        invalid_username_rows,
        self_loop_comment,
        self_loop_reply
    ) = prepare_interactions(comments_df, replies_df)

    network, detail = aggregate_weighted_network(valid_edges)

    total_comments = int(detail["Comment_Count"].sum())
    total_replies = int(detail["Reply_Count"].sum())
    total_interactions = total_comments + total_replies

    total_edges = len(network)

    if total_edges > 0:
        total_nodes = len(
            set(network["Source"]) | set(network["Target"])
        )
    else:
        total_nodes = 0

    total_comment_weight = float(
        detail["Comment_Count"].sum() * COMMENT_WEIGHT
    )
    total_reply_weight = float(
        detail["Reply_Count"].sum() * REPLY_WEIGHT
    )
    total_weight = float(detail["Weight"].sum())

    # Satu file output dengan lima kolom yang diminta.
    # File ini juga menjadi input untuk iGraph dan Leiden.
    network_file = (
        OUTPUT_DIR / f"interaction_network_{quarter}.csv"
    )

    network.to_csv(
        network_file,
        index=False,
        encoding="utf-8-sig"
    )

    result = {
        "quarter": quarter,
        "comment_weight": COMMENT_WEIGHT,
        "reply_weight": REPLY_WEIGHT,
        "valid_comments": total_comments,
        "valid_replies": total_replies,
        "total_interactions_without_self_loops": total_interactions,
        "self_loop_comments_excluded": self_loop_comment,
        "self_loop_replies_excluded": self_loop_reply,
        "rows_with_blank_username_excluded": invalid_username_rows,
        "unique_edges": total_edges,
        "unique_nodes": total_nodes,
        "total_comment_weight": total_comment_weight,
        "total_reply_weight": total_reply_weight,
        "total_weight": total_weight,
        "network_file": str(network_file)
    }

    print("\nRINGKASAN INTERACTION NETWORK")
    print("-" * 50)
    print("Kuartal                         :", quarter)
    print("Bobot komentar                  :", COMMENT_WEIGHT)
    print("Bobot reply                     :", REPLY_WEIGHT)
    print("Jumlah komentar valid           :", total_comments)
    print("Jumlah reply valid              :", total_replies)
    print("Self-loop komentar dikeluarkan  :", self_loop_comment)
    print("Self-loop reply dikeluarkan     :", self_loop_reply)
    print("Baris username kosong           :", invalid_username_rows)
    print("Jumlah unique edges             :", total_edges)
    print("Jumlah unique nodes             :", total_nodes)
    print("Total kontribusi bobot komentar :", total_comment_weight)
    print("Total kontribusi bobot reply    :", total_reply_weight)
    print("Total weight                    :", total_weight)
    print("File network                    :", network_file)

    return result


# ============================================================
# 7. PROGRAM UTAMA
# ============================================================

def main():
    print("=" * 65)
    print(" PEMBENTUKAN HETEROGENEOUS WEIGHTED INTERACTION NETWORK THREADS")
    print("=" * 65)

    print("\nBobot interaksi yang digunakan:")
    print(f"Komentar = {COMMENT_WEIGHT}")
    print(f"Reply    = {REPLY_WEIGHT}")
    print("\nPilih kuartal:")
    print("1. Q3_2025")
    print("2. Q4_2025")
    print("3. ALL (Q3 dan Q4)")

    choice = input("\nMasukkan pilihan: ").strip().upper()

    if choice == "1":
        selected_quarters = ["Q3_2025"]
    elif choice == "2":
        selected_quarters = ["Q4_2025"]
    elif choice in ["3", "ALL"]:
        selected_quarters = ["Q3_2025", "Q4_2025"]
    else:
        print("\nPilihan tidak valid.")
        return

    results = []

    for quarter in selected_quarters:
        print("\n" + "=" * 65)
        print("MEMPROSES:", quarter)
        print("=" * 65)

        files = QUARTERS[quarter]

        comments_df = read_data(
            CLEANING_DIR / files["comments"]
        )

        replies_df = read_data(
            CLEANING_DIR / files["replies"]
        )

        if comments_df is None or replies_df is None:
            print(
                f"Data {quarter} tidak lengkap. "
                "Kuartal dilewati."
            )
            continue

        result = create_interaction_network(
            comments_df,
            replies_df,
            quarter
        )

        results.append(result)

    if results:
        summary_df = pd.DataFrame(results)
        summary_path = (
            OUTPUT_DIR / "ringkasan_interaction_network.csv"
        )
        summary_df.to_csv(
            summary_path,
            index=False,
            encoding="utf-8-sig"
        )
        print("\nRingkasan seluruh kuartal disimpan:")
        print(summary_path)

    print("\n" + "=" * 65)
    print("PEMBENTUKAN INTERACTION NETWORK SELESAI")
    print("=" * 65)
    print("\nFolder hasil:", OUTPUT_DIR.resolve())


if __name__ == "__main__":
    main()