
import pandas as pd
from pathlib import Path


# ============================================================
# 1. KONFIGURASI FOLDER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "hasil_cleaning"
AUDIT_DIR = BASE_DIR / "hasil_audit_bahasa_relevansi_ai"
OUTPUT_DIR = BASE_DIR / "hasil_filter_unrelevan"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. KONFIGURASI FILE
# ============================================================

QUARTERS = ["Q3_2025", "Q4_2025"]

POST_FILES = {
    "Q3_2025": "posts_indonesia_Q3_2025_cleaned.csv",
    "Q4_2025": "posts_indonesia_Q4_2025_cleaned.csv",
}

AUDIT_FILES = {
    "Q3_2025": "posts_Q3_2025_audit_bahasa_relevansi_ai.csv",
    "Q4_2025": "posts_Q4_2025_audit_bahasa_relevansi_ai.csv",
}

COMMENT_FILES = {
    "Q3_2025": "comments_Q3_2025_cleaned.csv",
    "Q4_2025": "comments_Q4_2025_cleaned.csv",
}

REPLY_FILES = {
    "Q3_2025": "replies_Q3_2025_cleaned.csv",
    "Q4_2025": "replies_Q4_2025_cleaned.csv",
}


# Kolom output posts harus persis seperti ini.
POST_OUTPUT_COLUMNS = [
    "keyword",
    "post_id",
    "url",
    "author_username",
    "timestamp",
    "text_cleaned",
    "quarter",
]


# Label yang menyebabkan postingan dihapus.
DROP_LABELS = {
    "tidak relevan dengan ai",
    "perlu verifikasi",
    "perlu verifikasi (konteks tidak eksplisit)",
}


# ============================================================
# 3. FUNGSI DASAR
# ============================================================

def read_csv_file(path):

    if not path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {path}"
        )

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


def normalize_id(series):

    return (
        series.astype(str)
        .str.strip()
    )


def normalize_label(series):

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )


def require_columns(df, columns, filename):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Kolom {missing} tidak ditemukan di {filename}"
        )


def save_csv(df, path):

    df.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )


def calculate_percentage(part, total):

    if total == 0:
        return 0.0

    return part / total * 100


# ============================================================
# 4. MENGAMBIL ID POSTINGAN YANG HARUS DIHAPUS
# ============================================================

def get_dropped_post_ids(quarter):

    audit_path = AUDIT_DIR / AUDIT_FILES[quarter]

    audit_df = read_csv_file(audit_path)

    require_columns(
        audit_df,
        ["post_id", "relevansi_topik_ai"],
        audit_path.name
    )

    audit_df["post_id"] = normalize_id(
        audit_df["post_id"]
    )

    audit_df["label_normalized"] = normalize_label(
        audit_df["relevansi_topik_ai"]
    )

    # Ambil ID postingan dengan label yang harus dihapus.
    dropped_ids = set(
        audit_df.loc[
            audit_df["label_normalized"].isin(DROP_LABELS),
            "post_id"
        ]
    )

    dropped_ids.discard("")

    return dropped_ids


# ============================================================
# 5. FILTERING POSTINGAN UTAMA
# ============================================================

def filter_posts(quarter, dropped_ids):

    input_path = INPUT_DIR / POST_FILES[quarter]
    output_path = OUTPUT_DIR / POST_FILES[quarter]

    posts_df = read_csv_file(input_path)

    require_columns(
        posts_df,
        POST_OUTPUT_COLUMNS,
        input_path.name
    )

    posts_df["post_id"] = normalize_id(
        posts_df["post_id"]
    )

    initial_count = len(posts_df)

    # Tandai postingan yang harus dihapus.
    mask_drop = posts_df["post_id"].isin(dropped_ids)

    dropped_count = int(mask_drop.sum())

    # Simpan hanya postingan yang relevan.
    filtered_df = posts_df.loc[
        ~mask_drop,
        POST_OUTPUT_COLUMNS
    ].copy()

    save_csv(filtered_df, output_path)

    # ID yang benar-benar dihapus dari dataset posts.
    actual_dropped_ids = set(
        posts_df.loc[mask_drop, "post_id"]
    )

    actual_dropped_ids.discard("")

    return {
        "initial": initial_count,
        "dropped": dropped_count,
        "remaining": len(filtered_df),
        "dropped_ids": actual_dropped_ids,
    }


# ============================================================
# 6. FILTERING KOMENTAR
# ============================================================

def filter_comments(quarter, dropped_post_ids):

    input_path = INPUT_DIR / COMMENT_FILES[quarter]
    output_path = OUTPUT_DIR / COMMENT_FILES[quarter]

    comments_df = read_csv_file(input_path)

    require_columns(
        comments_df,
        ["post_id"],
        input_path.name
    )

    comments_df["post_id"] = normalize_id(
        comments_df["post_id"]
    )

    initial_count = len(comments_df)

    # Hapus seluruh komentar yang berasal dari post terhapus.
    mask_drop = comments_df["post_id"].isin(
        dropped_post_ids
    )

    dropped_count = int(mask_drop.sum())

    filtered_df = comments_df.loc[
        ~mask_drop
    ].copy()

    save_csv(filtered_df, output_path)

    return {
        "initial": initial_count,
        "dropped": dropped_count,
        "remaining": len(filtered_df),
    }


# ============================================================
# 7. FILTERING REPLIES
# ============================================================

def filter_replies(quarter, dropped_post_ids):

    input_path = INPUT_DIR / REPLY_FILES[quarter]
    output_path = OUTPUT_DIR / REPLY_FILES[quarter]

    replies_df = read_csv_file(input_path)

    require_columns(
        replies_df,
        ["post_id"],
        input_path.name
    )

    replies_df["post_id"] = normalize_id(
        replies_df["post_id"]
    )

    initial_count = len(replies_df)

    # Hapus seluruh reply yang berasal dari post terhapus.
    mask_drop = replies_df["post_id"].isin(
        dropped_post_ids
    )

    dropped_count = int(mask_drop.sum())

    filtered_df = replies_df.loc[
        ~mask_drop
    ].copy()

    save_csv(filtered_df, output_path)

    return {
        "initial": initial_count,
        "dropped": dropped_count,
        "remaining": len(filtered_df),
    }


# ============================================================
# 8. PROSES UTAMA
# ============================================================

def main():

    all_results = {}

    print("=" * 65)
    print("FILTERING POSTINGAN TIDAK RELEVAN DENGAN AI")
    print("=" * 65)

    for quarter in QUARTERS:

        print(f"\nMemproses {quarter} ...")

        # ----------------------------------------------------
        # A. Ambil ID post yang harus dihapus dari audit.
        # ----------------------------------------------------

        dropped_ids = get_dropped_post_ids(
            quarter
        )

        # ----------------------------------------------------
        # B. Filter postingan utama.
        # ----------------------------------------------------

        post_result = filter_posts(
            quarter,
            dropped_ids
        )

        # Gunakan ID yang benar-benar ditemukan dan dihapus
        # dari dataset posts sebagai dasar filtering interaksi.
        actual_dropped_ids = post_result["dropped_ids"]

        # ----------------------------------------------------
        # C. Filter komentar berdasarkan post_id.
        # ----------------------------------------------------

        comment_result = filter_comments(
            quarter,
            actual_dropped_ids
        )

        # ----------------------------------------------------
        # D. Filter replies berdasarkan post_id.
        # ----------------------------------------------------

        reply_result = filter_replies(
            quarter,
            actual_dropped_ids
        )

        # ----------------------------------------------------
        # E. Periksa ID audit yang tidak ditemukan di posts.
        # ----------------------------------------------------

        source_post_path = INPUT_DIR / POST_FILES[quarter]

        source_posts = read_csv_file(
            source_post_path
        )

        source_ids = set(
            normalize_id(source_posts["post_id"])
        )

        source_ids.discard("")

        unmatched_audit_ids = dropped_ids - source_ids

        # ----------------------------------------------------
        # F. Simpan hasil.
        # ----------------------------------------------------

        all_results[quarter] = {
            "posts": post_result,
            "comments": comment_result,
            "replies": reply_result,
            "audit_unmatched": len(unmatched_audit_ids),
        }

        # ----------------------------------------------------
        # G. Tampilkan ringkasan per kuartal.
        # ----------------------------------------------------

        print(f"\n--- HASIL {quarter} ---")

        for data_type in ["posts", "comments", "replies"]:

            result = all_results[quarter][data_type]

            print(f"\n{data_type.upper()}")

            print(
                f"Jumlah awal      : {result['initial']:,}"
            )

            print(
                f"Jumlah dihapus   : {result['dropped']:,}"
            )

            print(
                f"Jumlah tersisa   : {result['remaining']:,}"
            )

            print(
                f"Persentase dihapus: "
                f"{calculate_percentage(result['dropped'], result['initial']):.2f}%"
            )

        print(
            f"\nID audit tidak ditemukan pada posts: "
            f"{len(unmatched_audit_ids):,}"
        )

    # ========================================================
    # 9. RINGKASAN TOTAL
    # ========================================================

    print("\n" + "=" * 65)
    print("RINGKASAN TOTAL Q3 + Q4")
    print("=" * 65)

    for data_type in ["posts", "comments", "replies"]:

        initial = sum(
            result[data_type]["initial"]
            for result in all_results.values()
        )

        dropped = sum(
            result[data_type]["dropped"]
            for result in all_results.values()
        )

        remaining = sum(
            result[data_type]["remaining"]
            for result in all_results.values()
        )

        print(f"\n{data_type.upper()}")

        print(f"Jumlah awal       : {initial:,}")
        print(f"Jumlah dihapus    : {dropped:,}")
        print(f"Jumlah tersisa    : {remaining:,}")

        print(
            f"Persentase dihapus: "
            f"{calculate_percentage(dropped, initial):.2f}%"
        )

    total_unmatched = sum(
        result["audit_unmatched"]
        for result in all_results.values()
    )

    print(
        f"\nTotal ID audit yang tidak ditemukan: "
        f"{total_unmatched:,}"
    )

    print("\n" + "=" * 65)
    print("PROSES SELESAI")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 65)


if __name__ == "__main__":
    main()
