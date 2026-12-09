
import pandas as pd
import re
from pathlib import Path


# ============================================================
# 1. KONFIGURASI FOLDER DAN PARAMETER
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_DIR = BASE_DIR / "hasil_filter_unrelevan"
OUTPUT_DIR = BASE_DIR / "hasil_persiapan_korpus"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "dataset_korpus_topic_modeling.csv"
REPORT_FILE = OUTPUT_DIR / "laporan_persiapan_korpus.csv"
AUDIT_FILE = OUTPUT_DIR / "audit_post_dikeluarkan.csv"

QUARTERS = [
    "Q1_2025",
    "Q2_2025",
    "Q3_2025",
    "Q4_2025",
    "Q1_2026",
    "Q2_2026",
]

MIN_WORDS = 4

REQUIRED_COLUMNS = [
    "post_id",
    "author_username",
    "text_cleaned",
]


# ============================================================
# 2. FUNGSI TEXT CLEANING
# ============================================================

def clean_text_for_topic_modeling(text):
    """
    Membersihkan teks untuk persiapan topic modeling.

    Proses:
    1. Menghapus URL.
    2. Menghapus mention (@username).
    3. Menghapus tanda # tetapi mempertahankan kata hashtag.
    4. Mengubah teks menjadi lowercase.
    5. Merapikan whitespace.
    """

    if pd.isna(text):
        return ""

    text = str(text)

    # Menghapus URL
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Menghapus mention
    text = re.sub(
        r"(?<!\w)@[\w.]+",
        " ",
        text
    )

    # Menghapus tanda # tetapi mempertahankan kata hashtag
    # Contoh: #ArtificialIntelligence -> ArtificialIntelligence
    text = re.sub(r"#(?=\w)", "", text)

    # Mengubah menjadi lowercase
    text = text.lower()

    # Merapikan whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


# ============================================================
# 3. MEMBACA DATASET POST PER KUARTAL
# ============================================================

print("=" * 65)
print("PERSIAPAN KORPUS TOPIC MODELING")
print("=" * 65)

all_data = []

for quarter in QUARTERS:

    # Mencari file post untuk kuartal terkait
    matching_files = [
        file for file in INPUT_DIR.glob("*.csv")
        if quarter.lower() in file.name.lower()
        and "post" in file.name.lower()
        and "comment" not in file.name.lower()
        and "reply" not in file.name.lower()
    ]

    if not matching_files:
        raise FileNotFoundError(
            f"File post untuk {quarter} tidak ditemukan."
        )

    if len(matching_files) > 1:
        raise ValueError(
            f"Ditemukan lebih dari satu file post untuk {quarter}: "
            f"{[f.name for f in matching_files]}"
        )

    file_path = matching_files[0]

    print(f"\nMembaca: {file_path.name}")

    df = pd.read_csv(file_path)

    # Memastikan kolom yang dibutuhkan tersedia
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Kolom berikut tidak ditemukan di {file_path.name}: "
            f"{missing_columns}"
        )

    # Menambahkan label kuartal
    df["quarter"] = quarter

    all_data.append(df)

    print(f"Jumlah data: {len(df):,}")


# Menggabungkan seluruh kuartal
data = pd.concat(all_data, ignore_index=True)

data = data.reset_index(drop=True)

initial_total = len(data)

print("\n" + "=" * 65)
print("DATA AWAL")
print("=" * 65)

print(f"Total data awal: {initial_total:,}")


# ============================================================
# 4. MENYIAPKAN AUDIT DATA
# ============================================================

audit_rows = []

report = []

def record_exclusion(df, reason):
    """
    Menyimpan data yang dikeluarkan beserta alasannya.
    """

    if df.empty:
        return

    temp = df.copy()
    temp["exclusion_reason"] = reason

    audit_rows.append(temp)


# ============================================================
# 5. MENGHAPUS POST_ID KOSONG
# ============================================================

blank_id = (
    data["post_id"].isna()
    | data["post_id"].astype(str).str.strip().eq("")
)

removed_blank_id = data[blank_id].copy()

record_exclusion(
    removed_blank_id,
    "post_id kosong"
)

data = data[~blank_id].copy()

print("\n--- Pemeriksaan post_id ---")
print(f"post_id kosong: {len(removed_blank_id):,}")


# ============================================================
# 6. MENGHAPUS POST_ID DUPLIKAT
# ============================================================

duplicate_id_mask = data.duplicated(
    subset=["post_id"],
    keep="first"
)

duplicate_id_rows = data[duplicate_id_mask].copy()

record_exclusion(
    duplicate_id_rows,
    "post_id duplikat"
)

data = data[~duplicate_id_mask].copy()

print("\n--- Deduplikasi post_id ---")
print(f"post_id duplikat dihapus: {len(duplicate_id_rows):,}")


# ============================================================
# 7. TEXT CLEANING
# ============================================================

print("\n--- Proses text cleaning ---")

# Mempertahankan text_cleaned asli
# Hasil cleaning disimpan di kolom text_modeling

data["text_modeling"] = (
    data["text_cleaned"]
    .apply(clean_text_for_topic_modeling)
)

# Menghapus teks kosong setelah cleaning
blank_text_mask = (
    data["text_modeling"].isna()
    | data["text_modeling"].str.strip().eq("")
)

blank_text_rows = data[blank_text_mask].copy()

record_exclusion(
    blank_text_rows,
    "Teks kosong setelah cleaning"
)

data = data[~blank_text_mask].copy()

print(f"Teks kosong setelah cleaning: {len(blank_text_rows):,}")


# ============================================================
# 8. MENGHITUNG JUMLAH KATA
# ============================================================

# Menghitung kata berdasarkan pemisahan whitespace
data["text_word_count"] = (
    data["text_modeling"]
    .apply(lambda text: len(text.split()))
)

# Menghitung panjang karakter
data["text_length_chars"] = (
    data["text_modeling"]
    .str.len()
)


# ============================================================
# 9. MENERAPKAN BATAS MINIMAL 4 KATA
# ============================================================

short_text_mask = data["text_word_count"] < MIN_WORDS

short_text_rows = data[short_text_mask].copy()

record_exclusion(
    short_text_rows,
    f"Teks kurang dari {MIN_WORDS} kata"
)

data = data[~short_text_mask].copy()

print("\n--- Filter minimal kata ---")
print(f"Batas minimal kata: {MIN_WORDS}")
print(f"Teks di bawah batas minimal: {len(short_text_rows):,}")


# ============================================================
# 10. MENGHAPUS TEKS IDENTIK DALAM KUARTAL YANG SAMA
# ============================================================

# Deduplikasi dilakukan berdasarkan hasil cleaning.
# Teks yang sama pada kuartal berbeda tetap dipertahankan.

duplicate_text_mask = data.duplicated(
    subset=["quarter", "text_modeling"],
    keep="first"
)

duplicate_text_rows = data[duplicate_text_mask].copy()

record_exclusion(
    duplicate_text_rows,
    "Teks identik dalam kuartal yang sama"
)

data = data[~duplicate_text_mask].copy()

print("\n--- Deduplikasi teks ---")
print(
    "Teks identik dalam kuartal yang sama dihapus: "
    f"{len(duplicate_text_rows):,}"
)


# ============================================================
# 11. MEMBUAT LAPORAN JUMLAH DATA PER KUARTAL
# ============================================================

for quarter in QUARTERS:

    initial_count = sum(
        len(df[df["quarter"] == quarter])
        for df in all_data
    )

    final_count = len(
        data[data["quarter"] == quarter]
    )

    report.append({
        "quarter": quarter,
        "jumlah_data_awal": initial_count,
        "jumlah_data_akhir": final_count,
        "jumlah_data_dikeluarkan": (
            initial_count - final_count
        )
    })


report_df = pd.DataFrame(report)


# ============================================================
# 12. MENYUSUN DATASET FINAL
# ============================================================

# Menyimpan kolom asli dan kolom hasil preprocessing

final_columns = [
    col for col in data.columns
    if col in [
        "keyword",
        "post_id",
        "url",
        "author_username",
        "timestamp",
        "text_cleaned",
        "quarter",
        "text_modeling",
        "text_length_chars",
        "text_word_count",
    ]
]

data = data[final_columns].copy()

data = data.reset_index(drop=True)


# ============================================================
# 13. MENYIMPAN HASIL
# ============================================================

data.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8-sig"
)

report_df.to_csv(
    REPORT_FILE,
    index=False,
    encoding="utf-8-sig"
)

# Menggabungkan seluruh data yang dikeluarkan untuk audit
if audit_rows:

    audit_df = pd.concat(
        audit_rows,
        ignore_index=True
    )

    audit_df.to_csv(
        AUDIT_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 14. RINGKASAN HASIL AKHIR
# ============================================================

print("\n" + "=" * 65)
print("RINGKASAN HASIL PERSIAPAN KORPUS")
print("=" * 65)

print(f"Total data awal       : {initial_total:,}")
print(f"Total data akhir      : {len(data):,}")
print(f"Total data dikeluarkan: {initial_total - len(data):,}")

print("\nDistribusi data per kuartal:")
print(
    data["quarter"]
    .value_counts()
    .reindex(QUARTERS, fill_value=0)
)

print("\nStatistik panjang teks:")

print(
    data[
        ["text_length_chars", "text_word_count"]
    ].describe()
)

print("\nKolom dataset final:")
print(data.columns.tolist())

print("\nFile berhasil disimpan:")
print(f"1. Dataset korpus : {OUTPUT_FILE}")
print(f"2. Laporan        : {REPORT_FILE}")

if audit_rows:
    print(f"3. Audit data     : {AUDIT_FILE}")

print("\n" + "=" * 65)
print("PERSIAPAN KORPUS SELESAI")
print("BERTopic BELUM DIJALANKAN")
print("=" * 65)
