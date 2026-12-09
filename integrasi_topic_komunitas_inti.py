
import pandas as pd
import re
from pathlib import Path


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# Hasil topic assignment dari BERTopic
TOPIC_PATH = (
    BASE_DIR
    / "hasil_topic_modeling"
    / "topik"
    / "hasil_topic_assignment.csv"
)

# Folder berisi enam file komunitas inti
COMMUNITY_DIR = BASE_DIR / "komunitas_inti"

# Folder output baru
OUTPUT_DIR = (
    BASE_DIR
    / "hasil_topic_modeling"
    / "integrasi_komunitas_inti"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Enam kuartal penelitian
QUARTERS = [
    "Q1_2025",
    "Q2_2025",
    "Q3_2025",
    "Q4_2025",
    "Q1_2026",
    "Q2_2026"
]

MIN_COMMUNITY_SIZE = 5


# ============================================================
# 2. FUNGSI NORMALISASI USERNAME
# ============================================================

def normalize_username(value):

    if pd.isna(value):
        return None

    value = str(value).strip().lower()

    # Menghapus @ di awal username
    value = re.sub(r"^@", "", value)

    if value in ["", "nan", "none", "null"]:
        return None

    return value


# ============================================================
# 3. MEMBACA HASIL TOPIC ASSIGNMENT
# ============================================================

print("\n" + "=" * 65)
print("[1/6] MEMBACA HASIL TOPIC ASSIGNMENT")
print("=" * 65)

if not TOPIC_PATH.exists():
    raise FileNotFoundError(
        f"File topic assignment tidak ditemukan: {TOPIC_PATH}"
    )

df_topic = pd.read_csv(TOPIC_PATH)

# Validasi kolom wajib
required_topic = [
    "post_id",
    "author_username",
    "quarter",
    "topic_id"
]

missing_topic = [
    col for col in required_topic
    if col not in df_topic.columns
]

if missing_topic:
    raise ValueError(
        f"Kolom berikut tidak ditemukan dalam topic assignment: "
        f"{missing_topic}"
    )

# Mempertahankan username asli, membuat kolom kunci terpisah
df_topic["username_key"] = (
    df_topic["author_username"].apply(normalize_username)
)

# Normalisasi label kuartal
df_topic["quarter"] = (
    df_topic["quarter"].astype("string").str.strip()
)

# Validasi kuartal
invalid_quarters = sorted(
    set(df_topic["quarter"].dropna().unique()) - set(QUARTERS)
)

if invalid_quarters:
    raise ValueError(
        f"Ditemukan label kuartal tidak dikenal: {invalid_quarters}"
    )

# Validasi topic_id
if df_topic["topic_id"].isna().any():
    raise ValueError(
        "Ditemukan topic_id kosong dalam topic assignment."
    )

print("Jumlah dokumen:", len(df_topic))
print("Jumlah username unik:",
      df_topic["username_key"].nunique())

print("\nDistribusi dokumen per kuartal:")
print(df_topic["quarter"].value_counts().sort_index())


# ============================================================
# 4. MEMBACA KOMUNITAS INTI ENAM KUARTAL
# ============================================================

print("\n" + "=" * 65)
print("[2/6] MEMBACA DATA KOMUNITAS INTI")
print("=" * 65)

community_frames = []

for quarter in QUARTERS:

    path = (
        COMMUNITY_DIR
        / f"community_inti_{quarter}.csv"
    )

    if not path.exists():
        raise FileNotFoundError(
            f"File komunitas tidak ditemukan: {path}"
        )

    df = pd.read_csv(path)

    required_comm = [
        "username",
        "quarter",
        "community_id",
        "community_size"
    ]

    missing_comm = [
        col for col in required_comm
        if col not in df.columns
    ]

    if missing_comm:
        raise ValueError(
            f"Kolom {missing_comm} tidak ditemukan pada {path.name}"
        )

    # Normalisasi username
    df["username_key"] = (
        df["username"].apply(normalize_username)
    )

    # Normalisasi label kuartal dari file
    df["quarter"] = (
        df["quarter"].astype("string").str.strip()
    )

    # Pastikan isi file sesuai dengan nama file kuartalnya
    quarter_values = set(df["quarter"].dropna().unique())

    if quarter_values != {quarter}:
        raise ValueError(
            f"Label quarter pada {path.name} tidak sesuai. "
            f"Ditemukan: {quarter_values}, "
            f"seharusnya: {quarter}"
        )

    # Pastikan community_size bertipe numerik
    df["community_size"] = pd.to_numeric(
        df["community_size"],
        errors="coerce"
    )

    if df["community_size"].isna().any():
        raise ValueError(
            f"Ditemukan community_size kosong/tidak valid "
            f"pada {path.name}"
        )

    # Filter komunitas inti >= 5 anggota
    df = df[
        df["community_size"] >= MIN_COMMUNITY_SIZE
    ].copy()

    # Username kosong tidak boleh digunakan untuk merge
    df = df[
        df["username_key"].notna()
    ].copy()

    # Mempertahankan kolom yang diperlukan
    df = df[
        [
            "username",
            "username_key",
            "quarter",
            "community_id",
            "community_size"
        ]
    ].copy()

    community_frames.append(df)

    print(
        f"{quarter}: "
        f"{len(df)} pengguna, "
        f"{df['community_id'].nunique()} komunitas"
    )


# Gabungkan enam file komunitas
df_community = pd.concat(
    community_frames,
    ignore_index=True
)

# Validasi duplikasi username dalam kuartal yang sama
duplicate = df_community.duplicated(
    subset=["username_key", "quarter"],
    keep=False
)

if duplicate.any():

    duplicate_data = df_community.loc[
        duplicate,
        [
            "username",
            "username_key",
            "quarter",
            "community_id"
        ]
    ]

    duplicate_data.to_csv(
        OUTPUT_DIR / "audit_username_komunitas_duplikat.csv",
        index=False,
        encoding="utf-8-sig"
    )

    raise ValueError(
        "Ditemukan username yang tercatat lebih dari satu kali "
        "dalam kuartal yang sama. "
        "Periksa audit_username_komunitas_duplikat.csv."
    )

print("\nTotal anggota komunitas inti:",
      len(df_community))

print("Total komunitas enam kuartal:",
      df_community.groupby("quarter")[
          "community_id"
      ].nunique().sum())


# ============================================================
# 5. INTEGRASI TOPIK DAN KOMUNITAS INTI
# ============================================================

print("\n" + "=" * 65)
print("[3/6] INTEGRASI TOPIK DAN KOMUNITAS INTI")
print("=" * 65)

# Kolom komunitas yang akan ditambahkan
community_columns = [
    "username_key",
    "quarter",
    "community_id",
    "community_size"
]

# Left join:
# Semua dokumen BERTopic tetap dipertahankan
df_integrasi = df_topic.merge(
    df_community[community_columns],
    on=[
        "username_key",
        "quarter"
    ],
    how="left",
    validate="many_to_one",
    indicator=True
)

# Status integrasi
df_integrasi["community_status"] = (
    df_integrasi["_merge"]
    .map({
        "both": "Komunitas inti",
        "left_only": "Di luar komunitas inti"
    })
)

# Hapus kolom teknis merge
df_integrasi.drop(
    columns=["_merge"],
    inplace=True
)

# Simpan hasil integrasi tingkat dokumen
df_integrasi.to_csv(
    OUTPUT_DIR
    / "hasil_integrasi_topik_komunitas_inti.csv",
    index=False,
    encoding="utf-8-sig"
)

# Hitung kecocokan
matched = (
    df_integrasi["community_status"]
    == "Komunitas inti"
).sum()

unmatched = len(df_integrasi) - matched

match_percentage = (
    matched / len(df_integrasi) * 100
    if len(df_integrasi) > 0
    else 0
)

print("Total dokumen:", len(df_integrasi))
print("Dokumen cocok:", matched)
print("Dokumen di luar komunitas inti:", unmatched)

print(
    "Persentase dokumen cocok:",
    round(match_percentage, 2),
    "%"
)


# ============================================================
# 6. DISTRIBUSI TOPIK PER KOMUNITAS PER KUARTAL
# ============================================================

print("\n" + "=" * 65)
print("[4/6] DISTRIBUSI TOPIK PER KOMUNITAS")
print("=" * 65)

# Hanya dokumen yang memiliki komunitas inti
df_core = df_integrasi[
    df_integrasi["community_status"] == "Komunitas inti"
].copy()

# Hitung jumlah dokumen untuk setiap kombinasi:
# quarter + community_id + topic_id
distribusi = (
    df_core.groupby(
        [
            "quarter",
            "community_id",
            "topic_id"
        ],
        dropna=False
    )
    .size()
    .reset_index(name="jumlah_dokumen")
)

# Hitung total dokumen dalam masing-masing komunitas-kuartal
distribusi["total_dokumen_komunitas"] = (
    distribusi.groupby(
        [
            "quarter",
            "community_id"
        ]
    )["jumlah_dokumen"]
    .transform("sum")
)

# Hitung persentase topik dalam komunitas
distribusi["persentase_topik"] = (
    distribusi["jumlah_dokumen"]
    / distribusi["total_dokumen_komunitas"]
    * 100
)

distribusi["persentase_topik"] = (
    distribusi["persentase_topik"].round(2)
)

# Urutkan data
distribusi = distribusi.sort_values(
    [
        "quarter",
        "community_id",
        "jumlah_dokumen"
    ],
    ascending=[True, True, False]
)

distribusi.to_csv(
    OUTPUT_DIR
    / "distribusi_topik_komunitas_inti.csv",
    index=False,
    encoding="utf-8-sig"
)

print("Distribusi topik berhasil dibuat.")


# ============================================================
# 7. CROSTAB JUMLAH TOPIK PER KUARTAL
# ============================================================

print("\n" + "=" * 65)
print("[5/6] MEMBUAT CROSTAB")
print("=" * 65)

for quarter in QUARTERS:

    df_q = df_core[
        df_core["quarter"] == quarter
    ].copy()

    # Baris = komunitas
    # Kolom = topic_id
    crosstab = pd.crosstab(
        df_q["community_id"],
        df_q["topic_id"]
    )

    crosstab.to_csv(
        OUTPUT_DIR
        / f"crosstab_komunitas_ke_topik_{quarter}.csv",
        encoding="utf-8-sig"
    )

    print(
        f"{quarter}: "
        f"{len(crosstab)} komunitas, "
        f"{len(crosstab.columns)} topik"
    )


# Crosstab gabungan enam kuartal
# community_id harus dipasangkan dengan quarter
# karena nomor komunitas dapat berulang antar-kuartal.

crosstab_gabungan = pd.crosstab(
    [
        df_core["quarter"],
        df_core["community_id"]
    ],
    df_core["topic_id"]
)

crosstab_gabungan.to_csv(
    OUTPUT_DIR
    / "crosstab_komunitas_ke_topik_gabungan.csv",
    encoding="utf-8-sig"
)

print("Crosstab gabungan selesai.")


# ============================================================
# 8. RINGKASAN HASIL INTEGRASI PER KUARTAL
# ============================================================

print("\n" + "=" * 65)
print("[6/6] RINGKASAN HASIL INTEGRASI")
print("=" * 65)

ringkasan = []

for quarter in QUARTERS:

    df_q = df_integrasi[
        df_integrasi["quarter"] == quarter
    ].copy()

    df_q_core = df_q[
        df_q["community_status"] == "Komunitas inti"
    ]

    total = len(df_q)
    cocok = len(df_q_core)
    tidak_cocok = total - cocok

    persentase = (
        cocok / total * 100
        if total > 0
        else 0
    )

    ringkasan.append({

        "quarter": quarter,

        "total_dokumen": total,

        "dokumen_komunitas_inti": cocok,

        "dokumen_di_luar_komunitas_inti": tidak_cocok,

        "persentase_cocok": round(
            persentase,
            2
        ),

        "jumlah_komunitas_inti": (
            df_q_core["community_id"].nunique()
        ),

        "jumlah_pengguna_komunitas_inti_tercocok": (
            df_q_core["username_key"].nunique()
        ),

        "jumlah_topik_terdeteksi": (
            df_q_core["topic_id"].nunique()
        )
    })


df_ringkasan = pd.DataFrame(ringkasan)

df_ringkasan.to_csv(
    OUTPUT_DIR
    / "ringkasan_integrasi_komunitas_inti.csv",
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. RINGKASAN AKHIR
# ============================================================

print("\n" + "=" * 65)
print("INTEGRASI BERTopic + KOMUNITAS INTI SELESAI")
print("=" * 65)

print("\nRingkasan per kuartal:")

print(
    df_ringkasan.to_string(index=False)
)

print("\nTotal dokumen:", len(df_integrasi))
print("Dokumen cocok:", matched)
print("Dokumen tidak cocok:", unmatched)

print(
    "Persentase kecocokan:",
    round(match_percentage, 2),
    "%"
)

print("\nSeluruh output tersimpan di:")
print(OUTPUT_DIR)

print("\nProses selesai.")
