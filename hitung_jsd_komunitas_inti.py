import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations


# ============================================================
# 1. KONFIGURASI
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

# File hasil integrasi dokumen BERTopic dengan komunitas inti
DISTRIBUTION_FILE = (
    BASE_DIR
    / "hasil_topic_modeling"
    / "integrasi_komunitas_inti"
    / "distribusi_topik_komunitas_inti.csv"
)

# Folder berisi anggota komunitas inti per kuartal
COMMUNITY_DIR = BASE_DIR / "komunitas_inti"

# Pola nama file anggota komunitas inti
# Contoh: community_inti_Q1_2025.csv
COMMUNITY_FILE_PATTERN = "community_inti_{quarter}.csv"

# Folder output
OUTPUT_DIR = (
    BASE_DIR
    / "hasil_topic_modeling"
    / "integrasi_komunitas_inti"
    / "hasil_jsd_komunitas_inti"
)

QUARTERS = [
    "Q1_2025",
    "Q2_2025",
    "Q3_2025",
    "Q4_2025",
    "Q1_2026",
    "Q2_2026",
]

# JSD dihitung menggunakan seluruh topic_id yang tersedia dalam
# distribusi topik, termasuk topic -1 (outlier BERTopic).
INCLUDE_OUTLIER_TOPIC = True

# Minimal jumlah dokumen pada setiap komunitas agar JSD dihitung.
# Nilai 1 berarti semua komunitas yang memiliki minimal 1 dokumen
# dapat dihitung. Naikkan jika ingin mengecualikan komunitas
# dengan dokumen yang terlalu sedikit.
MIN_DOCS_PER_COMMUNITY = 1

# Minimal jumlah pengguna yang sama/persisten untuk membentuk
# hubungan komunitas antar-kuartal.
MIN_PERSISTENT_USERS = 1

# Kolom pada file distribusi topik komunitas inti
COL_QUARTER = "quarter"
COL_COMMUNITY = "community_id"
COL_TOPIC = "topic_id"
COL_DOC_COUNT = "jumlah_dokumen"

# Kolom pada file anggota komunitas inti
COL_USERNAME = "username"


# ============================================================
# 2. FUNGSI BANTU
# ============================================================

def read_csv_robust(path):
    """Membaca CSV dengan beberapa alternatif encoding."""
    encodings = ["utf-8-sig", "utf-8", "latin1"]

    for encoding in encodings:
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError(f"Gagal membaca file: {path}")


def normalize_username(value):
    """Menyamakan format username untuk pencocokan antar-kuartal."""
    if pd.isna(value):
        return None

    username = str(value).strip().lower()

    if username.startswith("@"):
        username = username[1:]

    if not username or username in {"nan", "none"}:
        return None

    return username


def normalize_community_id(value):
    """Menghindari perbedaan format ID komunitas saat dibandingkan."""
    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.endswith(".0"):
        value = value[:-2]

    return value if value else None


def entropy_base2(probabilities):
    """Menghitung entropi Shannon dengan log basis 2."""
    probabilities = np.asarray(probabilities, dtype=float)
    probabilities = probabilities[probabilities > 0]

    if len(probabilities) == 0:
        return 0.0

    return float(-np.sum(probabilities * np.log2(probabilities)))


def calculate_jsd(counts_a, counts_b):
    """
    Menghitung Jensen-Shannon Divergence (JSD) basis 2.

    Hasil berada pada rentang 0 sampai 1:
    - 0: distribusi identik
    - mendekati 1: distribusi semakin berbeda

    Catatan: fungsi ini menghasilkan divergence, bukan
    Jensen-Shannon distance (akar kuadrat dari divergence).
    """
    a = np.asarray(counts_a, dtype=float)
    b = np.asarray(counts_b, dtype=float)

    sum_a = a.sum()
    sum_b = b.sum()

    if sum_a == 0 or sum_b == 0:
        return np.nan

    p = a / sum_a
    q = b / sum_b
    m = (p + q) / 2

    jsd = entropy_base2(m) - (
        entropy_base2(p) + entropy_base2(q)
    ) / 2

    # Menghindari nilai negatif sangat kecil akibat floating point
    return float(max(0.0, jsd))


def load_community_memberships():
    """
    Membaca file anggota komunitas inti per kuartal.

    Menghasilkan:
    memberships[quarter][username] = community_id

    Jika satu username tercatat pada lebih dari satu komunitas
    dalam kuartal yang sama, pasangan username-komunitas tetap
    dipertahankan dalam tabel membership. Untuk pemetaan sederhana
    ini, username yang muncul pada beberapa komunitas akan
    menghasilkan lebih dari satu relasi.
    """
    membership_rows = []

    for quarter in QUARTERS:
        file_path = COMMUNITY_DIR / COMMUNITY_FILE_PATTERN.format(
            quarter=quarter
        )

        if not file_path.exists():
            print(f"[PERINGATAN] File anggota tidak ditemukan: {file_path}")
            continue

        df = read_csv_robust(file_path)

        required = {COL_USERNAME, COL_COMMUNITY}
        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Kolom {missing} tidak ditemukan pada {file_path.name}. "
                f"Kolom yang tersedia: {list(df.columns)}"
            )

        temp = df[[COL_USERNAME, COL_COMMUNITY]].copy()
        temp["quarter"] = quarter
        temp["username_norm"] = temp[COL_USERNAME].apply(
            normalize_username
        )
        temp["community_norm"] = temp[COL_COMMUNITY].apply(
            normalize_community_id
        )

        temp = temp.dropna(
            subset=["username_norm", "community_norm"]
        )

        temp = temp[
            ["quarter", "username_norm", "community_norm"]
        ].drop_duplicates()

        membership_rows.append(temp)

        print(
            f"[OK] {quarter}: "
            f"{temp['username_norm'].nunique():,} username unik, "
            f"{temp['community_norm'].nunique():,} komunitas"
        )

    if not membership_rows:
        raise FileNotFoundError(
            "Tidak ada file anggota komunitas inti yang berhasil dibaca."
        )

    memberships = pd.concat(membership_rows, ignore_index=True)

    return memberships


# ============================================================
# 3. MEMBACA DISTRIBUSI TOPIK KOMUNITAS INTI
# ============================================================

print("=" * 65)
print("PERHITUNGAN JSD SETELAH INTEGRASI KOMUNITAS INTI")
print("=" * 65)

if not DISTRIBUTION_FILE.exists():
    raise FileNotFoundError(
        f"File distribusi topik tidak ditemukan:\n{DISTRIBUTION_FILE}"
    )

df_dist = read_csv_robust(DISTRIBUTION_FILE)

required_columns = {
    COL_QUARTER,
    COL_COMMUNITY,
    COL_TOPIC,
    COL_DOC_COUNT,
}
missing_columns = required_columns - set(df_dist.columns)

if missing_columns:
    raise ValueError(
        f"Kolom {missing_columns} tidak ditemukan pada file distribusi. "
        f"Kolom yang tersedia: {list(df_dist.columns)}"
    )

df_dist = df_dist[
    [COL_QUARTER, COL_COMMUNITY, COL_TOPIC, COL_DOC_COUNT]
].copy()

df_dist[COL_QUARTER] = df_dist[COL_QUARTER].astype(str)
df_dist[COL_COMMUNITY] = df_dist[COL_COMMUNITY].apply(
    normalize_community_id
)
df_dist[COL_DOC_COUNT] = pd.to_numeric(
    df_dist[COL_DOC_COUNT], errors="coerce"
).fillna(0)

# Topic ID dibuat konsisten sebagai string agar seluruh vektor
# menggunakan dimensi topik yang sama.
df_dist[COL_TOPIC] = df_dist[COL_TOPIC].astype(str)

df_dist = df_dist.dropna(
    subset=[COL_QUARTER, COL_COMMUNITY, COL_TOPIC]
)

if not INCLUDE_OUTLIER_TOPIC:
    df_dist = df_dist[df_dist[COL_TOPIC] != "-1"]

# Agregasi ulang untuk memastikan tidak ada baris ganda
df_dist = (
    df_dist.groupby(
        [COL_QUARTER, COL_COMMUNITY, COL_TOPIC],
        as_index=False
    )[COL_DOC_COUNT]
    .sum()
)

topic_ids = sorted(df_dist[COL_TOPIC].unique().tolist())

if not topic_ids:
    raise ValueError("Tidak ditemukan topic_id pada file distribusi.")

print(f"\nJumlah topic_id yang digunakan: {len(topic_ids)}")
print(f"Topic ID: {topic_ids}")

# Matriks distribusi komunitas:
# (quarter, community_id) -> jumlah dokumen per topic_id
community_topic_counts = {}

for (quarter, community_id), group in df_dist.groupby(
    [COL_QUARTER, COL_COMMUNITY]
):
    counts = (
        group.set_index(COL_TOPIC)[COL_DOC_COUNT]
        .reindex(topic_ids, fill_value=0)
        .to_numpy(dtype=float)
    )

    community_topic_counts[(quarter, community_id)] = counts


# ============================================================
# 4. JSD GLOBAL ANTAR-KUARTAL: KHUSUS DOKUMEN KOMUNITAS INTI
# ============================================================

# Distribusi global core-only dihitung dengan menjumlahkan dokumen
# seluruh komunitas inti pada setiap kuartal.
global_topic_counts = (
    df_dist.groupby([COL_QUARTER, COL_TOPIC])[COL_DOC_COUNT]
    .sum()
    .unstack(fill_value=0)
    .reindex(index=QUARTERS, columns=topic_ids, fill_value=0)
)

global_rows = []

for quarter_a, quarter_b in zip(QUARTERS[:-1], QUARTERS[1:]):
    counts_a = global_topic_counts.loc[quarter_a].to_numpy(dtype=float)
    counts_b = global_topic_counts.loc[quarter_b].to_numpy(dtype=float)

    jsd = calculate_jsd(counts_a, counts_b)

    global_rows.append({
        "quarter_awal": quarter_a,
        "quarter_akhir": quarter_b,
        "jumlah_dokumen_awal": int(counts_a.sum()),
        "jumlah_dokumen_akhir": int(counts_b.sum()),
        "jsd_core_only": jsd,
        "metrik": "Jensen-Shannon Divergence (base 2)",
    })

df_global_jsd = pd.DataFrame(global_rows)


# ============================================================
# 5. MEMBACA ANGGOTA KOMUNITAS INTI
# ============================================================

print("\nMembaca anggota komunitas inti...")
memberships = load_community_memberships()


# ============================================================
# 6. MEMBENTUK TRANSISI KOMUNITAS DARI USER PERSISTEN
# ============================================================

# Transisi komunitas dibentuk dari username yang muncul pada
# dua kuartal berurutan. Dengan demikian, community_id tidak
# diasumsikan memiliki identitas yang sama antar-kuartal.
transition_rows = []

for quarter_a, quarter_b in zip(QUARTERS[:-1], QUARTERS[1:]):
    members_a = memberships[
        memberships["quarter"] == quarter_a
    ][["username_norm", "community_norm"]].drop_duplicates()

    members_b = memberships[
        memberships["quarter"] == quarter_b
    ][["username_norm", "community_norm"]].drop_duplicates()

    persistent_users = set(members_a["username_norm"]) & set(
        members_b["username_norm"]
    )

    if not persistent_users:
        print(
            f"[PERINGATAN] Tidak ada pengguna persisten "
            f"antara {quarter_a} dan {quarter_b}."
        )
        continue

    persistent_a = members_a[
        members_a["username_norm"].isin(persistent_users)
    ]

    persistent_b = members_b[
        members_b["username_norm"].isin(persistent_users)
    ]

    # Hubungkan komunitas asal dan tujuan berdasarkan pengguna
    # yang sama pada kedua kuartal.
    overlap = persistent_a.merge(
        persistent_b,
        on="username_norm",
        suffixes=("_awal", "_akhir"),
        how="inner"
    )

    overlap_counts = (
        overlap.groupby(
            ["community_norm_awal", "community_norm_akhir"]
        )["username_norm"]
        .nunique()
        .reset_index(name="jumlah_user_persisten")
    )

    # Ukuran komunitas pada masing-masing kuartal
    size_a = (
        members_a.groupby("community_norm")["username_norm"]
        .nunique()
        .to_dict()
    )

    size_b = (
        members_b.groupby("community_norm")["username_norm"]
        .nunique()
        .to_dict()
    )

    for _, row in overlap_counts.iterrows():
        source_community = row["community_norm_awal"]
        target_community = row["community_norm_akhir"]
        shared_users = int(row["jumlah_user_persisten"])

        if shared_users < MIN_PERSISTENT_USERS:
            continue

        source_size = int(size_a.get(source_community, 0))
        target_size = int(size_b.get(target_community, 0))

        union_size = source_size + target_size - shared_users
        jaccard = (
            shared_users / union_size
            if union_size > 0
            else np.nan
        )

        transition_rows.append({
            "quarter_awal": quarter_a,
            "community_awal": source_community,
            "quarter_akhir": quarter_b,
            "community_akhir": target_community,
            "jumlah_user_persisten": shared_users,
            "ukuran_komunitas_awal": source_size,
            "ukuran_komunitas_akhir": target_size,
            "jaccard_overlap": jaccard,
        })

df_transitions = pd.DataFrame(transition_rows)

if df_transitions.empty:
    print(
        "\n[PERINGATAN] Tidak ditemukan transisi komunitas "
        "berdasarkan pengguna persisten."
    )


# ============================================================
# 7. JSD DISTRIBUSI TOPIK PADA TRANSISI KOMUNITAS
# ============================================================

community_jsd_rows = []

for _, transition in df_transitions.iterrows():
    quarter_a = transition["quarter_awal"]
    quarter_b = transition["quarter_akhir"]
    community_a = transition["community_awal"]
    community_b = transition["community_akhir"]

    key_a = (quarter_a, community_a)
    key_b = (quarter_b, community_b)

    counts_a = community_topic_counts.get(key_a)
    counts_b = community_topic_counts.get(key_b)

    if counts_a is None or counts_b is None:
        jsd = np.nan
        docs_a = 0 if counts_a is None else int(counts_a.sum())
        docs_b = 0 if counts_b is None else int(counts_b.sum())
        status = "Distribusi topik komunitas tidak ditemukan"
    else:
        docs_a = int(counts_a.sum())
        docs_b = int(counts_b.sum())

        if (
            docs_a < MIN_DOCS_PER_COMMUNITY
            or docs_b < MIN_DOCS_PER_COMMUNITY
        ):
            jsd = np.nan
            status = "Dokumen di bawah ambang minimum"
        else:
            jsd = calculate_jsd(counts_a, counts_b)
            status = "Berhasil dihitung"

    community_jsd_rows.append({
        **transition.to_dict(),
        "jumlah_dokumen_komunitas_awal": docs_a,
        "jumlah_dokumen_komunitas_akhir": docs_b,
        "jsd_topik": jsd,
        "status_perhitungan": status,
        "metrik": "Jensen-Shannon Divergence (base 2)",
    })

df_community_jsd = pd.DataFrame(community_jsd_rows)


# ============================================================
# 8. MENYIMPAN HASIL
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

global_output = OUTPUT_DIR / "jsd_global_core_only_antar_kuartal.csv"
transition_output = OUTPUT_DIR / "transisi_komunitas_berdasarkan_user_persisten.csv"
community_output = OUTPUT_DIR / "jsd_topik_antar_transisi_komunitas.csv"
global_distribution_output = OUTPUT_DIR / "distribusi_global_topik_core_only.csv"

df_global_jsd.to_csv(
    global_output, index=False, encoding="utf-8-sig"
)

df_transitions.to_csv(
    transition_output, index=False, encoding="utf-8-sig"
)

df_community_jsd.to_csv(
    community_output, index=False, encoding="utf-8-sig"
)

global_topic_counts.reset_index().to_csv(
    global_distribution_output,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 9. RINGKASAN HASIL
# ============================================================

print("\n" + "=" * 65)
print("PERHITUNGAN SELESAI")
print("=" * 65)

print("\n1. JSD Global Core-only")
if not df_global_jsd.empty:
    print(df_global_jsd.to_string(index=False))

print("\n2. Jumlah transisi komunitas:", len(df_transitions))

print(
    "3. Transisi komunitas dengan JSD berhasil dihitung:",
    (
        (df_community_jsd["status_perhitungan"] == "Berhasil dihitung").sum()
        if not df_community_jsd.empty
        else 0
    )
)

print("\nFile output:")
print(f"- {global_output}")
print(f"- {transition_output}")
print(f"- {community_output}")
print(f"- {global_distribution_output}")

print("\nCatatan interpretasi:")
print(
    "- JSD 0 menunjukkan distribusi topik yang identik; "
    "nilai yang lebih tinggi menunjukkan perbedaan distribusi topik."
)
print(
    "- JSD dihitung dengan basis 2 dan menghasilkan divergence "
    "(rentang teoritis 0-1), bukan akar kuadrat divergence."
)
print(
    "- Transisi komunitas dibentuk dari username yang bertahan "
    "pada dua kuartal berurutan. Satu komunitas dapat terhubung "
    "ke beberapa komunitas pada kuartal berikutnya (split/merge)."
)
print(
    "- JSD antar-transisi komunitas membandingkan distribusi topik "
    "komunitas asal dan tujuan; interpretasikan bersama jumlah "
    "user persisten, Jaccard overlap, dan jumlah dokumen."
)
