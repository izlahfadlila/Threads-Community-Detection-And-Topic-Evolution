import os
import re
import json
import math
import random
import hashlib
import warnings
from pathlib import Path

import hdbscan
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import optuna
import pandas as pd
import seaborn as sns

from bertopic import BERTopic
from bertopic.representation import MaximalMarginalRelevance
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import CountVectorizer
from scipy.spatial.distance import jensenshannon
from umap import UMAP

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# 1. konfigurasi utama
# ============================================================

CONFIG = {
    "base_dir": str(Path(__file__).resolve().parent),

    # file korpus hasil persiapan
    "corpus_path": "hasil_persiapan_korpus/dataset_korpus_topic_modeling.csv",

    # folder output
    "output_dir": "hasil_topic_modeling",

    # enam kuartal yang dianalisis
    "quarters": [
        "Q1_2025",
        "Q2_2025",
        "Q3_2025",
        "Q4_2025",
        "Q1_2026",
        "Q2_2026",
    ],

    # file komunitas leiden
    "community_csv_pattern": (
        "hasil_network/graph/{quarter}/community_{quarter}.csv"
    ),

    "community_graphml_pattern": (
        "hasil_network/graph/{quarter}/graph_{quarter}_leiden.graphml"
    ),

    # kolom korpus
    "text_column": "text_modeling",
    "username_column": "author_username",
    "quarter_column": "quarter",

    # seed
    "seed": 42,

    # embedding
    "embedding_model_name": "intfloat/multilingual-e5-base",
    "use_e5_prefix": True,
    "embedding_batch_size": 32,
    "embedding_device": "cpu",

    # pengaturan tuning
    "optuna_trials": 30,
    "optuna_timeout": None,

    # coherence dihitung pada maksimal 2.000 dokumen
    # gunakan None jika ingin memakai seluruh dokumen
    "coherence_max_docs": 2000,

    # parameter pencarian UMAP
    "umap_search": {
        "n_neighbors_min": 5,
        "n_neighbors_max": 30,
        "n_components_min": 5,
        "n_components_max": 10,
        "min_dist_min": 0.0,
        "min_dist_max": 0.3,
    },

    # parameter pencarian HDBSCAN
    "hdbscan_search": {
        "min_cluster_size_min": 10,
        "min_cluster_size_max": 40,
        "min_samples_min": 3,
        "min_samples_max": 15,
    },

    # parameter UMAP final jika tuning belum dijalankan
    "default_umap": {
        "n_neighbors": 15,
        "n_components": 5,
        "min_dist": 0.0,
        "metric": "cosine",
    },

    # parameter HDBSCAN final jika tuning belum dijalankan
    "default_hdbscan": {
        "min_cluster_size": 15,
        "min_samples": 5,
        "metric": "euclidean",
        "cluster_selection_method": "eom",
    },

    # representasi topik
    "ngram_range": (1, 2),
    "min_df": 2,
    "top_n_words": 10,
    "mmr_diversity": 0.4,

    # reduksi outlier pada model final
    "reduce_outliers": False,

    # tahapan yang dijalankan
    "flags": {
        "RUN_INSPECTION": False,
        "RUN_EMBEDDING": False,
        "RUN_OPTUNA": False,
        "RUN_FINAL_MODEL": False,
        "RUN_INTEGRATION": True,
        "RUN_EVOLUTION_AND_PLOTS": True,
    },
}


# ============================================================
# 2. stopword bahasa indonesia dan inggris
# ============================================================

STOPWORDS_ID = {
    "yang", "dan", "di", "ke", "dari", "ini", "itu", "dengan", "untuk",
    "pada", "adalah", "ia", "ya", "aja", "ajah", "sih", "deh", "dong",
    "nih", "tuh", "loh", "kok", "pun", "lah", "kah", "kan", "tau",
    "tahu", "jadi", "juga", "bisa", "ada", "tidak", "tak", "ga", "gak",
    "nggak", "enggak", "klo", "kalau", "karna", "karena", "biar",
    "supaya", "agar", "lebih", "kurang", "sangat", "banget", "amat",
    "paling", "sama", "seperti", "kayak", "kaya", "macam", "tentang",
    "soal", "buat", "bikin", "pakai", "pake", "pakek", "udah", "sudah",
    "belum", "lagi", "masih", "akan", "sedang", "telah", "baru", "lama",
    "dulu", "nanti", "hari", "tadi", "kemarin", "besok", "bulan",
    "tahun", "orang", "aku", "gue", "gw", "saya", "kamu", "lu", "lo",
    "dia", "mereka", "kita", "kami", "nya", "ku", "mu", "si", "sang",
    "para", "semua", "tiap", "setiap", "banyak", "sedikit", "beberapa",
    "satu", "dua", "tiga", "dll", "dst", "dkk", "yg", "dg", "dgn",
    "jd", "jg", "tdk", "blm", "krn", "utk", "dr", "pd", "kpd", "sm",
    "tp", "tapi", "namun", "padahal", "melainkan", "serta", "atau",
    "ataupun", "jika", "bila", "manakala", "saat", "ketika", "sebelum",
    "sesudah", "setelah", "sementara", "selama", "hingga", "sampai",
    "oleh", "antara", "atas", "bawah", "dalam", "luar", "depan",
    "belakang", "samping", "sekitar", "tanpa", "demi", "bagi", "guna",
    "walau", "walaupun", "meski", "meskipun", "kendati", "wkwk",
    "wkwkwk", "haha", "hahaha", "hehe", "anjir", "anjay", "bjir",
    "bro", "kak", "gan", "min", "guys", "salam", "mohon", "izin",
    "share", "info", "fyi",
}

STOPWORDS_EN = {
    "the", "and", "for", "are", "but", "not", "you", "all", "can",
    "had", "her", "was", "one", "our", "out", "day", "get", "has",
    "him", "his", "how", "man", "new", "now", "old", "see", "two",
    "way", "who", "boy", "did", "its", "let", "put", "say", "she",
    "too", "use", "with", "have", "this", "will", "your", "from",
    "they", "been", "many", "some", "time", "very", "when", "much",
    "then", "them", "these", "what", "about", "which", "their",
    "there", "would", "make", "like", "into", "just", "know",
    "take", "people", "year", "good", "come", "could", "than",
    "look", "only", "over", "such", "also", "back", "after",
    "work", "first", "well", "even", "want", "because", "any",
    "give", "most", "us", "is", "it", "in", "on", "to", "of",
    "as", "at", "by", "an", "be", "or", "if", "no", "my", "me",
    "we", "he", "do", "up", "go", "am", "thread", "threads",
    "post", "posts", "reply", "replies", "http", "https", "www",
}


# ============================================================
# 3. fungsi dasar
# ============================================================

def set_global_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch
        torch.manual_seed(seed)
    except Exception:
        pass


def normalize_username(value):
    if pd.isna(value):
        return ""

    value = str(value).strip().lower()

    if value.startswith("@"):
        value = value[1:]

    return value


def normalize_quarter(value):
    if pd.isna(value):
        return ""

    return str(value).strip().upper().replace(" ", "_")


def prepare_directories(base_path):
    root = base_path / CONFIG["output_dir"]

    dirs = {
        "root": root,
        "embeddings": root / "embeddings",
        "optuna": root / "optuna",
        "model": root / "model",
        "topik": root / "topik",
        "integrasi": root / "integrasi",
        "grafik": root / "grafik",
    }

    for folder in dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    return dirs


# ============================================================
# 4. memuat dan memeriksa korpus
# ============================================================

def load_corpus(base_path):
    corpus_path = base_path / CONFIG["corpus_path"]

    if not corpus_path.exists():
        raise FileNotFoundError(
            f"file korpus tidak ditemukan: {corpus_path}"
        )

    df = pd.read_csv(
        corpus_path,
        dtype=str,
        keep_default_na=False,
    )

    required_columns = {
        CONFIG["text_column"],
        CONFIG["quarter_column"],
        CONFIG["username_column"],
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"kolom wajib tidak ditemukan: {missing}"
        )

    df["quarter"] = df[CONFIG["quarter_column"]].apply(
        normalize_quarter
    )

    df["text_modeling"] = (
        df[CONFIG["text_column"]]
        .astype(str)
        .str.strip()
    )

    df["author_username_clean"] = (
        df[CONFIG["username_column"]]
        .apply(normalize_username)
    )

    df = df[
        df["quarter"].isin(CONFIG["quarters"])
    ].copy()

    df = df[
        df["text_modeling"].str.strip().ne("")
    ].copy()

    df = df.reset_index(drop=True)

    if df.empty:
        raise RuntimeError("korpus kosong setelah pemuatan data.")

    return df


def inspect_corpus(df, base_path, dirs):
    print("\n[1/7] inspeksi korpus dan file komunitas")

    report = {
        "total_dokumen": len(df),
        "jumlah_kuartal": df["quarter"].nunique(),
        "distribusi_kuartal": (
            df["quarter"].value_counts().to_dict()
        ),
        "jumlah_username_kosong": int(
            df["author_username_clean"].eq("").sum()
        ),
        "jumlah_teks_kosong": int(
            df["text_modeling"].str.strip().eq("").sum()
        ),
    }

    print(f"  total dokumen: {len(df)}")

    for quarter in CONFIG["quarters"]:
        count = int((df["quarter"] == quarter).sum())
        print(f"  {quarter}: {count} dokumen")

    community_report = {}

    for quarter in CONFIG["quarters"]:
        csv_path = base_path / (
            CONFIG["community_csv_pattern"].format(
                quarter=quarter
            )
        )

        graphml_path = base_path / (
            CONFIG["community_graphml_pattern"].format(
                quarter=quarter
            )
        )

        if csv_path.exists():
            community_report[quarter] = {
                "path": str(csv_path),
                "source": "csv",
                "exists": True,
            }
            print(f"  komunitas {quarter}: ditemukan CSV")

        elif graphml_path.exists():
            community_report[quarter] = {
                "path": str(graphml_path),
                "source": "graphml",
                "exists": True,
            }
            print(f"  komunitas {quarter}: ditemukan GraphML")

        else:
            community_report[quarter] = {
                "exists": False,
            }
            print(
                f"  [peringatan] file komunitas {quarter} tidak ditemukan"
            )

    report["communities"] = community_report

    with open(
        dirs["topik"] / "inspeksi_korpus.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, ensure_ascii=False, indent=2)

    return report


# ============================================================
# 5. membuat dan menyimpan embedding
# ============================================================

def get_corpus_fingerprint(docs):
    digest = hashlib.sha256()

    digest.update(
        CONFIG["embedding_model_name"].encode("utf-8")
    )

    digest.update(
        str(CONFIG["use_e5_prefix"]).encode("utf-8")
    )

    for doc in docs:
        digest.update(doc.encode("utf-8"))
        digest.update(b"\n")

    return digest.hexdigest()


def get_or_compute_embeddings(docs, dirs):
    print("\n[2/7] memuat atau menghitung embedding")

    model_name = CONFIG["embedding_model_name"]
    fingerprint = get_corpus_fingerprint(docs)

    cache_file = (
        dirs["embeddings"] /
        f"embeddings_{fingerprint[:16]}.npy"
    )

    metadata_file = (
        dirs["embeddings"] /
        f"metadata_{fingerprint[:16]}.json"
    )

    if cache_file.exists() and metadata_file.exists():
        with open(metadata_file, "r", encoding="utf-8") as file:
            metadata = json.load(file)

        if (
            metadata.get("fingerprint") == fingerprint
            and metadata.get("jumlah_dokumen") == len(docs)
        ):
            embeddings = np.load(cache_file)

            if embeddings.shape[0] == len(docs):
                print(
                    f"  embedding cache ditemukan: {embeddings.shape}"
                )
                return embeddings

    print(f"  model embedding: {model_name}")
    print("  device: cpu")
    print(
        f"  batch size: {CONFIG['embedding_batch_size']}"
    )

    if CONFIG["use_e5_prefix"] and "e5" in model_name.lower():
        embedding_docs = [
            f"passage: {doc}" for doc in docs
        ]
    else:
        embedding_docs = docs

    embedder = SentenceTransformer(
        model_name,
        device=CONFIG["embedding_device"],
    )

    embeddings = embedder.encode(
        embedding_docs,
        batch_size=CONFIG["embedding_batch_size"],
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    np.save(cache_file, embeddings)

    metadata = {
        "model_name": model_name,
        "use_e5_prefix": CONFIG["use_e5_prefix"],
        "jumlah_dokumen": len(docs),
        "embedding_shape": list(embeddings.shape),
        "fingerprint": fingerprint,
    }

    with open(
        metadata_file,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"  embedding selesai: {embeddings.shape}")
    print(f"  cache: {cache_file}")

    return embeddings


# ============================================================
# 6. vectorizer dan representasi topik
# ============================================================

def build_vectorizer():
    stopwords = sorted(
        STOPWORDS_ID | STOPWORDS_EN
    )

    return CountVectorizer(
        ngram_range=CONFIG["ngram_range"],
        min_df=CONFIG["min_df"],
        stop_words=stopwords,
        token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]{1,}\b",
    )


def build_representation_model():
    return {
        "MMR": MaximalMarginalRelevance(
            diversity=CONFIG["mmr_diversity"]
        )
    }


# ============================================================
# 7. menghitung coherence dan topic diversity
# ============================================================

def tokenize_documents(docs):
    vectorizer = build_vectorizer()

    tokenized = []

    for doc in docs:
        try:
            tokens = vectorizer.build_analyzer()(doc)
            tokenized.append(tokens)
        except Exception:
            tokenized.append([])

    return tokenized


def compute_coherence_and_diversity(
    topic_model,
    docs,
    top_n=10,
):
    topic_info = topic_model.get_topic_info()

    valid_topic_ids = [
        topic_id
        for topic_id in topic_info["Topic"].tolist()
        if topic_id != -1
    ]

    if not valid_topic_ids:
        return 0.0, 0.0

    topic_words = []

    for topic_id in valid_topic_ids:
        words_scores = topic_model.get_topic(topic_id) or []

        words = [
            word
            for word, _ in words_scores[:top_n]
            if word and word.strip()
        ]

        if words:
            topic_words.append(words)

    if not topic_words:
        return 0.0, 0.0

    all_words = [
        word
        for words in topic_words
        for word in words
    ]

    diversity = (
        len(set(all_words)) / max(len(all_words), 1)
    )

    max_docs = CONFIG["coherence_max_docs"]

    if max_docs is not None and len(docs) > max_docs:
        rng = np.random.default_rng(CONFIG["seed"])
        indices = rng.choice(
            len(docs),
            size=max_docs,
            replace=False,
        )
        coherence_docs = [docs[i] for i in sorted(indices)]
    else:
        coherence_docs = docs

    try:
        from gensim.corpora import Dictionary
        from gensim.models.coherencemodel import CoherenceModel

        tokenized_docs = tokenize_documents(coherence_docs)

        dictionary = Dictionary(tokenized_docs)

        if len(dictionary) == 0:
            return 0.0, round(diversity, 4)

        coherence_model = CoherenceModel(
            topics=topic_words,
            texts=tokenized_docs,
            dictionary=dictionary,
            coherence="c_v",
            processes=1,
        )

        coherence = float(
            coherence_model.get_coherence()
        )

        if not math.isfinite(coherence):
            coherence = 0.0

    except Exception as error:
        print(
            f"  [peringatan] coherence gagal dihitung: {error}"
        )
        coherence = 0.0

    return (
        round(coherence, 4),
        round(diversity, 4),
    )


# ============================================================
# 8. membuat model bertopic untuk tuning
# ============================================================

def build_topic_model(umap_params, hdbscan_params):
    umap_model = UMAP(
        n_neighbors=umap_params["n_neighbors"],
        n_components=umap_params["n_components"],
        min_dist=umap_params["min_dist"],
        metric="cosine",
        random_state=CONFIG["seed"],
        low_memory=True,
    )

    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=hdbscan_params["min_cluster_size"],
        min_samples=hdbscan_params["min_samples"],
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True,
    )

    return BERTopic(
        embedding_model=None,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=build_vectorizer(),
        representation_model=build_representation_model(),
        top_n_words=CONFIG["top_n_words"],
        calculate_probabilities=False,
        verbose=False,
    )


# ============================================================
# 9. tuning gabungan umap dan hdbscan menggunakan optuna
# ============================================================

def run_optuna_tuning(docs, embeddings, dirs):
    print("\n[3/7] tuning gabungan UMAP dan HDBSCAN")

    search_umap = CONFIG["umap_search"]
    search_hdbscan = CONFIG["hdbscan_search"]

    def objective(trial):
        set_global_seed(CONFIG["seed"])

        umap_params = {
            "n_neighbors": trial.suggest_int(
                "n_neighbors",
                search_umap["n_neighbors_min"],
                min(
                    search_umap["n_neighbors_max"],
                    len(docs) - 1,
                ),
            ),

            "n_components": trial.suggest_int(
                "n_components",
                search_umap["n_components_min"],
                search_umap["n_components_max"],
            ),

            "min_dist": trial.suggest_float(
                "min_dist",
                search_umap["min_dist_min"],
                search_umap["min_dist_max"],
            ),
        }

        hdbscan_params = {
            "min_cluster_size": trial.suggest_int(
                "min_cluster_size",
                search_hdbscan["min_cluster_size_min"],
                search_hdbscan["min_cluster_size_max"],
            ),

            "min_samples": trial.suggest_int(
                "min_samples",
                search_hdbscan["min_samples_min"],
                search_hdbscan["min_samples_max"],
            ),
        }

        try:
            model = build_topic_model(
                umap_params,
                hdbscan_params,
            )

            topics, _ = model.fit_transform(
                docs,
                embeddings=embeddings,
            )

            topic_ids = set(topics)

            active_topics = [
                topic_id
                for topic_id in topic_ids
                if topic_id != -1
            ]

            n_topics = len(active_topics)

            outlier_ratio = (
                sum(topic == -1 for topic in topics)
                / max(len(topics), 1)
            )

            if n_topics < 2:
                return 0.0, 0.0, 1.0

            coherence, diversity = (
                compute_coherence_and_diversity(
                    model,
                    docs,
                    CONFIG["top_n_words"],
                )
            )

            trial.set_user_attr(
                "jumlah_topik",
                n_topics,
            )

            trial.set_user_attr(
                "jumlah_outlier",
                int(sum(topic == -1 for topic in topics)),
            )

            trial.set_user_attr(
                "persen_outlier",
                round(outlier_ratio * 100, 2),
            )

            print(
                f"  trial {trial.number + 1}: "
                f"topik={n_topics}, "
                f"coherence={coherence}, "
                f"diversity={diversity}, "
                f"outlier={outlier_ratio:.4f}"
            )

            return (
                coherence,
                diversity,
                outlier_ratio,
            )

        except Exception as error:
            print(
                f"  trial {trial.number + 1} gagal: {error}"
            )

            return 0.0, 0.0, 1.0

    sampler = optuna.samplers.TPESampler(
        seed=CONFIG["seed"],
        multivariate=True,
    )

    study = optuna.create_study(
        directions=[
            "maximize",
            "maximize",
            "minimize",
        ],
        sampler=sampler,
        study_name="bertopic_umap_hdbscan_six_quarters",
    )

    study.optimize(
        objective,
        n_trials=CONFIG["optuna_trials"],
        timeout=CONFIG["optuna_timeout"],
        show_progress_bar=True,
    )

    # simpan seluruh hasil trial
    trial_rows = []

    for trial in study.trials:
        if trial.values is None:
            continue

        row = {
            "trial": trial.number,
            "coherence_cv": trial.values[0],
            "topic_diversity": trial.values[1],
            "outlier_ratio": trial.values[2],
            "jumlah_topik": trial.user_attrs.get(
                "jumlah_topik"
            ),
            "jumlah_outlier": trial.user_attrs.get(
                "jumlah_outlier"
            ),
            "persen_outlier": trial.user_attrs.get(
                "persen_outlier"
            ),
        }

        row.update(trial.params)
        trial_rows.append(row)

    df_trials = pd.DataFrame(trial_rows)

    df_trials.to_csv(
        dirs["optuna"] / "seluruh_hasil_trial.csv",
        index=False,
    )

    # ambil pareto front
    pareto_trials = study.best_trials

    pareto_rows = []

    for trial in pareto_trials:
        row = {
            "trial": trial.number,
            "coherence_cv": trial.values[0],
            "topic_diversity": trial.values[1],
            "outlier_ratio": trial.values[2],
        }

        row.update(trial.params)
        pareto_rows.append(row)

    df_pareto = pd.DataFrame(pareto_rows)

    df_pareto.to_csv(
        dirs["optuna"] / "pareto_front.csv",
        index=False,
    )

    if df_pareto.empty:
        raise RuntimeError(
            "tidak ada trial valid pada pareto front."
        )

    # normalisasi metrik agar ketiganya bisa dibandingkan
    score_columns = [
        "coherence_cv",
        "topic_diversity",
        "outlier_ratio",
    ]

    normalized = df_pareto[score_columns].copy()

    for column in [
        "coherence_cv",
        "topic_diversity",
    ]:
        min_value = normalized[column].min()
        max_value = normalized[column].max()

        if max_value == min_value:
            normalized[column] = 0.5
        else:
            normalized[column] = (
                normalized[column] - min_value
            ) / (max_value - min_value)

    # semakin kecil outlier ratio semakin baik
    min_outlier = normalized["outlier_ratio"].min()
    max_outlier = normalized["outlier_ratio"].max()

    if max_outlier == min_outlier:
        normalized["outlier_score"] = 0.5
    else:
        normalized["outlier_score"] = (
            max_outlier - normalized["outlier_ratio"]
        ) / (max_outlier - min_outlier)

    df_pareto["balanced_score"] = normalized[
        [
            "coherence_cv",
            "topic_diversity",
            "outlier_score",
        ]
    ].mean(axis=1)

    best_row = df_pareto.loc[
        df_pareto["balanced_score"].idxmax()
    ]

    best_config = {
        "umap": {
            "n_neighbors": int(best_row["n_neighbors"]),
            "n_components": int(best_row["n_components"]),
            "min_dist": float(best_row["min_dist"]),
            "metric": "cosine",
        },

        "hdbscan": {
            "min_cluster_size": int(
                best_row["min_cluster_size"]
            ),
            "min_samples": int(best_row["min_samples"]),
            "metric": "euclidean",
            "cluster_selection_method": "eom",
        },

        "tuning_metrics": {
            "coherence_cv": float(
                best_row["coherence_cv"]
            ),
            "topic_diversity": float(
                best_row["topic_diversity"]
            ),
            "outlier_ratio": float(
                best_row["outlier_ratio"]
            ),
            "balanced_score": float(
                best_row["balanced_score"]
            ),
        },

        "selected_trial": int(best_row["trial"]),
    }

    with open(
        dirs["optuna"] / "konfigurasi_optimal.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            best_config,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print("\n  konfigurasi optimal:")
    print(json.dumps(best_config, indent=2))

    return best_config


# ============================================================
# 10. melatih model final pada enam kuartal
# ============================================================

def train_final_model(
    df,
    docs,
    embeddings,
    best_config,
    dirs,
):
    print("\n[4/7] melatih model final pada enam kuartal")

    umap_params = best_config["umap"]
    hdbscan_params = best_config["hdbscan"]

    set_global_seed(CONFIG["seed"])

    topic_model = build_topic_model(
        umap_params,
        hdbscan_params,
    )

    topics_raw, _ = topic_model.fit_transform(
        docs,
        embeddings=embeddings,
    )

    topics_final = list(topics_raw)

    outlier_before = sum(
        topic == -1 for topic in topics_raw
    )

    if CONFIG["reduce_outliers"] and outlier_before > 0:
        try:
            topics_final = topic_model.reduce_outliers(
                docs,
                topics_raw,
                strategy="c-tf-idf",
            )

            topic_model.update_topics(
                docs,
                topics=topics_final,
                vectorizer_model=build_vectorizer(),
            )

        except Exception as error:
            print(
                f"  [peringatan] reduksi outlier gagal: {error}"
            )
            topics_final = list(topics_raw)

    outlier_after = sum(
        topic == -1 for topic in topics_final
    )

    df_result = df.copy()

    df_result["topic_raw"] = topics_raw
    df_result["topic_id"] = topics_final

    # simpan hasil penugasan topik
    df_result.to_csv(
        dirs["topik"] / "hasil_topic_assignment.csv",
        index=False,
    )

    # ringkasan topik
    topic_info = topic_model.get_topic_info()

    topic_rows = []

    for _, row in topic_info.iterrows():
        topic_id = int(row["Topic"])

        subset = df_result[
            df_result["topic_id"] == topic_id
        ]

        if topic_id == -1:
            keywords = "outlier / tidak terklasifikasi"
        else:
            word_scores = topic_model.get_topic(topic_id) or []

            keywords = ", ".join(
                word
                for word, _ in word_scores[
                    :CONFIG["top_n_words"]
                ]
            )

        sample_posts = subset[
            "text_modeling"
        ].head(5).tolist()

        quarter_counts = (
            subset["quarter"].value_counts().to_dict()
        )

        topic_row = {
            "topic_id": topic_id,
            "jumlah_post": len(subset),
            "persen_korpus": round(
                len(subset) / max(len(df_result), 1) * 100,
                2,
            ),
            "top_keywords": keywords,
        }

        for quarter in CONFIG["quarters"]:
            topic_row[f"jumlah_{quarter}"] = int(
                quarter_counts.get(quarter, 0)
            )

        for index in range(5):
            topic_row[f"contoh_post_{index + 1}"] = (
                sample_posts[index]
                if index < len(sample_posts)
                else ""
            )

        topic_rows.append(topic_row)

    df_topic_summary = pd.DataFrame(topic_rows)

    df_topic_summary.to_csv(
        dirs["topik"] / "ringkasan_topic_model.csv",
        index=False,
    )

    # hitung metrik final
    coherence, diversity = compute_coherence_and_diversity(
        topic_model,
        docs,
        CONFIG["top_n_words"],
    )

    metrics = {
        "total_dokumen": len(df_result),
        "jumlah_topik_aktif": len(
            set(topics_final) - {-1}
        ),
        "outlier_sebelum": int(outlier_before),
        "persen_outlier_sebelum": round(
            outlier_before / max(len(docs), 1) * 100,
            2,
        ),
        "outlier_sesudah": int(outlier_after),
        "persen_outlier_sesudah": round(
            outlier_after / max(len(docs), 1) * 100,
            2,
        ),
        "coherence_cv": coherence,
        "topic_diversity": diversity,
        "embedding_model": CONFIG["embedding_model_name"],
        "embedding_device": CONFIG["embedding_device"],
        "umap": umap_params,
        "hdbscan": hdbscan_params,
    }

    with open(
        dirs["topik"] / "metrik_model_final.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # simpan model
    model_path = dirs["model"] / "bertopic_six_quarters"

    topic_model.save(
        str(model_path),
        serialization="pickle",
    )

    print(
        f"  jumlah topik aktif: {metrics['jumlah_topik_aktif']}"
    )
    print(
        f"  outlier: {outlier_before} -> {outlier_after}"
    )
    print(f"  coherence: {coherence}")
    print(f"  diversity: {diversity}")
    print(f"  model tersimpan: {model_path}")

    return topic_model, df_result, metrics


# ============================================================
# 11. memuat data komunitas leiden
# ============================================================

def load_communities(base_path):
    community_frames = []

    for quarter in CONFIG["quarters"]:
        csv_path = base_path / (
            CONFIG["community_csv_pattern"].format(
                quarter=quarter
            )
        )

        graphml_path = base_path / (
            CONFIG["community_graphml_pattern"].format(
                quarter=quarter
            )
        )

        if csv_path.exists():
            df_comm = pd.read_csv(
                csv_path,
                dtype=str,
                keep_default_na=False,
            )

            user_col = next(
                (
                    col
                    for col in [
                        "username",
                        "author_username",
                    ]
                    if col in df_comm.columns
                ),
                None,
            )

            community_col = next(
                (
                    col
                    for col in [
                        "community_id",
                        "community",
                    ]
                    if col in df_comm.columns
                ),
                None,
            )

            if not user_col or not community_col:
                raise ValueError(
                    f"kolom username/community tidak ditemukan "
                    f"pada {csv_path}. kolom tersedia: "
                    f"{list(df_comm.columns)}"
                )

            df_comm["username_clean"] = (
                df_comm[user_col].apply(normalize_username)
            )

            df_comm["community_label"] = (
                df_comm[community_col]
                .astype(str)
                .str.strip()
            )

            df_comm["quarter"] = quarter

            df_comm.loc[
                df_comm["community_label"].eq(""),
                "community_label",
            ] = "Tanpa Komunitas"

            df_comm = df_comm[
                [
                    "username_clean",
                    "quarter",
                    "community_label",
                ]
            ]

            df_comm = df_comm.drop_duplicates(
                subset=[
                    "username_clean",
                    "quarter",
                ]
            )

            community_frames.append(df_comm)

            print(
                f"  komunitas {quarter}: "
                f"{len(df_comm)} pengguna"
            )

        elif graphml_path.exists():
            graph = nx.read_graphml(graphml_path)

            rows = []

            for node, attrs in graph.nodes(data=True):
                community = attrs.get(
                    "community_id",
                    attrs.get(
                        "community",
                        "Tanpa Komunitas",
                    ),
                )

                rows.append({
                    "username_clean": normalize_username(node),
                    "quarter": quarter,
                    "community_label": str(community),
                })

            community_frames.append(
                pd.DataFrame(rows)
            )

            print(
                f"  komunitas {quarter}: "
                f"menggunakan GraphML"
            )

        else:
            print(
                f"  [peringatan] komunitas {quarter} tidak ditemukan"
            )

    if not community_frames:
        return pd.DataFrame(
            columns=[
                "username_clean",
                "quarter",
                "community_label",
            ]
        )

    communities = pd.concat(
        community_frames,
        ignore_index=True,
    )

    return communities


# ============================================================
# 12. integrasi topik dengan komunitas
# ============================================================

def integrate_topics_and_communities(
    df_result,
    base_path,
    dirs,
):
    print("\n[5/7] integrasi topik dan komunitas leiden")

    df_comm = load_communities(base_path)

    merged = pd.merge(
        df_result,
        df_comm,
        left_on=[
            "author_username_clean",
            "quarter",
        ],
        right_on=[
            "username_clean",
            "quarter",
        ],
        how="left",
        validate="many_to_one",
    )

    merged["community_label"] = (
        merged["community_label"]
        .fillna("Tanpa Komunitas")
        .astype(str)
        .str.strip()
    )

    merged.loc[
        merged["community_label"].eq(""),
        "community_label",
    ] = "Tanpa Komunitas"

    # simpan data integrasi
    merged.to_csv(
        dirs["integrasi"] /
        "hasil_integrasi_topik_komunitas.csv",
        index=False,
    )

    # crosstab gabungan
    pd.crosstab(
        merged["community_label"],
        merged["topic_id"],
    ).to_csv(
        dirs["integrasi"] /
        "crosstab_komunitas_ke_topik_gabungan.csv"
    )

    pd.crosstab(
        merged["topic_id"],
        merged["community_label"],
    ).to_csv(
        dirs["integrasi"] /
        "crosstab_topik_ke_komunitas_gabungan.csv"
    )

    # crosstab per kuartal
    for quarter in CONFIG["quarters"]:
        subset = merged[
            merged["quarter"] == quarter
        ]

        pd.crosstab(
            subset["community_label"],
            subset["topic_id"],
        ).to_csv(
            dirs["integrasi"] /
            f"crosstab_komunitas_ke_topik_{quarter}.csv"
        )

        pd.crosstab(
            subset["topic_id"],
            subset["community_label"],
        ).to_csv(
            dirs["integrasi"] /
            f"crosstab_topik_ke_komunitas_{quarter}.csv"
        )

    # laporan kecocokan integrasi
    total = len(merged)

    no_community = int(
        (
            merged["community_label"] == "Tanpa Komunitas"
        ).sum()
    )

    matched = total - no_community

    summary = {
        "total_dokumen": total,
        "dokumen_dengan_komunitas": matched,
        "dokumen_tanpa_komunitas": no_community,
        "persen_cocok": round(
            matched / max(total, 1) * 100,
            2,
        ),
        "persen_tanpa_komunitas": round(
            no_community / max(total, 1) * 100,
            2,
        ),
    }

    with open(
        dirs["integrasi"] / "laporan_integrasi.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        f"  dokumen cocok: {matched}/{total} "
        f"({summary['persen_cocok']}%)"
    )

    print(
        f"  tanpa komunitas: {no_community}/{total} "
        f"({summary['persen_tanpa_komunitas']}%)"
    )

    return merged, summary


# ============================================================
# 13. distribusi topik per kuartal
# ============================================================

def analyze_topic_distribution(merged, dirs):
    print("\n[6/7] analisis distribusi dan evolusi topik")

    all_topics = sorted(
        merged["topic_id"].dropna().astype(int).unique()
    )

    distribution_rows = []

    for quarter in CONFIG["quarters"]:
        subset = merged[
            merged["quarter"] == quarter
        ]

        total = len(subset)

        counts = (
            subset["topic_id"]
            .value_counts()
            .to_dict()
        )

        for topic_id in all_topics:
            count = int(counts.get(topic_id, 0))

            distribution_rows.append({
                "quarter": quarter,
                "topic_id": topic_id,
                "jumlah_post": count,
                "total_post_kuartal": total,
                "proporsi": round(
                    count / max(total, 1),
                    6,
                ),
                "persen": round(
                    count / max(total, 1) * 100,
                    2,
                ),
            })

    df_distribution = pd.DataFrame(
        distribution_rows
    )

    df_distribution.to_csv(
        dirs["topik"] /
        "distribusi_topik_per_kuartal.csv",
        index=False,
    )

    # tabel ringkasan topik untuk enam kuartal
    pivot = df_distribution.pivot_table(
        index="topic_id",
        columns="quarter",
        values="jumlah_post",
        aggfunc="sum",
        fill_value=0,
    )

    pivot = pivot.reindex(
        columns=CONFIG["quarters"],
        fill_value=0,
    )

    pivot.to_csv(
        dirs["topik"] /
        "ringkasan_topik_enam_kuartal.csv"
    )

    # evolusi topik untuk setiap pasangan kuartal berurutan
    evolution_rows = []
    jsd_rows = []

    active_topics = [
        topic
        for topic in all_topics
        if topic != -1
    ]

    for index in range(len(CONFIG["quarters"]) - 1):
        q_prev = CONFIG["quarters"][index]
        q_curr = CONFIG["quarters"][index + 1]

        prev = merged[
            merged["quarter"] == q_prev
        ]

        curr = merged[
            merged["quarter"] == q_curr
        ]

        n_prev = len(prev)
        n_curr = len(curr)

        vec_prev = np.array(
            [
                (prev["topic_id"] == topic).sum()
                for topic in active_topics
            ],
            dtype=float,
        )

        vec_curr = np.array(
            [
                (curr["topic_id"] == topic).sum()
                for topic in active_topics
            ],
            dtype=float,
        )

        if (
            len(active_topics) > 0
            and vec_prev.sum() > 0
            and vec_curr.sum() > 0
        ):
            p_prev = vec_prev / vec_prev.sum()
            p_curr = vec_curr / vec_curr.sum()

            js_distance = float(
                jensenshannon(
                    p_prev,
                    p_curr,
                    base=2.0,
                )
            )

            js_divergence = js_distance ** 2

        else:
            js_divergence = 0.0

        jsd_rows.append({
            "quarter_sebelumnya": q_prev,
            "quarter_sekarang": q_curr,
            "js_divergence": round(
                js_divergence,
                6,
            ),
        })

        rank_prev = {
            topic: rank + 1
            for rank, topic in enumerate(
                prev[
                    prev["topic_id"] != -1
                ]["topic_id"]
                .value_counts()
                .index.tolist()
            )
        }

        rank_curr = {
            topic: rank + 1
            for rank, topic in enumerate(
                curr[
                    curr["topic_id"] != -1
                ]["topic_id"]
                .value_counts()
                .index.tolist()
            )
        }

        for topic_id in active_topics:
            count_prev = int(
                (prev["topic_id"] == topic_id).sum()
            )

            count_curr = int(
                (curr["topic_id"] == topic_id).sum()
            )

            pct_prev = (
                count_prev / max(n_prev, 1) * 100
            )

            pct_curr = (
                count_curr / max(n_curr, 1) * 100
            )

            diff = pct_curr - pct_prev

            if count_prev == 0 and count_curr > 0:
                status = "emergence"

            elif count_prev > 0 and count_curr == 0:
                status = "disappearance"

            elif diff > 1:
                status = "growth"

            elif diff < -1:
                status = "decline"

            else:
                status = "persistence"

            rank_prev_value = rank_prev.get(topic_id)
            rank_curr_value = rank_curr.get(topic_id)

            if (
                rank_prev_value is not None
                and rank_curr_value is not None
            ):
                rank_change = (
                    rank_prev_value - rank_curr_value
                )
            else:
                rank_change = None

            evolution_rows.append({
                "quarter_sebelumnya": q_prev,
                "quarter_sekarang": q_curr,
                "topic_id": topic_id,
                f"jumlah_{q_prev}": count_prev,
                f"persen_{q_prev}": round(
                    pct_prev,
                    2,
                ),
                f"jumlah_{q_curr}": count_curr,
                f"persen_{q_curr}": round(
                    pct_curr,
                    2,
                ),
                "selisih_poin_persen": round(
                    diff,
                    2,
                ),
                f"rank_{q_prev}": rank_prev_value,
                f"rank_{q_curr}": rank_curr_value,
                "perubahan_rank_positif_naik": rank_change,
                "kategori_evolusi": status,
            })

    df_evolution = pd.DataFrame(evolution_rows)

    df_evolution.to_csv(
        dirs["topik"] /
        "evolusi_topik_semua_kuartal.csv",
        index=False,
    )

    df_jsd = pd.DataFrame(jsd_rows)

    df_jsd.to_csv(
        dirs["topik"] /
        "jsd_antar_kuartal.csv",
        index=False,
    )

    print("  distribusi topik selesai")
    print("  evolusi topik selesai")
    print("  js divergence selesai")

    return df_distribution, df_evolution, df_jsd


# ============================================================
# 14. visualisasi hasil
# ============================================================

def generate_plots(
    merged,
    df_distribution,
    dirs,
):
    print("\n[7/7] membuat visualisasi")

    if merged.empty:
        print("  [peringatan] data kosong, visualisasi dilewati")
        return

    # grafik tren delapan topik terbesar
    active = df_distribution[
        df_distribution["topic_id"] != -1
    ].copy()

    if not active.empty:
        top_topics = (
            active.groupby("topic_id")["jumlah_post"]
            .sum()
            .sort_values(ascending=False)
            .head(8)
            .index.tolist()
        )

        plot_df = active[
            active["topic_id"].isin(top_topics)
        ].copy()

        plot_df["topic_label"] = (
            plot_df["topic_id"].apply(
                lambda value: f"Topik {value}"
            )
        )

        plt.figure(figsize=(11, 6))

        sns.lineplot(
            data=plot_df,
            x="quarter",
            y="persen",
            hue="topic_label",
            marker="o",
        )

        plt.title(
            "Tren Proporsi Topik pada Enam Kuartal"
        )

        plt.xlabel("Kuartal")
        plt.ylabel("Proporsi Postingan (%)")

        plt.xticks(
            rotation=30,
            ha="right",
        )

        plt.legend(
            bbox_to_anchor=(1.02, 1),
            loc="upper left",
        )

        plt.tight_layout()

        plt.savefig(
            dirs["grafik"] /
            "tren_proporsi_topik_enam_kuartal.png",
            dpi=150,
        )

        plt.close()

    # heatmap distribusi topik per kuartal
    pivot = df_distribution.pivot_table(
        index="topic_id",
        columns="quarter",
        values="jumlah_post",
        aggfunc="sum",
        fill_value=0,
    )

    pivot = pivot.reindex(
        columns=CONFIG["quarters"],
        fill_value=0,
    )

    pivot = pivot.drop(
        index=-1,
        errors="ignore",
    )

    if not pivot.empty:
        plt.figure(figsize=(11, 8))

        sns.heatmap(
            pivot,
            cmap="YlGnBu",
            annot=True,
            fmt="d",
        )

        plt.title(
            "Heatmap Distribusi Topik per Kuartal"
        )

        plt.xlabel("Kuartal")
        plt.ylabel("Topic ID")

        plt.tight_layout()

        plt.savefig(
            dirs["grafik"] /
            "heatmap_topik_per_kuartal.png",
            dpi=150,
        )

        plt.close()

    # heatmap komunitas dan topik per kuartal
    for quarter in CONFIG["quarters"]:
        subset = merged[
            merged["quarter"] == quarter
        ]

        if subset.empty:
            continue

        cross_tab = pd.crosstab(
            subset["community_label"],
            subset["topic_id"],
        )

        if cross_tab.empty:
            continue

        # ambil sepuluh komunitas dengan jumlah dokumen terbanyak
        top_communities = (
            cross_tab.sum(axis=1)
            .sort_values(ascending=False)
            .head(10)
            .index
        )

        cross_tab = cross_tab.loc[
            top_communities
        ]

        plt.figure(figsize=(12, 7))

        sns.heatmap(
            cross_tab,
            cmap="YlGnBu",
            annot=True,
            fmt="d",
        )

        plt.title(
            f"Distribusi Topik per Komunitas - {quarter}"
        )

        plt.xlabel("Topic ID")
        plt.ylabel("Komunitas Leiden")

        plt.tight_layout()

        plt.savefig(
            dirs["grafik"] /
            f"heatmap_komunitas_topik_{quarter}.png",
            dpi=150,
        )

        plt.close()

    print(
        f"  seluruh grafik tersimpan di: {dirs['grafik']}"
    )


# ============================================================
# 15. menjalankan seluruh tahapan
# ============================================================

def main():
    set_global_seed(CONFIG["seed"])

    base_path = Path(CONFIG["base_dir"])
    dirs = prepare_directories(base_path)

    flags = CONFIG["flags"]

    print("=" * 65)
    print("BERTopic - Analisis Enam Kuartal")
    print("=" * 65)

    # muat korpus
    df = load_corpus(base_path)

    print(
        f"\njumlah dokumen yang digunakan: {len(df)}"
    )

    # inspeksi input
    if flags["RUN_INSPECTION"]:
        inspect_corpus(
            df,
            base_path,
            dirs,
        )

    docs = df["text_modeling"].tolist()

    # embedding
    if flags["RUN_EMBEDDING"]:
        embeddings = get_or_compute_embeddings(
            docs,
            dirs,
        )

    else:
        fingerprint = get_corpus_fingerprint(docs)

        cache_file = (
            dirs["embeddings"] /
            f"embeddings_{fingerprint[:16]}.npy"
        )

        if not cache_file.exists():
            raise FileNotFoundError(
                "cache embedding tidak ditemukan. "
                "jalankan RUN_EMBEDDING terlebih dahulu."
            )

        embeddings = np.load(cache_file)

    # tuning optuna
    best_config_path = (
        dirs["optuna"] /
        "konfigurasi_optimal.json"
    )

    if flags["RUN_OPTUNA"]:
        best_config = run_optuna_tuning(
            docs,
            embeddings,
            dirs,
        )

    elif best_config_path.exists():
        with open(
            best_config_path,
            "r",
            encoding="utf-8",
        ) as file:
            best_config = json.load(file)

    else:
        print(
            "\n[info] konfigurasi tuning belum tersedia. "
            "menggunakan parameter default."
        )

        best_config = {
            "umap": CONFIG["default_umap"],
            "hdbscan": CONFIG["default_hdbscan"],
        }

    # model final
    if flags["RUN_FINAL_MODEL"]:
        topic_model, df_result, metrics = train_final_model(
            df,
            docs,
            embeddings,
            best_config,
            dirs,
        )

    else:
        result_path = (
            dirs["topik"] /
            "hasil_topic_assignment.csv"
        )

        if not result_path.exists():
            raise FileNotFoundError(
                "hasil topic assignment belum tersedia."
            )

        df_result = pd.read_csv(
            result_path,
            dtype=str,
            keep_default_na=False,
        )

        df_result["topic_id"] = (
            df_result["topic_id"].astype(int)
        )

        df_result["topic_raw"] = (
            df_result["topic_raw"].astype(int)
        )

        df_result["author_username_clean"] = (
            df_result["author_username"]
            .apply(normalize_username)
        )

    # integrasi komunitas
    if flags["RUN_INTEGRATION"]:
        merged, integration_summary = (
            integrate_topics_and_communities(
                df_result,
                base_path,
                dirs,
            )
        )

    else:
        integration_path = (
            dirs["integrasi"] /
            "hasil_integrasi_topik_komunitas.csv"
        )

        if not integration_path.exists():
            raise FileNotFoundError(
                "hasil integrasi belum tersedia."
            )

        merged = pd.read_csv(
            integration_path,
            dtype=str,
            keep_default_na=False,
        )

        merged["topic_id"] = (
            merged["topic_id"].astype(int)
        )

    # analisis evolusi dan visualisasi
    if flags["RUN_EVOLUTION_AND_PLOTS"]:
        (
            df_distribution,
            df_evolution,
            df_jsd,
        ) = analyze_topic_distribution(
            merged,
            dirs,
        )

        generate_plots(
            merged,
            df_distribution,
            dirs,
        )

    print("\n" + "=" * 65)
    print("seluruh tahapan topic modeling selesai")
    print(f"folder hasil: {dirs['root']}")
    print("=" * 65)


if __name__ == "__main__":
    main()
