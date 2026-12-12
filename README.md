# Analisis Co-Evolution Komunitas dan Topik pada Diskursus Artificial Intelligence di Threads

### 1. Gambaran Umum Proyek
Proyek ini menganalisis hubungan perkembangan komunitas dan perubahan topik diskusi mengenai Artificial Intelligence (AI) pada platform Threads selama enam kuartal, yaitu:
1. Q1 2025
2. Q2 2025
3. Q3 2025
4. Q4 2025
5. Q1 2026
6. Q2 2026
   
Analisis terdiri atas tiga bagian yang saling melengkapi:
- Community Evolution: membentuk dan menganalisis komunitas berdasarkan jaringan interaksi antarpengguna.
- Topic Evolution: mengidentifikasi topik unggahan dan membandingkan distribusinya antar-kuartal.
- Co-Evolution: mengintegrasikan hasil pemodelan topik dan deteksi komunitas untuk mengamati distribusi serta perubahan topik dalam komunitas yang terhubung antar-kuartal.
Unit analisis untuk pemodelan topik adalah unggahan (posts). Komentar dan balasan digunakan untuk membangun jaringan interaksi, bukan sebagai dokumen dalam korpus BERTopic.

### 2. Alur Penelitian
Penelitian ini dilakukan melalui tiga tahapan utama, yaitu Community Evolution, Topic Evolution, dan Co-Evolution.
<img width="7040" height="4972" alt="Arsitektur_Penelitian_Bab3" src="https://github.com/user-attachments/assets/91d3557c-8059-4eed-87a7-75fa2678ce07" />

#### A. Community Evolution
1. Preprocessing data interaksi.
2. Pembentukan Edge List dan konstruksi jaringan Directed Weighted Graph per kuartal.
3. Pengukuran Centrality (Degree, In-degree, Out-degree, In-strength, Out-strength, Betweenness, dan PageRank).
4. Deteksi komunitas menggunakan algoritma Leiden.
5. Identifikasi komunitas inti (community_size ≥ 5).
6. Identifikasi Key Opinion Leaders (KOL).
7. Analisis evolusi komunitas berdasarkan Shared Users, Jaccard Similarity, dan Overlap Ratio.

#### B. Topic Evolution
1. Persiapan dan preprocessing korpus unggahan.
2. Optimasi hiperparameter menggunakan Optuna.
3. Pemodelan topik menggunakan BERTopic.
4. Evaluasi model menggunakan Coherence Score (Cv), Topic Diversity, dan evaluasi manual.
5. Interpretasi dan pelabelan topik.
6. Analisis distribusi topik per kuartal.
7. Analisis perubahan proporsi topik antar-kuartal.

#### C. Co-Evolution
1. Integrasi hasil deteksi komunitas dan pemodelan topik.
2. Pemetaan unggahan berdasarkan identitas pengguna dan kuartal.
3. Analisis distribusi topik dalam komunitas inti.
4. Identifikasi topik dominan dalam komunitas.
5. Analisis perubahan distribusi topik pada komunitas yang terhubung antar-kuartal.
6. Analisis perubahan posisi dan peran pengguna.
7. Interpretasi hubungan evolusi komunitas dan topik dalam diskursus AI.
