# UAS Machine Learning – Clustering, PCA, dan Reinforcement Learning

## Identitas Mahasiswa
- **Nama:** NURHAYATI
- **NIM:** 241011401992
- **Kelas:** [Isi Kelas Anda]
- **Mata Kuliah:** Machine Learning (Ujian Akhir Semester)
- **Random State:** `92`

---

## Deskripsi Proyek
Repositori ini berisi implementasi algoritma *Machine Learning* dari nol (*from scratch*) menggunakan **NumPy**, **Pandas**, dan **Matplotlib** (tanpa library ML siap pakai pada bagian utama), serta perbandingan validasinya terhadap **scikit-learn** pada bagian bonus.

### Struktur Repositori
```text
uas-machine-learning-241011401992/
├── README.md              # Dokumentasi identitas dan ringkasan hasil analisis
├── tugas_UAS.ipynb        # Jupyter Notebook lengkap beserta kode, grafik, dan output
├── Kopi_Data.csv          # Dataset segmentasi pelanggan kedai kopi (120 data, 2 fitur)
├── Smartphone_Data.csv    # Dataset spesifikasi smartphone (120 data, 7 fitur)
└── Maze_Map.csv           # Peta labirin 7x9 untuk simulasi Q-Learning
```

---

## Ringkasan Hasil Analisis

### 1. Bagian A – Segmentasi Pelanggan Kedai Kopi (`KMeans` dari Nol)
- **Dataset:** `Kopi_Data.csv` (120 pelanggan, fitur: `Kunjungan` dan `Belanja`, distandardisasi dengan `StandardScaler`).
- **Jumlah Cluster Terpilih ($K$):** **`K = 4`**
- **Metrik Evaluasi ($K = 4$):**
  - **Inertia:** `23.6910`
  - **Silhouette Score:** `0.6325` *(tertinggi dibandingkan $K = 2, 3, 5, 6$)*
- **Profil 4 Segmen Pelanggan:**
  | Cluster | Jumlah Pelanggan | Rata-rata Kunjungan | Rata-rata Belanja | Karakteristik Segmen |
  | :---: | :---: | :---: | :---: | :--- |
  | **0** | 31 | 13.87 | 75.81 | Pelanggan Reguler Menengah |
  | **1** | 35 | 21.80 | 27.91 | *Frequent Low-Spender* (Sering datang, belanja hemat) |
  | **2** | 24 | 10.33 | 121.79 | *High-Value Spender* (Belanja sangat tinggi) |
  | **3** | 30 | 4.47 | 47.37 | Pelanggan Pasif / Jarang Berkunjung |

---

### 2. Bagian B – Reduksi Dimensi (`PCA`) & Clustering Smartphone
- **Dataset:** `Smartphone_Data.csv` (120 unit, 7 fitur: `Harga`, `RAM`, `Storage`, `Kamera`, `Baterai`, `Berat`, `Layar`).
- **Hasil PCA (2 Komponen Utama):**
  - **Explained Variance Ratio PC1:** `44.52%` (mewakili dimensi performa & harga: *Harga, RAM, Storage, Kamera*)
  - **Explained Variance Ratio PC2:** `34.43%` (mewakili dimensi daya & ukuran fisik: *Berat, Baterai, Layar*)
  - **Total Explained Variance (PC1 + PC2):** **`78.95%`**
- **Clustering pada Ruang PCA ($K = 4$):**
  - **Inertia:** `57.9872`
  - **Silhouette Score:** `0.7114` *(tertinggi dibandingkan $K = 2, 3, 5, 6$)*
- **Profil 4 Segmen Smartphone:**
  - **Cluster 0 (30 unit):** *Gaming / Big-Battery Mid-High* (Baterai ~6.228 mAh, Layar 6.79", RAM 14 GB)
  - **Cluster 1 (30 unit):** *Entry-Level / Budget* (Harga ~1.56 jt, RAM 3 GB, Storage ~46 GB)
  - **Cluster 2 (29 unit):** *Flagship / Kamera Premium* (Harga ~14.51 jt, Kamera ~128 MP, RAM 14.5 GB)
  - **Cluster 3 (31 unit):** *Mid-Range Compact / Ringan* (Harga ~4.94 jt, Berat ~178 g, Kamera ~86 MP)

---

### 3. Bagian C – Navigasi Labirin dengan Reinforcement Learning (`Q-Learning`)
- **Environment (`GridWorld`):** Peta labirin ukuran `7 x 9` (`Maze_Map.csv`) dari `S (0, 0)` menuju `G (6, 0)` dengan rintangan tembok (`W`), 4 lubang jebakan (`H`, reward `-20`, terminal), dan sel lumpur (`M` di `(3, 1)`, reward `-10`, episode berlanjut).
- **Perbandingan Performa (*Random Agent* vs *Q-Learning*):**
  - **Random Agent (1.000 episode):** Hanya `4.4%` mencapai `G` (`93.7%` jatuh ke lubang), rata-rata reward `-55.00`.
  - **Q-Learning (`alpha=0.1`, `gamma=0.9`, `epsilon_decay=0.99`, 500 episode):** Rata-rata reward meningkat dari `-43.00` (50 episode awal) menjadi **`+10.04`** (50 episode terakhir), dengan tingkat keberhasilan mencapai `100%` pada rentang episode `451–500`.
- **Jalur Optimal yang Dipelajari (`agent.play()`):**
  - **Rute:** `(0, 0) -> (1, 0) -> (2, 0) -> (2, 1) -> (2, 2) -> (3, 2) -> (4, 2) -> (4, 1) -> (4, 0) -> (5, 0) -> (6, 0)`
  - **Jumlah Langkah:** **`10 langkah`** (memutar menghindari lumpur di `(3, 1)`)
  - **Total Reward:** **`+11`**
- **Eksperimen Desain Reward & Hyperparameter:**
  - Titik impas (*break-even*) reward lumpur berada pada **`-3`** (total reward `+11` untuk kedua jalur); jika penalti lumpur lebih ringan (`-1` atau `-2`) agent menerobos lumpur (`8 langkah`), sedangkan jika lebih berat (`-5` atau `-10`) agent memutar (`10 langkah`).
  - Konfigurasi terbaik diperoleh pada **`alpha = 0.1`** dan **`epsilon_decay = 0.99`**.

---

### 4. Bonus – Perbandingan dengan `scikit-learn`
- **Bagian A (`K = 4`):** Nilai *Inertia* (`23.691007`) dan *Silhouette Score* (`0.632517`) **identik 100%** antara implementasi manual dan `scikit-learn`.
- **Bagian B (`PCA` + `K = 4`):** *Explained Variance Ratio* (`78.95%`) dan magnitudo *loading* PCA identik 100% (hanya berbeda arah tanda `+/-` akibat konvensi *SVD sign flip*), sementara pembagian cluster mencapai kesesuaian `98.33%` (118 dari 120 data sama).