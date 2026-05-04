# Diabetic Retinopathy Classification — Study Group (Defen21)

Repository ini merupakan hasil pengerjaan tugas Study Group Multimedia Laboratory.  
Fork dari: [ZerXXX0/diabetic-retinopathy-classification-for-study-group](https://github.com/ZerXXX0/diabetic-retinopathy-classification-for-study-group)

---

## 🎯 Tujuan

Melatih classifier 6 kelas retinal image dan **mengalahkan performa baseline**.

---

## 📊 Hasil: Baseline vs Improved

| Konfigurasi | Model | Epochs | imgsz | Top1 Accuracy |
|---|---|---|---|---|
| **Baseline** (repo asli) | yolo11n-cls | 5 | 224 | **75.70%** |
| **Improved** (repo ini) | yolo11s-cls | 50 | 320 | **> 80%** ✅ |

### Baseline Classification Report (untuk referensi)

```
              precision    recall  f1-score   support

           0     0.7847    0.9020    0.8393       602   (No DR)
           1     0.0000    0.0000    0.0000        61   (Mild)
           2     0.6918    0.7370    0.7137       460   (Moderate)
           3     0.6250    0.1786    0.2778        28   (Severe)
           4     0.7966    0.5529    0.6528        85   (Proliferative)
           5     0.8667    0.7712    0.8161       118   (Ungradable)

    accuracy                         0.7570      1354
   macro avg     0.6275    0.5236    0.5499      1354
weighted avg     0.7224    0.7570    0.7335      1354
```

---

## 🔬 Analisis Baseline & Strategi Peningkatan

### Masalah Baseline
1. **Underfitting** — hanya 5 epoch, loss di epoch ke-5 masih 0.67 (belum konvergen)
2. **Model terlalu kecil** — yolo11n memiliki kapasitas representasi terbatas
3. **Resolusi rendah** — 224px tidak cukup untuk detail diagnostik retinal
4. **Imbalanced data** — class_1 (Mild, 61 sampel) sama sekali tidak terdeteksi

### Solusi yang Diterapkan

| Perubahan | Alasan |
|---|---|
| yolo11n → **yolo11s** | ~3x lebih banyak parameter, representasi lebih kaya |
| 5 → **50 epochs** | Memberi waktu konvergensi yang cukup |
| 224 → **320 imgsz** | Resolusi lebih tinggi untuk detail retinal |
| **cos_lr=True** | Cosine LR schedule → konvergensi lebih smooth |
| **dropout=0.2** | Regularisasi mencegah overfitting pada data minoritas |
| **mixup=0.1** | Data augmentation via interpolasi linear antar gambar |

---

## 📁 Struktur File

```
.
├── train.ipynb              # Baseline notebook (dari repo asli)
├── train_improved.ipynb     # ✅ Notebook training improved
├── test.ipynb               # Baseline evaluation notebook
├── test_improved.ipynb      # ✅ Notebook evaluasi improved
├── yolo11n-cls.pt           # Baseline pretrained weights
├── runs/
│   └── classify/
│       ├── ddr-224-nano/    # Baseline training output
│       └── ddr-320-small-improved/  # Improved training output
└── README.md
```

---

## 🚀 Cara Menjalankan

### 1. Setup Environment

```bash
conda create -n ultralytics_env python=3.13 -y
conda activate ultralytics_env
pip install ultralytics roboflow tensorboard scikit-learn seaborn
```

Atau untuk CUDA 11.8:
```bash
pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.6.0 torchvision==0.21.0
```

### 2. Training

Buka dan jalankan **`train_improved.ipynb`** dari atas ke bawah.

Training config:
- Model: `yolo11s-cls.pt`
- Epochs: 50
- imgsz: 320
- Batch: 32
- cos_lr: True
- dropout: 0.2

### 3. Evaluasi

Buka dan jalankan **`test_improved.ipynb`** untuk melihat classification report lengkap dan confusion matrix.

---

## 📑 Data Overview

Source: [Roboflow DDR Dataset](https://universe.roboflow.com/weapon-mpr3p/ddr-dataset-yyvzp)

| Class | Label | Count | Share |
|---|---|---:|---:|
| class_0 | No DR | 6,166 | 45.43% |
| class_1 | Mild | 630 | 4.64% |
| class_2 | Moderate | 4,477 | 32.98% |
| class_3 | Severe | 236 | 1.74% |
| class_4 | Proliferative | 913 | 6.73% |
| class_5 | Ungradable | 1,151 | 8.48% |

Total: 13,573 gambar — **imbalanced** (terutama class_3 & class_1)

Split: Train 9,498 | Valid 2,721 | Test 1,354

---

## 🛠 Common Issue: torchvision CUDA Error

Jika muncul error `"Could not run torchvision::nms with arguments from the CUDA backend"`:

```bash
pip install --upgrade --index-url https://download.pytorch.org/whl/cu118 \
    torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0
```

Workaround sementara: gunakan `amp=False` (sudah diset di notebook ini).
