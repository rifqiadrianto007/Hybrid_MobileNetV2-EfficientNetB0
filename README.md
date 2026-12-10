# Hybrid MobileNetV2-EfficientNetB0 untuk Klasifikasi Penyakit Daun Cabai
 
Kode penelitian skripsi tentang klasifikasi penyakit daun cabai berbasis deep learning, Rifqi Adrianto, Universitas Jember. Penelitian ini membandingkan MobileNetV2, EfficientNetB0, dan model hybrid yang menggabungkan fitur kedua backbone.
 
- **Dataset:** [LINK DATASET](https://drive.google.com/drive/folders/1NYJqPzWxyvZnbhereUASnUetzUDtmINk?usp=sharing)
- **Framework:** PyTorch, torchvision, Optuna
- **Lingkungan:** laptop Windows, GPU NVIDIA RTX, VS Code Notebook
 
## Dataset
 
Empat kelas daun cabai dari dua sumber (primer dan sekunder), dibagi 70:15:15 secara stratified dengan seed 42. Duplikat dan ambigu dibuang sebelum split menggunakan md5 dan pHash.
 
| Kelas | Train | Validation | Test |
|---|---|---|---|
| Leaf Curl | 257 | 55 | 55 |
| Leaf Spot | 281 | 59 | 61 |
| Yellowish | 267 | 58 | 57 |
| Healthy Leaf | 281 | 61 | 60 |
| **Total** | **1.086** | **233** | **233** |
 
Preprocessing: center crop, resize 224×224, normalisasi mean/std ImageNet. Augmentasi baseline pada data train berupa horizontal flip dan random affine (rotasi 15°, skala 0,9-1,1).
 
## Model yang dibandingkan
 
| Model | Backbone | Fine-tuning |
|---|---|---|
| MobileNetV2 | MobileNetV2 (ImageNet) | seluruh backbone dilatih |
| EfficientNetB0 | EfficientNetB0 (ImageNet) | seluruh backbone dilatih |
| Hybrid | MobileNetV2 + EfficientNetB0, fitur digabung (concat) lalu dense + dropout | dua fase: freeze, lalu unfreeze level *frozen* / *medium* / *deep* |
 
## Isi repositori
 
```
src/
  split_dataset.py      deduplikasi dan split train/validation/test
  preprocess.py         center crop dan resize ke 224×224
model.ipynb             screening grid, seed tambahan, test akhir, visualisasi
optuna_explore.ipynb    pencarian hyperparameter dengan Optuna sebagai pembanding grid
requirements.txt
```
 
## Konfigurasi training
 
| Parameter | Nilai |
|---|---|
| Optimizer | Adam, AdamW |
| Learning rate | 0,001; 0,0001; 0,00001 |
| Dropout | 0,4; 0,5 |
| Batch size | 32 |
| Epoch maksimum / patience | 50 per fase / 5 |
| Jumlah skenario | 12 MobileNetV2, 12 EfficientNetB0, 36 Hybrid |
| Seed | 42 (screening); 42, 43, 44 (finalis) |
 
Alur seleksi: semua skenario disaring pada validation set, dua skenario terbaik tiap model diuji ulang dengan tiga seed, lalu satu finalis per model dievaluasi sekali pada test set.
 
## Cara menjalankan
 
1. Unduh dataset dan simpan dengan struktur `data/raw/<primer|sekunder>/<nama kelas>/`.
2. Instal dependensi: `pip install -r requirements.txt`, ditambah `torch` dan `torchvision` sesuai versi CUDA.
3. Jalankan `python src/split_dataset.py`, lalu `python src/preprocess.py`. Hasilnya ada di `data/processed/`.
4. Buka `model.ipynb`, jalankan sel setup, lalu sel skenario satu per satu, kemudian bagian ranking, seed tambahan, dan test akhir. Hasil tersimpan di `reports/`.
5. `optuna_explore.ipynb` bersifat opsional, untuk membandingkan konfigurasi Optuna dengan grid.
 
## Ringkasan hasil (test set, rata-rata tiga seed)
 
| Model | Konfigurasi | Accuracy | F1 (macro) | AUC | Parameter | Ukuran | Latensi |
|---|---|---|---|---|---|---|---|
| MobileNetV2 | AdamW, lr 0,0001, dropout 0,4 | 0,9256 ± 0,0050 | 0,9246 ± 0,0046 | 0,9926 | 2,882 jt | 11,23 MB | 5,49 ms |
| EfficientNetB0 | AdamW, lr 0,0001, dropout 0,4 | 0,9227 ± 0,0025 | 0,9214 ± 0,0024 | 0,9899 | 4,665 jt | 18,08 MB | 8,9 ms |
| Hybrid (deep) | Adam, lr 0,0001, dropout 0,4 | 0,9313 ± 0,0000 | 0,9309 ± 0,0004 | 0,9937 | 7,544 jt | 29,31 MB | 14,4 ms |
 
Latensi diukur per citra pada GPU. Hybrid unggul tipis di AUC, tetapi F1-nya masih di bawah EfficientNetB0 dengan parameter 1,6 kali lebih banyak dan latensi hampir dua kali lipat. Rincian per kelas dan confusion matrix ada di output `model.ipynb`.
 
## Sitasi
 
> Adrianto, R. (2026). *Integrasi MobileNetV2 dan EfficientNetB0 Menggunakan Feature Fusion untuk Klasifikasi Penyakit Daun Cabai*. Skripsi, Universitas Jember.
 
## Referensi
 
- Mola, S. A. D. et al. (2026). Fusion of Efficientnet B0 and MobileNetV2 for Tomato Disease Classification.
- Rani, R.et al. (2025). VGG-EffAttnNet: Hybrid Deep Learning Model for Automated Chili Plant Disease Classification Using VGG16 and EfficientNetB0 with Attention Mechanism.
- Arda, et al. (2025). Comparative Analysis of CNN, MobileNetV2 and EfficientNetBO in Smart Farming System for Chili Leaf Disease Detection.
 
