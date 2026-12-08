# HYBRID-RESTNET-50
HYBRID RESTNET 50 VIT SKIN ANALYSIS AND RECOMMENDATION
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# 1. Persiapan Evaluasi
# Mengubah model ke mode evaluasi (mematikan fitur seperti Dropout agar prediksi konsisten)
model.eval()

all_preds = []
all_labels = []

print("Memulai evaluasi model untuk menghasilkan metrik klasifikasi...")

# 2. Proses Prediksi Keseluruhan
# torch.no_grad() digunakan untuk mematikan komputasi gradien, menghemat RAM, dan mempercepat proses
with torch.no_grad():
    # Catatan: Saat dataset Anda sudah besar, ganti 'train_dataloader' dengan 'test_dataloader'
    for inputs, labels in train_dataloader:
        inputs, labels = inputs.to(device), labels.to(device)

        # Prediksi model
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)

        # Menyimpan hasil prediksi dan label sebenarnya ke dalam list
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# 3. Menampilkan Classification Report (Precision, Recall, F1-Score)
print("\n" + "="*50)
print("LAPORAN KLASIFIKASI (CLASSIFICATION REPORT)")
print("="*50)
# classification_report otomatis menghitung Precision, Recall, dan F1-Score untuk setiap kelas
report = classification_report(all_labels, all_preds, zero_division=0)
print(report)

# 4. Membuat Visualisasi Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)

# Mengatur ukuran kanvas grafik
plt.figure(figsize=(10, 8))

# Menggambar heatmap dengan Seaborn
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=list(unique_labels),
            yticklabels=list(unique_labels))

plt.title('Confusion Matrix - Hybrid ResNet-ViT', fontsize=15, fontweight='bold', pad=15)
plt.xlabel('Prediksi Model (Predicted Label)', fontsize=12, fontweight='bold')
plt.ylabel('Label Sebenarnya (True Label)', fontsize=12, fontweight='bold')

# Menampilkan grafik
plt.tight_layout()
plt.show()
