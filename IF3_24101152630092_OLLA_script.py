import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score


#lakukan proses pengambilan data dari file CSV
df_diabetes = pd.read_csv('diabetes.csv')
df_diabetes = df_diabetes.dropna() 
print("Data Berhasil Diambil")
print(f"Ukuran Dataset: {df_diabetes.shape}")
print(df_diabetes.head())

#lakukan proses mengubah data menjadi numpy array
dataset_np = df_diabetes.to_numpy()
print("\n Data setelah diubah ke numpy array")
print(dataset_np)

#lakkn  proses pemisahan antara data input (X) dan target (y)

X = dataset_np[:, 0:4] 
y = dataset_np[:, 8] 

print("\n4. HASIL INPUT DAN TARGET")
print("-" * 35)

print("DATA INPUT (Fitur biner):")
print(X[:3]) 

print("\nDATA TARGET (Muncul Semua):")

import sys
np.set_printoptions(threshold=sys.maxsize) 

print(y) 
print("-" * 35)

#lakukan proses splitting data dengan berbagai porsi untuk data testing
print("\n Memulai Proses Splitting & Pengujian Akurasi")
print("=" * 50)

porsi_uji = [0.15, 0.20, 0.25, 0.30]

for porsi in porsi_uji:
    # bgi data latihan dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X, 
        y, 
        test_size=porsi, 
        random_state=42
    )

    #ko inisial mmdl svm dg kernel linear
    clf = svm.SVC(kernel='linear')
    
    #trning model
    clf.fit(X_train, y_train)
    
    # prediksi hsl
    y_pred = clf.predict(X_test)
    #itung skor akurasi
    persen_akurasi = accuracy_score(y_test, y_pred) * 100

    print(f"Uji Coba Splitting: {int(porsi*100)}%")
    print(f"Data Training: {len(X_train)} | Data Testing: {len(X_test)}")
    print(f"Hasil Akurasi: {persen_akurasi:.2f}%")
    print("-" * 50)