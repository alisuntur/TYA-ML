"""
Makine Öğrenmesi Ara Ödevi: Müşteri Ayrılma Tahmini

Amaç: Müşterinin ayrılıp ayrılmayacağını (churn) tahmin etmek;
Logistic Regression ve KNN modellerini karşılaştırmak.

Kütüphaneler: pandas, scikit-learn

Çalıştırma:
1. requirements.txt içindeki paketleri yükleyin:
   pip install -r requirements.txt
2. CSV dosyasını bu Python dosyasıyla aynı klasöre koyun.
3. python main.py komutunu çalıştırın.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# 1. Veriyi oku ve incele
dosya_yolu = Path(__file__).parent / "musteri_ayrilma_odev_verisi.csv"
df = pd.read_csv(dosya_yolu)

print("İlk 5 satır:")
print(df.head())

print("\nSatır ve sütun sayısı:", df.shape)

print("\nChurn dağılımı:")
print(df["churn"].value_counts().sort_index())

print("\nSütunlardaki eksik değer sayıları:")
print(df.isna().sum())


# 2. Basit bir öznitelik üret
# Destek talebi sayısından türetilir; churn sonucunu kullanmaz.
df["destek_talebi_var_mi"] = (
    df["destek_talebi_sayisi"] > 0
).astype(int)

# müşteri_id yalnızca kayıt numarasıdır; tahmin için kullanılmaz.
X = df.drop(columns=["churn", "musteri_id"])
y = df["churn"]


# 3. Veriyi %60 train, %20 validation, %20 test olarak böl
X_gecici, X_test, y_gecici, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

X_train, X_val, y_train, y_val = train_test_split(
    X_gecici,
    y_gecici,
    test_size=0.25,
    stratify=y_gecici,
    random_state=42,
)

print(
    f"\nKüme boyutları: train={len(X_train)}, "
    f"validation={len(X_val)}, test={len(X_test)}"
)


# 4. Ön işleme
sayisal_sutunlar = [
    "yas",
    "gelir",
    "abonelik_suresi_ay",
    "destek_talebi_sayisi",
    "destek_talebi_var_mi",
]
kategorik_sutunlar = ["sehir", "uyelik_tipi"]

sayisal_islem = Pipeline(
    steps=[
        ("eksik_doldur", SimpleImputer(strategy="median")),
        ("olcekle", StandardScaler()),
    ]
)

kategorik_islem = Pipeline(
    steps=[
        ("eksik_doldur", SimpleImputer(strategy="most_frequent")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

on_isleme = ColumnTransformer(
    transformers=[
        ("sayisal", sayisal_islem, sayisal_sutunlar),
        ("kategorik", kategorik_islem, kategorik_sutunlar),
    ]
)


# 5. İki modeli eğit ve validation sonuçlarını karşılaştır
model_tanimlari = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "KNN": KNeighborsClassifier(n_neighbors=5),
}

egitilmis_modeller = {}
validation_sonuclari = {}

print("\nValidation sonuçları:")
for model_adi, siniflandirici in model_tanimlari.items():
    # Ön işleme ve model birlikte eğitilir. Böylece doldurma ve
    # ölçekleme bilgisi yalnızca train kümesinden öğrenilir.
    model = Pipeline(
        steps=[
            ("on_isleme", on_isleme),
            ("model", siniflandirici),
        ]
    )
    model.fit(X_train, y_train)

    tahmin = model.predict(X_val)
    metrikler = {
        "accuracy": accuracy_score(y_val, tahmin),
        "precision": precision_score(y_val, tahmin, zero_division=0),
        "recall": recall_score(y_val, tahmin, zero_division=0),
        "f1": f1_score(y_val, tahmin, zero_division=0),
    }

    egitilmis_modeller[model_adi] = model
    validation_sonuclari[model_adi] = metrikler

    print(f"\n{model_adi}")
    for metrik_adi, deger in metrikler.items():
        print(f"  {metrik_adi}: {deger:.3f}")


# 6. Validation F1 değerine göre model seç
secilen_ad = max(
    validation_sonuclari,
    key=lambda ad: validation_sonuclari[ad]["f1"],
)
secilen_model = egitilmis_modeller[secilen_ad]

print(f"\nSeçilen model: {secilen_ad}")


# 7. Seçilen modeli test kümesinde bir kez değerlendir
test_tahmini = secilen_model.predict(X_test)

print("\nTest sonuçları:")
print("Confusion matrix (satırlar gerçek, sütunlar tahmin; sıra 0, 1):")
print(confusion_matrix(y_test, test_tahmini, labels=[0, 1]))
print(f"Accuracy:  {accuracy_score(y_test, test_tahmini):.3f}")
print(f"Precision: {precision_score(y_test, test_tahmini, zero_division=0):.3f}")
print(f"Recall:    {recall_score(y_test, test_tahmini, zero_division=0):.3f}")
print(f"F1-score:  {f1_score(y_test, test_tahmini, zero_division=0):.3f}")


# 8. Kısa sonuç yorumu
print("\nKısa yorum:")
print(
    f"{secilen_ad}, validation kümesinde daha yüksek F1-score "
    "elde ettiği için seçildi."
)
if secilen_ad == "Logistic Regression":
    print(
        "Olası açıklama: Verideki ilişkiler bu modelin öğrendiği "
        "genel eğilimlerle daha iyi temsil edilmiş olabilir."
    )
else:
    print(
        "Olası açıklama: Benzer özelliklere sahip müşterilerin "
        "ayrılma davranışları birbirine yakın olabilir."
    )
print(
    "Veri sentetiktir; bu sonuç gerçek müşteriler üzerindeki "
    "başarıyı göstermez."
)