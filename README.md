# Müşteri Ayrılma Tahmini

Türkiye Yapay Zeka Akademisi Makine Öğrenmesi Ara Ödevi

Bu projede, sentetik müşteri verilerinden müşterinin ayrılıp ayrılmayacağı (`churn`) tahmin edilir. `0` müşterinin kaldığını, `1` ayrıldığını belirtir. Amaç, temel bir sınıflandırma akışını uygulamak ve iki modeli karşılaştırmaktır. Veri seti gerçek müşterilere ait değildir.

## Dosyalar

- `main.py`: Veri inceleme, ön işleme, model eğitimi ve değerlendirme kodu.
- `musteri_ayrilma_odev_verisi.csv`: 240 satırlık sentetik veri seti.
- `requirements.txt`: Gerekli Python paketleri.

## Kurulum ve çalıştırma

Python 3.11 veya 3.12 ile, dosyaların bulunduğu klasörde:

```bash
py -m pip install -r requirements.txt
py main.py
```

`py` komutu bulunmayan sistemlerde aynı komutları `python` ile çalıştırabilirsiniz. VS Code'da seçili Python yorumlayıcısının paketlerin yüklendiği yorumlayıcıyla aynı olduğundan emin olun.

## Kullanılan yöntem

Verinin ilk satırları, boyutu, hedef dağılımı ve eksik değerleri incelenir. `destek_talebi_var_mi` özelliği üretilir; `musteri_id` model girdilerinden çıkarılır. Veri, hedef sınıf oranları korunarak %60 eğitim, %20 validation ve %20 test kümelerine ayrılır.

Sayısal eksikler medyanla, kategorik eksikler en sık değerle doldurulur. Kategorik sütunlara One-Hot Encoding, sayısal sütunlara StandardScaler uygulanır. Bu işlemler eğitim verisinden öğrenilecek biçimde `Pipeline` içinde yapılır. Logistic Regression ve KNN validation F1 değerine göre karşılaştırılır; seçilen model test kümesinde değerlendirilir.

## Sonuçlar

| Model | Validation accuracy | Validation precision | Validation recall | Validation F1 |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0,521 | 0,429 | 0,286 | 0,343 |
| KNN | 0,562 | 0,500 | 0,333 | 0,400 |

Validation F1 değeri daha yüksek olan **KNN** seçildi. Test kümesindeki sonuçlar:

| Accuracy | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: |
| 0,521 | 0,444 | 0,381 | 0,410 |

Test confusion matrix'i (satırlar gerçek, sütunlar tahmin; sıra `0`, `1`):

```text
[[17 10]
 [13  8]]
```

KNN, validation kümesinde daha yüksek F1 verdi; ancak testte ayrılan 21 müşterinin yalnızca 8'ini doğru belirledi. Dolayısıyla ayrılan müşterileri yakalama başarısı sınırlıdır. Bu çalışma sentetik veriyle yapıldığından metrikler gerçek müşteri verilerindeki başarıyı göstermez.
