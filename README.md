# BİL301S — 2D İkili Görüntülerden Parametrik Eğrilerle 3D Nesne Modellemesi

İki boyutlu ikili (`.png` / `.bmp`) görüntülerden otomatik sınır çıkarma, adaptif kübik Bézier eğrisi uydurma, 3D yüzey üretimi (`Revolution`, `Extrusion`, `Revolution + Sweep`), stüdyo ışıklandırmalı görselleştirme, IoU değerlendirmesi ve PDF raporlamayı kapsayan Python uygulaması.

## Özellikler

- **Görüntü İşleme**: PNG/BMP doğrulama, alfa birleştirme, 16-bit destekli ikili maske çıkarımı ve hiyerarşik dış/iç kontur tespiti.
- **Parametrik Eğri Uydurma**: En küçük kareler yöntemiyle adaptif kübik Bézier segmentasyonu ve kontrol noktası hesaplama.
- **3D Modelleme**:
  - **Revolution**: Yatay simetrisi yüksek ve tek kesitli nesneler için döndürme yüzeyi.
  - **Extrusion**: Ayrık parçalı veya delikli nesneler için mesafe dönüşümlü kabartmalı (`sculpted`) derinlik kazandırma.
  - **Revolution + Sweep**: Yan kulplu kap benzeri nesneler için içi boş gövde ve eğri boyunca taşınmış kulp birleşimi.
- **Görselleştirme ve Raporlama**: Phong/Blinn-Phong benzeri stüdyo ışıklandırması, malzeme ön ayarları, ortografik izdüşüm/IoU hesabı, `.obj` dışa aktarma ve Türkçe font destekli PDF raporu (`Sonuç.pdf`).
- **Etkileşimli Arayüz**: Tkinter + Matplotlib tabanlı 3D görüntüleyici.

## Proje Yapısı

```text
.
├── config.py             # Dizin ayarları, malzeme tanımları ve font/dosya yardımcıları
├── image_processing.py   # Görüntü yükleme, biçim tespiti ve kontur çıkarımı
├── bezier_fitting.py     # Adaptif kübik Bézier eğrisi uydurma
├── geometry_utils.py     # 2D/3D geometri ve mesh temizleme yardımcıları
├── mesh_builder.py       # Yöntem seçimi ve 3D mesh üretim algoritmaları
├── renderer.py           # Stüdyo ışıklandırma, 2D/3D çizimler ve IoU analizi
├── pipeline.py           # Tek görüntü için uçtan uca işleme akışı
├── reporting.py          # Toplu işleme ve PDF rapor oluşturma
├── gui.py                # Tkinter etkileşimli 3D arayüzü
├── main.py               # Uygulama giriş noktası (--rapor / --arayuz)
├── requirements.txt      # Python bağımlılıkları
└── input_images/         # Girdi olarak kullanılacak .png / .bmp dosyaları
```

## Kurulum

```bash
pip install -r requirements.txt
```

## Kullanım

```bash
# Hem toplu rapor üret hem arayüzü aç (input_images doluysa)
python main.py

# Sadece PDF raporu ve .obj çıktılarını üret
python main.py --rapor

# Sadece etkileşimli 3D arayüzü aç
python main.py --arayuz
```
