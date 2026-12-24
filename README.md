<div align="center">

# 💬 YorumBİLGE

**Türkçe E-Ticaret Yorumları İçin BİLGE-9B Tabanlı Hızlı Duygu & Konu Analiz Platformu**

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Model](https://img.shields.io/badge/T%C3%9CB%C4%B0TAK%20B%C4%B0LGEM-Bilge--9B--base-F59E0B?style=for-the-badge)
![Quantization](https://img.shields.io/badge/4--bit%20NF4-5.98%20GB%20VRAM-10B981?style=for-the-badge)
![Interface](https://img.shields.io/badge/Gradio-Canl%C4%B1%20Web%20Paneli-FF7C00?style=for-the-badge)
![License](https://img.shields.io/badge/Built%20with%20Bilge-Community%201.0-6366F1?style=for-the-badge)

*BL237 Yapay Zeka Uygulamaları Final Projesi • Çukurova Üniversitesi Kozan MYO • Ramazan Türkmen (`2025688605`)*

</div>

---

## 🎯 Neden YorumBİLGE?

Çevrim içi mağazalara gelen yüzlerce Türkçe müşteri yorumunu tek tek inceleyip memnuniyet oranını ve şikâyet kaynaklarını çıkarmak ciddi zaman alır. Genel amaçlı üretken dil modelleriyle token-token yanıt üretmek ise hem yavaştır (~30–40 sn/yorum) hem de çıktı formatını bozabilir.

**YorumBİLGE**, TÜBİTAK BİLGEM'in 9 milyar parametreli **`BILGEM-AI/Bilge-9B-base`** modelini metin üretmek yerine **Toplu-Geçişli (Batched) Log-Olasılık Sınıflandırma** yaklaşımıyla kullanır:

- ⚡ **Tek GPU İleri Geçişiyle Yüksek Hız:** Aday etiketlerin tamamı tek `batch` içinde puanlanır; Tesla T4 GPU'da yorum başına ortalama **`2.09 sn`**.
- 🎯 **Sıfır Halüsinasyon & Kalibre Güven:** Yalnızca tanımlı sınıflar için uzunluk-normalize FP32 `log_softmax` olasılıkları üretilir; kısa, günlük veya argo Türkçe ifadelerde dahi kararlı çalışır.
- 📊 **Tekli + Toplu CSV Raporlama:** 100 yoruma kadar satır satır ya da CSV yükleyip memnuniyet yüzdesi, en çok şikâyet alan birim, koyu tema 2'li grafik ve indirilebilir CSV tablosu üretir.
- 🔒 **Yerel GPU Gizliliği:** Müşteri yorumları haricî ticari API'lere gönderilmeden doğrudan açık ağırlıklı BİLGE-9B üzerinde işlenir; `HF_TOKEN` kaynak kodda yer almaz.

---

## 🧩 Çalışma Mimarisi

![YorumBİLGE Sistem Mimarisi](docs/mimari.png)

### Depo Yerleşimi

| Yol | Açıklama |
|---|---|
| `YorumBILGE_Colab.ipynb` | Ücretsiz Google Colab T4 üzerinde baştan sona çalışan ana defter |
| `src/bilge_engine.py` | `HF_TOKEN` güvenli girişi, 4-bit NF4 yükleyici ve Batched Log-Prob motoru |
| `src/review_analyzer.py` | Duygu (3 sınıf) & Konu (5 sınıf) Few-Shot şablonları, CSV okuyucu ve koyu tema grafik |
| `src/test_runner.py` | 12 senaryoluk otomatik doğruluk ölçümü, CSV/JSON kaydı ve 3 analiz grafiği |
| `src/web_app.py` | 2 sekmeli (`Tekli Analiz` / `Toplu Analiz ve Raporlama`) Gradio arayüzü |
| `data/test_scenarios.json` | 5 e-ticaret kategorisinden 12 etiketli Türkçe test yorumu |
| `screenshots/` | Canlı Gradio uygulama görüntüleri ve T4 GPU test grafikleri |

---

## 🚀 Google Colab'de Hızlı Başlatma

```bash
# 1) Colab Çalışma Zamanı: T4 GPU (15 GB VRAM)
# 2) Hugging Face lisans onayı: https://huggingface.co/BILGEM-AI/Bilge-9B-base
# 3) Colab Secrets (Anahtar) kısmına HF_TOKEN ekleyin
# 4) YorumBILGE_Colab.ipynb dosyasını açıp [A] -> [H] bölümlerini sırayla çalıştırın
```

<details>
<summary><b>📦 Kullanılan Paket Sürümleri (Colab Çakışmasız)</b></summary>

```text
transformers>=5.5,<5.25
huggingface-hub>=1.31,<2.0
bitsandbytes>=0.45
accelerate>=1.0
gradio>=5.0
pandas>=2.2,<2.4
matplotlib>=3.8
```

</details>

---

## 📈 Canlı Tesla T4 Benchmark Sonuçları (12 Senaryo)

| Metrik | Ölçülen Gerçek Değer |
|---|---|
| **Duygu Sınıflandırma Doğruluğu** | **`11 / 12` (%91.7)** *(Ort. Güven: %93.8)* |
| **Konu Tespiti Doğruluğu** | **`11 / 12` (%91.7)** *(Ort. Güven: %77.6)* |
| **Ortalama Yanıt Süresi** | **`2.09 sn / yorum`** *(12 test toplam ~25 sn)* |
| **GPU Bellek Kullanımı (4-bit NF4)** | **Sabit `5.98 GB` VRAM** *(15 GB T4 sınırı altında)* |

<details>
<summary><b>📋 12 Senaryonun Ayrıntılı Test Tablosunu Aç</b></summary>

| ID | Senaryo | Beklenen Duygu | BİLGE Duygu | Beklenen Konu | BİLGE Konu | Süre |
|---|---|---|---|---|---|---:|
| `Y01` | Hasarlı Kutu & Kötü Paketleme | Olumsuz | **Olumsuz** (%95.2) | Kargo/Paketleme | **Kargo/Paketleme** (%88.2) | 2.0 sn |
| `Y02` | Yüksek Ses ve Batarya Memnuniyeti | Olumlu | **Olumlu** (%98.1) | Ürün Kalitesi | **Ürün Kalitesi** (%89.1) | 2.03 sn |
| `Y03` | Üstün Fiyat-Performans Övgüsü | Olumlu | **Olumlu** (%98.0) | Fiyat/Performans | **Fiyat/Performans** (%67.5) | 2.04 sn |
| `Y04` | Ulaşılamayan Müşteri Hizmetleri | Olumsuz | **Olumsuz** (%98.9) | Müşteri Hizmetleri | **Müşteri Hizmetleri** (%91.2) | 2.06 sn |
| `Y05` | Henüz Denenmemiş Sipariş (Nötr) | Nötr | **Nötr** (%100.0) | Genel | **Genel** (%77.7) | 2.08 sn |
| `Y06` | Hızlı ve Özenli Kargo Teslimatı | Olumlu | **Olumlu** (%92.2) | Kargo/Paketleme | **Kargo/Paketleme** (%88.9) | 2.09 sn |
| `Y07` | Dayanıksız Malzeme Şikâyeti | Olumsuz | **Olumsuz** (%98.1) | Ürün Kalitesi | **Ürün Kalitesi** (%59.3) | 2.09 sn |
| `Y08` | Kutu İçeriği Bilgilendirme (Nötr) | Nötr | **Olumlu** (%58.2) | Genel | **Kargo/Paketleme** (%55.4) | 2.11 sn |
| `Y09` | Hızlı ve İlgili İade Desteği | Olumlu | **Olumlu** (%95.0) | Müşteri Hizmetleri | **Müşteri Hizmetleri** (%89.4) | 2.14 sn |
| `Y10` | Aşırı Pahalı Fiyat Eleştirisi | Olumsuz | **Olumsuz** (%96.8) | Fiyat/Performans | **Fiyat/Performans** (%77.8) | 2.16 sn |
| `Y11` | Geciken Kargo Şikâyeti | Olumsuz | **Olumsuz** (%95.2) | Kargo/Paketleme | **Kargo/Paketleme** (%88.7) | 2.17 sn |
| `Y12` | Kullanım Öncesi Tarafsız Not (Nötr) | Nötr | **Nötr** (%100.0) | Genel | **Genel** (%58.4) | 2.16 sn |

</details>

---

## 🖥️ Canlı Uygulama Vitrini ve Grafikler

<table>
  <tr>
    <td align="center" width="50%">
      <img src="screenshots/tekli_yorum_analizi.png" alt="Tekli Yorum Analizi" /><br/>
      <sub><b>Tekli Analiz:</b> Canlı duygu (%97 Olumlu) ve 5 kategorili olasılık dağılımı</sub>
    </td>
    <td align="center" width="50%">
      <img src="screenshots/toplu_yorum_girisi.png" alt="Toplu Yorum Girişi" /><br/>
      <sub><b>Toplu Analiz:</b> Satır satır yorum girişi veya CSV dosya yükleme ekranı</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="screenshots/toplu_grafik_ozeti.png" alt="Toplu Grafik ve Özet" /><br/>
      <sub><b>Görsel Rapor:</b> Memnuniyet oranı özeti ve koyu tema 2'li dağılım grafiği</sub>
    </td>
    <td align="center" width="50%">
      <img src="screenshots/toplu_sonuc_tablosu.png" alt="Toplu Sonuç Tablosu ve CSV" /><br/>
      <sub><b>Sonuç Tablosu:</b> Yorum bazlı güven skorları, süre ve tek tıkla CSV indirme</sub>
    </td>
  </tr>
</table>

### Otomatik 12 Senaryo Performans Grafikleri

![Duygu ve Konu Dağılımı](screenshots/grafik_1_duygu_konu_dagilimi.png)

<table>
  <tr>
    <td align="center" width="50%">
      <img src="screenshots/grafik_2_guven_ve_dogruluk.png" alt="Güven ve Doğruluk" /><br/>
      <sub><b>Güven & Doğruluk:</b> %91.7 Duygu ve %91.7 Konu başarısı</sub>
    </td>
    <td align="center" width="50%">
      <img src="screenshots/grafik_3_hiz_vram_profili.png" alt="Hız ve VRAM Profili" /><br/>
      <sub><b>Hız & Bellek:</b> Ort. 2.09 sn/yorum ve sabit 5.98 GB VRAM</sub>
    </td>
  </tr>
</table>

---

## ⚖️ Lisans ve Atıf

Bu yazılım **TÜBİTAK BİLGEM** tarafından geliştirilen **`BILGEM-AI/Bilge-9B-base`** modelini kullanmaktadır.  
**Built with Bilge** — *TÜBİTAK Bilge Community License 1.0*
