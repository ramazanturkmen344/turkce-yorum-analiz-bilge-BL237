"""
YorumBİLGE — Türkçe Müşteri Yorumu Duygu ve Konu Analiz Mantığı + Görsel Raporlama.
"""

from __future__ import annotations

import os
import tempfile
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from .bilge_engine import BilgeLogProbMotoru, vram_gb_olc

DUYGU_ETIKETLER = ["Olumlu", "Olumsuz", "Nötr"]
KONU_ETIKETLER = ["Kargo/Paketleme", "Ürün Kalitesi", "Fiyat/Performans", "Müşteri Hizmetleri", "Genel"]

DUYGU_ORNEK = """Görev: Verilen Türkçe müşteri yorumunun duygusunu belirle (Olumlu, Olumsuz veya Nötr).

Yorum: Kargo 1 günde geldi, ürün beklentimin üstünde çıktı.
Sonuç: Olumlu

Yorum: Paket yırtık geldi, ürün çalışmıyor ve iade kabul etmediler.
Sonuç: Olumsuz

Yorum: Ürün bozuk, hiç çalışmıyor.
Sonuç: Olumsuz

Yorum: Ürün bugün elime ulaştı, henüz denemedim.
Sonuç: Nötr

Yorum: Fiyatına göre malzeme kalitesi gayet iyi, tavsiye ederim.
Sonuç: Olumlu

Yorum: Sakın almayın, berbat rezalet bir ürün, param çöp oldu.
Sonuç: Olumsuz

Yorum: Kutu içeriğinde garanti belgesi ve şarj kablosu var.
Sonuç: Nötr"""

KONU_ORNEK = """Görev: Verilen Türkçe müşteri yorumunun ana konusunu belirle (Kargo/Paketleme, Ürün Kalitesi, Fiyat/Performans, Müşteri Hizmetleri veya Genel).

Yorum: Kutu ezilmişti, kargo 1 haftada zor geldi.
Sonuç: Kargo/Paketleme

Yorum: Plastik kalitesi çok sağlam, ses ve batarya performansı harika.
Sonuç: Ürün Kalitesi

Yorum: Ürün bozuk geldi, hiç çalışmıyor.
Sonuç: Ürün Kalitesi

Yorum: Bu fiyata alınabilecek en iyi cihaz, kesinlikle değiyor.
Sonuç: Fiyat/Performans

Yorum: Aradığımda kimse açmadı, iade sürecinde hiç yardımcı olmadılar.
Sonuç: Müşteri Hizmetleri

Yorum: Dün sipariş verdim, gelince tekrar yorum yapacağım.
Sonuç: Genel"""

ORNEK_TOPLU_METIN = """Paketleme var ya leş gibi olmuştu, kutu paramparça geldi.
Ses kalitesi efsane, şarjı da rahat iki gün gidiyor.
Bu fiyata bu performans gerçekten şaşırtıcı, kesinlikle tavsiye ederim.
Müşteri hizmetleri mesajlara hiç dönmüyor, rezalet.
Siparişi dün akşam verdim, elime ulaşıp denedikten sonra değerlendireceğim.
Kargo 24 saatte kapıdaydı, çok özenli paketlenmiş.
Malzemesi aşırı ucuz hissettiriyor, ilk haftada kırıldı param çöp oldu.
Bu kadar yüksek fiyatı kesinlikle hak etmiyor, yarı fiyatına daha iyileri var.
Kutu içinden Türkçe kullanım kılavuzu, garanti belgesi ve kablo çıktı.
İade talebimi aynı gün onayladılar, müşteri temsilcisi çok ilgiliydi."""


def tekli_analiz(motor: BilgeLogProbMotoru, yorum: str) -> Tuple[Dict[str, float], Dict[str, float]]:
    yorum = (yorum or "").strip()
    if not yorum:
        return {}, {}
    duygu, _ = motor.logprob_siniflandir(DUYGU_ORNEK, yorum, DUYGU_ETIKETLER, alan_adi="Yorum")
    konu, _ = motor.logprob_siniflandir(KONU_ORNEK, yorum, KONU_ETIKETLER, alan_adi="Yorum")
    motor.bellek_temizle()
    return duygu, konu


def grafik_ciz(df: pd.DataFrame):
    plt.close("all")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    fig.patch.set_facecolor("#111827")

    renkler = {"Olumlu": "#22c55e", "Olumsuz": "#ef4444", "Nötr": "#94a3b8"}

    d_sayim = df["Duygu"].value_counts().reindex(DUYGU_ETIKETLER, fill_value=0)
    ax1.set_facecolor("#111827")
    bars = ax1.bar(d_sayim.index, d_sayim.values, color=[renkler[k] for k in d_sayim.index])
    ax1.set_title("Genel Duygu Dağılımı", color="white", fontsize=12, fontweight="bold")
    ax1.tick_params(colors="white")
    for s in ["top", "right"]:
        ax1.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax1.spines[s].set_color("#475569")
    for b in bars:
        ax1.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() + 0.12,
            f"{int(b.get_height())}",
            ha="center",
            va="bottom",
            color="white",
            fontweight="bold",
        )

    capraz = pd.crosstab(df["Konu"], df["Duygu"]).reindex(columns=DUYGU_ETIKETLER, fill_value=0)
    ax2.set_facecolor("#111827")
    left = None
    for etiket in DUYGU_ETIKETLER:
        vals = capraz[etiket].values
        ax2.barh(capraz.index, vals, left=left, label=etiket, color=renkler[etiket])
        left = vals if left is None else left + vals
    ax2.set_title("Konu Bazlı Duygu Dağılımı", color="white", fontsize=12, fontweight="bold")
    ax2.tick_params(colors="white")
    for s in ["top", "right"]:
        ax2.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax2.spines[s].set_color("#475569")
    ax2.legend(facecolor="#1f2937", edgecolor="#475569", labelcolor="white")

    plt.tight_layout()
    return fig


def _csv_oku_guvenli(yol: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "utf-8", "cp1254", "latin-1"):
        try:
            return pd.read_csv(yol, encoding=enc)
        except Exception:
            continue
    return pd.read_csv(yol)


def toplu_analiz(motor: BilgeLogProbMotoru, metin_blok: str, csv_dosya) -> Tuple[str, object, pd.DataFrame, Optional[str]]:
    yorumlar: List[str] = []
    if csv_dosya is not None:
        yol = csv_dosya if isinstance(csv_dosya, str) else csv_dosya.name
        df_in = _csv_oku_guvenli(yol)
        kolon = next(
            (c for c in df_in.columns if c.lower() in ["yorum", "text", "comment", "review", "metin"]),
            df_in.columns[0],
        )
        yorumlar = df_in[kolon].dropna().astype(str).str.strip().tolist()
    elif metin_blok and metin_blok.strip():
        yorumlar = [s.strip() for s in metin_blok.strip().splitlines() if s.strip()]

    yorumlar = [y for y in yorumlar if y][:100]
    if not yorumlar:
        return "Analiz edilecek yorum girin veya CSV yükleyin.", None, pd.DataFrame(), None

    satirlar = []
    for y in yorumlar:
        d_skor, d_sn = motor.logprob_siniflandir(DUYGU_ORNEK, y, DUYGU_ETIKETLER, alan_adi="Yorum")
        k_skor, k_sn = motor.logprob_siniflandir(KONU_ORNEK, y, KONU_ETIKETLER, alan_adi="Yorum")
        d_en = max(d_skor, key=d_skor.get)
        k_en = max(k_skor, key=k_skor.get)
        satirlar.append(
            {
                "Yorum": y,
                "Duygu": d_en,
                "Duygu Güven (%)": round(d_skor[d_en] * 100, 1),
                "Konu": k_en,
                "Konu Güven (%)": round(k_skor[k_en] * 100, 1),
                "Süre (sn)": round(d_sn + k_sn, 2),
            }
        )

    motor.bellek_temizle()
    df_out = pd.DataFrame(satirlar)
    toplam = len(df_out)
    olumlu = int((df_out["Duygu"] == "Olumlu").sum())
    olumsuz = int((df_out["Duygu"] == "Olumsuz").sum())
    notr = int((df_out["Duygu"] == "Nötr").sum())
    memnuniyet = round((olumlu / max(olumlu + olumsuz, 1)) * 100, 1)

    olumsuz_df = df_out[df_out["Duygu"] == "Olumsuz"]
    en_sikayet = olumsuz_df["Konu"].value_counts().index[0] if len(olumsuz_df) > 0 else "Yok"

    ozet = (
        f"### Analiz Özeti\n"
        f"- **Toplam Yorum:** {toplam} | **GPU VRAM:** `{vram_gb_olc()} GB`\n"
        f"- **Memnuniyet Oranı (Olumlu / Olumlu+Olumsuz):** `%{memnuniyet}`\n"
        f"- **Dağılım:** {olumlu} Olumlu | {olumsuz} Olumsuz | {notr} Nötr\n"
        f"- **En Çok Şikayet Alan Konu:** `{en_sikayet}`"
    )

    fig = grafik_ciz(df_out)
    csv_yol = os.path.join(tempfile.gettempdir(), "yorum_bilge_analiz_sonuclari.csv")
    df_out.to_csv(csv_yol, index=False, encoding="utf-8-sig")
    return ozet, fig, df_out, csv_yol
