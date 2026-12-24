"""
YorumBİLGE — 12 Müşteri Yorumu Otomatik Doğruluk Ölçümü ve 3 Matplotlib Grafiği.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd

from .bilge_engine import BilgeLogProbMotoru, vram_gb_olc
from .review_analyzer import DUYGU_ETIKETLER, DUYGU_ORNEK, KONU_ETIKETLER, KONU_ORNEK, grafik_ciz


def senaryolari_yukle(json_yol: str) -> List[Dict[str, str]]:
    with open(json_yol, "r", encoding="utf-8") as f:
        return json.load(f)


def testleri_calistir(
    motor: BilgeLogProbMotoru,
    senaryolar: List[Dict[str, str]],
    output_dir: str = "outputs",
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    os.makedirs(output_dir, exist_ok=True)
    satirlar = []

    for i, sc in enumerate(senaryolar, start=1):
        d_skor, d_sn = motor.logprob_siniflandir(DUYGU_ORNEK, sc["text"], DUYGU_ETIKETLER, alan_adi="Yorum")
        k_skor, k_sn = motor.logprob_siniflandir(KONU_ORNEK, sc["text"], KONU_ETIKETLER, alan_adi="Yorum")
        d_en = max(d_skor, key=d_skor.get)
        k_en = max(k_skor, key=k_skor.get)
        d_ok = d_en == sc["expected_sentiment"]
        k_ok = k_en == sc["expected_topic"]
        toplam_sn = round(d_sn + k_sn, 2)
        vram = vram_gb_olc()

        satirlar.append(
            {
                "Test ID": sc["id"],
                "Senaryo": sc["title"],
                "Yorum": sc["text"],
                "Beklenen Duygu": sc["expected_sentiment"],
                "Duygu": d_en,
                "Duygu Güven (%)": round(d_skor[d_en] * 100, 1),
                "Duygu Uyum": "Doğru" if d_ok else "Farklı",
                "Beklenen Konu": sc["expected_topic"],
                "Konu": k_en,
                "Konu Güven (%)": round(k_skor[k_en] * 100, 1),
                "Konu Uyum": "Doğru" if k_ok else "Farklı",
                "Süre (sn)": toplam_sn,
                "VRAM (GB)": vram,
            }
        )
        print(
            f"[{i}/{len(senaryolar)}] {sc['id']} | Duygu: {d_en} ({'OK' if d_ok else 'X'}) "
            f"| Konu: {k_en} ({'OK' if k_ok else 'X'}) | {toplam_sn} sn"
        )

    motor.bellek_temizle()
    df = pd.DataFrame(satirlar)
    csv_yol = os.path.join(output_dir, "yorum_bilge_test_sonuclari.csv")
    json_yol = os.path.join(output_dir, "yorum_bilge_test_sonuclari.json")
    df.to_csv(csv_yol, index=False, encoding="utf-8-sig")
    df.to_json(json_yol, orient="records", force_ascii=False, indent=2)

    grafikler = _grafikleri_uret(df, output_dir)
    ozet = {
        "toplam_test": len(df),
        "duygu_dogruluk_pct": round(100.0 * (df["Duygu Uyum"] == "Doğru").mean(), 1),
        "konu_dogruluk_pct": round(100.0 * (df["Konu Uyum"] == "Doğru").mean(), 1),
        "ort_duygu_guven_pct": round(float(df["Duygu Güven (%)"].mean()), 1),
        "ort_konu_guven_pct": round(float(df["Konu Güven (%)"].mean()), 1),
        "ort_sure_sn": round(float(df["Süre (sn)"].mean()), 2),
        "max_vram_gb": round(float(df["VRAM (GB)"].max()), 2),
        "csv_path": csv_yol,
    }
    return df, grafikler, ozet


def _grafikleri_uret(df: pd.DataFrame, output_dir: str) -> List[str]:
    plt.rcParams["figure.dpi"] = 140
    paths: List[str] = []

    fig1 = grafik_ciz(df)
    p1 = os.path.join(output_dir, "grafik_1_duygu_konu_dagilimi.png")
    fig1.savefig(p1, bbox_inches="tight", facecolor=fig1.get_facecolor())
    plt.close(fig1)
    paths.append(p1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.7))
    x = range(len(df))
    w = 0.36
    ax1.bar([i - w / 2 for i in x], df["Duygu Güven (%)"], width=w, label="Duygu Güven (%)", color="#2563EB")
    ax1.bar([i + w / 2 for i in x], df["Konu Güven (%)"], width=w, label="Konu Güven (%)", color="#1E3A5F")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(df["Test ID"], rotation=45)
    ax1.set_ylim(0, 112)
    ax1.set_ylabel("Batched Log-Olasılık Güveni (%)")
    ax1.set_title("12 Yorumda BİLGE-9B Güven Oranları", fontsize=11.2, fontweight="bold", color="#1E3A5F")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend()

    d_acc = round(100.0 * (df["Duygu Uyum"] == "Doğru").mean(), 1)
    k_acc = round(100.0 * (df["Konu Uyum"] == "Doğru").mean(), 1)
    bars = ax2.bar(["Duygu Doğruluğu\n(%)", "Konu Doğruluğu\n(%)"], [d_acc, k_acc], color=["#22C55E", "#2563EB"], width=0.45)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("Başarı Oranı (%)")
    ax2.set_title("12 Senaryo Sınıflandırma Doğruluğu", fontsize=11.2, fontweight="bold", color="#1E3A5F")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"%{b.get_height():.1f}", ha="center", fontweight="bold", fontsize=11)
    plt.tight_layout()
    p2 = os.path.join(output_dir, "grafik_2_guven_ve_dogruluk.png")
    plt.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    paths.append(p2)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    ids = df["Test ID"].tolist()
    ax1.plot(ids, df["Süre (sn)"], marker="o", linewidth=2.3, color="#2563EB")
    ax1.axhline(df["Süre (sn)"].mean(), color="#EF4444", linestyle="--", label=f"Ort: {df['Süre (sn)'].mean():.2f} sn")
    ax1.set_title("BİLGE-9B Batched Log-Prob Yanıt Süresi (sn)", fontsize=11.2, fontweight="bold", color="#1E3A5F")
    ax1.set_ylabel("Süre (saniye)")
    ax1.tick_params(axis="x", rotation=45)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend()

    ax2.plot(ids, df["VRAM (GB)"], marker="^", linewidth=2.2, color="#1E3A5F")
    ax2.axhline(15.0, color="#DC2626", linestyle=":", linewidth=1.6, label="Colab T4 Limiti (15 GB)")
    ax2.set_ylim(0, 16.5)
    ax2.set_ylabel("VRAM (GB)")
    ax2.set_title("4-bit NF4 GPU VRAM Kararlılığı", fontsize=11.2, fontweight="bold", color="#1E3A5F")
    ax2.tick_params(axis="x", rotation=45)
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend()
    plt.tight_layout()
    p3 = os.path.join(output_dir, "grafik_3_hiz_vram_profili.png")
    plt.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    paths.append(p3)

    return paths
