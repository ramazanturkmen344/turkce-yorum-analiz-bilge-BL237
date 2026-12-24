"""
YorumBİLGE — Ultra Sade 2 Sekmeli Gradio Canlı Arayüzü (BİLGE-9B Batched Log-Prob).
"""

from __future__ import annotations

import gradio as gr

from .bilge_engine import BilgeLogProbMotoru
from .review_analyzer import ORNEK_TOPLU_METIN, tekli_analiz, toplu_analiz

BANNER_CSS = """
.yorum-banner {
    background: linear-gradient(135deg, #1E3A5F 0%, #2563EB 100%);
    color: white;
    padding: 18px 22px;
    border-radius: 12px;
    margin-bottom: 12px;
}
.yorum-banner h1 { margin: 0 0 4px 0; font-size: 1.55rem; color: #FFFFFF !important; }
.yorum-banner p { margin: 0; font-size: 0.93rem; color: #DBEAFE !important; }
"""


def arayuz_olustur(motor: BilgeLogProbMotoru) -> gr.Blocks:
    gr.close_all()
    with gr.Blocks(title="YorumBİLGE — BİLGE-9B Türkçe Yorum Analiz Platformu") as demo:
        gr.HTML(
            """
            <meta name="google" content="notranslate">
            <div class="yorum-banner notranslate" translate="no">
                <h1>YorumBİLGE — BİLGE-9B Türkçe Müşteri Yorumu & Duygu Analiz Platformu</h1>
                <p>TÜBİTAK BİLGEM <b>BILGEM-AI/Bilge-9B-base</b> (4-bit NF4 + Batched Log-Olasılık) ile yüksek doğruluklu tekli ve toplu yorum analizi. | <i>Built with Bilge</i></p>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Tekli Analiz"):
                giris = gr.Textbox(lines=3, placeholder="Bir ürün veya müşteri yorumu yazın...", label="Yorum")
                btn_tek = gr.Button("Analiz Et", variant="primary")
                with gr.Row():
                    cikti_duygu = gr.Label(num_top_classes=3, label="Duygu Analizi")
                    cikti_konu = gr.Label(num_top_classes=5, label="Konu / Kategori Tespiti")
                gr.Examples(
                    examples=[
                        ["Ürün çalışmıyor."],
                        ["Paketleme leş gibi olmuştu, kutu ezik geldi."],
                        ["Ses kalitesi efsane, bu fiyata kesinlikle değer."],
                        ["Müşteri hizmetlerine 3 gündür ulaşamıyorum."],
                        ["Siparişi dün akşam verdim, elime ulaşıp denedikten sonra değerlendireceğim."],
                    ],
                    inputs=giris,
                )
                btn_tek.click(fn=lambda y: tekli_analiz(motor, y), inputs=giris, outputs=[cikti_duygu, cikti_konu])

            with gr.Tab("Toplu Analiz ve Raporlama"):
                metin_giris = gr.Textbox(lines=6, placeholder="Her satıra bir yorum yazın...", label="Toplu Yorum (Satır Satır)")
                csv_giris = gr.File(file_types=[".csv"], label="veya CSV Dosyası Yükle (yorum/text sütunu)")
                with gr.Row():
                    btn_ornek = gr.Button("Örnek 10 Yorum Yükle")
                    btn_toplu = gr.Button("Toplu Analiz Başlat", variant="primary")
                ozet_cikti = gr.Markdown()
                grafik_cikti = gr.Plot(label="Görsel Rapor")
                tablo_cikti = gr.Dataframe(label="Detaylı Sonuç Tablosu", wrap=True)
                dosya_cikti = gr.File(label="Sonuçları CSV Olarak İndir")

                btn_ornek.click(fn=lambda: ORNEK_TOPLU_METIN, outputs=metin_giris)
                btn_toplu.click(
                    fn=lambda m, c: toplu_analiz(motor, m, c),
                    inputs=[metin_giris, csv_giris],
                    outputs=[ozet_cikti, grafik_cikti, tablo_cikti, dosya_cikti],
                )
    return demo


def arayuzu_baslat(demo: gr.Blocks, share: bool = True) -> None:
    try:
        theme = gr.themes.Soft(primary_hue="blue", secondary_hue="slate")
    except Exception:
        theme = gr.themes.Soft()
    notranslate_head = '<meta name="google" content="notranslate"><script>document.documentElement.lang="tr";document.documentElement.setAttribute("translate","no");</script>'
    try:
        demo.launch(share=share, debug=False, theme=theme, css=BANNER_CSS, head=notranslate_head)
    except TypeError:
        demo.launch(share=share, debug=False)
