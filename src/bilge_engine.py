"""
YorumBİLGE — BILGEM-AI/Bilge-9B-base (4-bit NF4) yükleyici ve
Toplu-Geçişli (Batched) Log-Olasılık sınıflandırma motoru.

Tek bir GPU ileri geçişinde tüm aday etiketlerin uzunluk-normalize log-olasılığını
hesaplayarak 9B modeli ~0.5 sn/yorum hızına çıkarır ve argo/kısa yorumlarda dahi
yüksek Türkçe anlama doğruluğu sunar.

Built with Bilge (TÜBİTAK BİLGEM - Bilge Community License 1.0).
"""

from __future__ import annotations

import gc
import os
import time
from getpass import getpass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from huggingface_hub import login
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

BILGE_MODEL_ID = "BILGEM-AI/Bilge-9B-base"


def hf_giris_yap(token: Optional[str] = None) -> str:
    """HF_TOKEN bilgisini Colab Secrets, ortam değişkeni veya gizli getpass ile okur."""
    secret = token
    if not secret:
        try:
            from google.colab import userdata  # type: ignore

            secret = userdata.get("HF_TOKEN")
        except Exception:
            secret = None
    if not secret:
        secret = os.environ.get("HF_TOKEN")
    if not secret:
        secret = getpass("Hugging Face Access Token (HF_TOKEN) girin: ").strip()
    if not secret:
        raise ValueError("HF_TOKEN olmadan BILGEM-AI/Bilge-9B-base indirilemez.")
    login(token=secret, add_to_git_credential=False)
    return "Hugging Face bağlantısı başarıyla kuruldu."


def vram_gb_olc() -> float:
    if torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / (1024**3), 2)
    return 0.0


class BilgeLogProbMotoru:
    """BILGEM-AI/Bilge-9B-base modelini 4-bit NF4 ile yükler ve Batched Log-Prob ile sınıflandırır."""

    def __init__(self, model_id: str = BILGE_MODEL_ID):
        self.model_id = model_id
        self.tokenizer = None
        self.model = None

    def yukle(self) -> Dict[str, object]:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU aktif değil! Colab menüsünden Çalışma zamanı -> T4 GPU seçin.")

        t0 = time.perf_counter()
        major, _ = torch.cuda.get_device_capability(0)
        compute_dtype = torch.bfloat16 if major >= 8 else torch.float16

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        self.model.eval()
        return {
            "model_id": self.model_id,
            "gpu": torch.cuda.get_device_name(0),
            "quantization": "4-bit NF4 + Double Quant",
            "compute_dtype": str(compute_dtype).replace("torch.", ""),
            "load_sec": round(time.perf_counter() - t0, 2),
            "vram_gb": vram_gb_olc(),
        }

    def logprob_siniflandir(
        self,
        ornek_metin: str,
        metin: str,
        etiketler: List[str],
        alan_adi: str = "Yorum",
    ) -> Tuple[Dict[str, float], float]:
        """Tüm aday etiketleri TEK toplu (batched) GPU geçişinde puanlayıp softmax olasılığı üretir."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model yüklü değil. Önce motor.yukle() çağırın.")

        t0 = time.perf_counter()
        prompt = f"{ornek_metin}\n\n{alan_adi}: {metin}\nSonuç:"
        p_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        p_len = len(p_ids)

        seq_list: List[List[int]] = []
        target_lens: List[int] = []
        for etiket in etiketler:
            full_ids = self.tokenizer.encode(f"{prompt} {etiket}", add_special_tokens=True)
            hedef_ids = full_ids[p_len:]
            if not hedef_ids:
                hedef_ids = self.tokenizer.encode(f" {etiket}", add_special_tokens=False)
                full_ids = p_ids + hedef_ids
            seq_list.append(full_ids)
            target_lens.append(len(hedef_ids))

        max_len = max(len(s) for s in seq_list)
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id
        batch_ids = [s + [pad_id] * (max_len - len(s)) for s in seq_list]
        batch_mask = [[1] * len(s) + [0] * (max_len - len(s)) for s in seq_list]

        inp = torch.tensor(batch_ids, dtype=torch.long, device=self.model.device)
        attn = torch.tensor(batch_mask, dtype=torch.long, device=self.model.device)
        with torch.inference_mode():
            logits = self.model(input_ids=inp, attention_mask=attn).logits

        log_skorlar: List[float] = []
        for b, (full_ids, t_len) in enumerate(zip(seq_list, target_lens)):
            hedef_ids = full_ids[p_len:]
            step_logits = logits[b, p_len - 1 : p_len + t_len - 1].float()
            log_p = F.log_softmax(step_logits, dim=-1)
            skor = sum(log_p[i, tok_id].item() for i, tok_id in enumerate(hedef_ids)) / max(t_len, 1)
            log_skorlar.append(skor)

        del inp, attn, logits
        olasiliklar = F.softmax(torch.tensor(log_skorlar, dtype=torch.float32), dim=0).tolist()
        sure_sn = round(time.perf_counter() - t0, 3)
        return {e: round(p, 4) for e, p in zip(etiketler, olasiliklar)}, sure_sn

    def bellek_temizle(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
