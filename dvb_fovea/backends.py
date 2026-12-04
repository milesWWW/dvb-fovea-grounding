"""Pluggable VLM inference backends (Ollama, OpenAI-compatible, and local Holo1.5-3B)."""

from __future__ import annotations

import base64
import io
import time
from typing import Optional, Tuple

import requests
from PIL import Image

from .prompts import build_holo15_prompt, parse_holo15_xy


def encode_image_jpeg_b64(img: Image.Image, resize_max: Optional[int] = None, quality: int = 90) -> str:
    im = img.convert("RGB")
    if resize_max and max(im.size) > resize_max:
        im = im.copy()
        im.thumbnail((resize_max, resize_max), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


class OllamaVLMClient:
    """Client for Ollama /api/chat vision models (e.g., qwen3.8:27b)."""

    def __init__(self, base_url: str, model: str, num_ctx: int = 8192, timeout: int = 180):
        self.url = base_url.rstrip("/") + "/api/chat"
        self.model = model
        self.num_ctx = num_ctx
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False

    def generate(
        self,
        img: Image.Image,
        prompt: str,
        system: Optional[str] = None,
        resize_max: Optional[int] = 2560,
        max_tokens: int = 384,
        retries: int = 3,
    ) -> str:
        b64 = encode_image_jpeg_b64(img, resize_max=resize_max, quality=90)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append({"role": "user", "content": prompt, "images": [b64]})
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": "30m",
            "options": {"temperature": 0.0, "num_predict": max_tokens, "num_ctx": self.num_ctx},
            "messages": msgs,
        }
        for att in range(retries):
            try:
                r = self.session.post(self.url, json=payload, timeout=self.timeout)
                r.raise_for_status()
                return r.json().get("message", {}).get("content", "")
            except Exception:
                if att == retries - 1:
                    raise
                time.sleep(2.0 * (att + 1))
        return ""


class OpenAIVLMClient:
    """Client for OpenAI-compatible /v1/chat/completions vision servers (vLLM, MLX, llama.cpp)."""

    def __init__(self, base_url: str, model: str, api_key: str = "EMPTY", timeout: int = 180):
        self.url = base_url.rstrip("/") + "/v1/chat/completions"
        self.model = model
        self.timeout = timeout
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.session = requests.Session()
        self.session.trust_env = False

    def generate(
        self,
        img: Image.Image,
        prompt: str,
        system: Optional[str] = None,
        resize_max: Optional[int] = 2560,
        max_tokens: int = 384,
        retries: int = 3,
    ) -> str:
        b64 = encode_image_jpeg_b64(img, resize_max=resize_max, quality=90)
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": prompt},
                ],
            }
        )
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": msgs,
        }
        for att in range(retries):
            try:
                r = self.session.post(self.url, headers=self.headers, json=payload, timeout=self.timeout)
                r.raise_for_status()
                return r.json()["choices"][0]["message"]["content"]
            except Exception:
                if att == retries - 1:
                    raise
                time.sleep(2.0 * (att + 1))
        return ""


class LocalHolo15Grounder:
    """Local PyTorch CUDA / Apple Silicon MPS runner for Hcompany/Holo1.5-3B."""

    def __init__(self, model_path: str = "Hcompany/Holo1.5-3B", device: Optional[str] = None):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        self.processor = AutoProcessor.from_pretrained(
            model_path, min_pixels=256 * 28 * 28, max_pixels=4_200_000
        )
        self.model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(model_path, dtype=torch.bfloat16)
            .to(device)
            .eval()
        )

    def localize(self, img: Image.Image, instruction: str, rmax: int = 2560) -> Tuple[float, float]:
        import torch

        w, h = img.size
        scale = min(1.0, rmax / max(w, h))
        rw = max(28, int(round(w * scale / 28)) * 28)
        rh = max(28, int(round(h * scale / 28)) * 28)
        im_r = img.resize((rw, rh), Image.Resampling.LANCZOS)

        msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im_r},
                    {"type": "text", "text": build_holo15_prompt(instruction)},
                ],
            }
        ]
        text = self.processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[im_r], return_tensors="pt").to(self.device)
        thw = inputs["image_grid_thw"][0].tolist()
        proc_h, proc_w = thw[1] * 14, thw[2] * 14

        with torch.no_grad():
            out = self.model.generate(**inputs, max_new_tokens=64, do_sample=False)
        gen = self.processor.batch_decode(
            out[:, inputs.input_ids.shape[1] :], skip_special_tokens=True
        )[0]
        if self.device == "mps":
            torch.mps.empty_cache()

        xy = parse_holo15_xy(gen)
        if xy is None:
            return w * 0.5, h * 0.5
        px = max(0.0, min(float(w), xy[0] / proc_w * w))
        py = max(0.0, min(float(h), xy[1] / proc_h * h))
        return px, py
