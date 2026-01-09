# image/sd.py
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Optional

import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler


@dataclass
class SDConfig:
    model_name: str = "Lykon/DreamShaper"
    cache_dir: str = "generated_images"
    height: int = 512
    width: int = 512
    steps: int = 20
    guidance_scale: float = 6.0
    negative_prompt: str = "realistic, photo, multiple people, crowd, low quality, blurry"
    style_prefix: str = "storybook illustration, soft lighting, high detail"


class SDImageGenerator:
    """
    Stable Diffusion 이미지 생성기 (lazy-load)
    - 캐릭터 일관성: character_desc + seed 고정/조절
    - 캐시 키: (model + style + character + scene + seed) 기반
    """
    def __init__(self, device: str, config: Optional[SDConfig] = None):
        self.device = device
        self.config = config or SDConfig()
        self._pipe = None
        os.makedirs(self.config.cache_dir, exist_ok=True)

    def _lazy_load(self):
        if self._pipe is not None:
            return

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        pipe = StableDiffusionPipeline.from_pretrained(
            self.config.model_name,
            torch_dtype=dtype,
            use_safetensors=False
        ).to(self.device)

        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="dpmsolver++"
        )

        # 안전체커 끄기(과제용). 필요하면 켜도 됨.
        pipe.safety_checker = None
        self._pipe = pipe

    def build_cache_key(self, character_desc: str, scene_en: str, seed: int) -> str:
        raw = f"{self.config.model_name}|{self.config.style_prefix}|{character_desc}|{scene_en}|seed={seed}|{self.config.height}x{self.config.width}"
        return hashlib.md5(raw.encode("utf-8")).hexdigest()

    def generate_to_path(self, character_desc: str, scene_en: str, seed: int, out_path: Optional[str] = None) -> tuple[str, str]:
        """
        return: (image_path, cache_key)
        """
        self._lazy_load()

        cache_key = self.build_cache_key(character_desc, scene_en, seed)
        if out_path is None:
            out_path = os.path.join(self.config.cache_dir, f"{cache_key}.png")

        # 이미 파일 있으면 재생성 안 함
        if os.path.exists(out_path):
            return out_path, cache_key

        prompt = f"{self.config.style_prefix}, {character_desc}, {scene_en}"

        generator = torch.Generator(device=self.device).manual_seed(seed)

        with torch.no_grad():
            image = self._pipe(
                prompt=prompt,
                negative_prompt=self.config.negative_prompt,
                num_inference_steps=self.config.steps,
                guidance_scale=self.config.guidance_scale,
                height=self.config.height,
                width=self.config.width,
                generator=generator,
                requires_safety_checker=False
            ).images[0]

        image.save(out_path)

        if self.device == "cuda":
            torch.cuda.empty_cache()

        return out_path, cache_key
