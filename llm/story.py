# llm/story.py
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, List

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig


@dataclass
class StoryResult:
    title: str
    character_desc: str
    chapters: List[Dict[str, str]]  # [{"content":..., "scene_en":...}, ...]


class StoryGenerator:
    """
    - GPU: bitsandbytes 4bit 양자화 로드
    - JSON 출력이 템플릿(문단1, english scene)으로 나오는 문제 방지
    - 템플릿 탐지 시: 자동 재시도(1회) → 그래도 실패하면 fallback
    """

    def __init__(self, model_name: str, device: str):
        self.model_name = model_name
        self.device = device
        self._tokenizer = None
        self._model = None

    def _lazy_load(self):
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)

        if self._model is not None:
            return

        if self.device == "cuda":
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                device_map="auto",
            )
        else:
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float32,
                device_map="auto",
            )

    def generate(self, prompt: str, genre: str = "business") -> StoryResult:
        self._lazy_load()

        # 캐릭터 고정(영문)
        character_desc = "young korean man, glasses, blue hoodie"

        if genre == "space":
            genre_rules = """
- 배경/소재는 우주/SF 테마(행성, 우주선, 우주정거장, 외계 생명체 등)
- 주인공은 20대 우주 탐험가/우주비행사
- 문단마다 우주적 배경(별, 행성, 우주선 내부 등)과 행동이 구체적으로 드러나야 함
"""
        else:
            genre_rules = """
- 배경/소재는 일상/비즈니스/창업 테마
- 주인공은 20대 개발자/창업가
- 문단마다 장소(카페/사무실/발표장 등)와 행동이 구체적으로 드러나야 함
"""

        # ✅ 핵심: "예시를 그대로 복사하지 말라" + placeholder로 스키마 제공
        system_prompt = f"""
당신은 뛰어난 스토리텔러입니다.
아래 규칙을 지키면서 결과를 반드시 "JSON 하나"로만 출력하세요.

중요:
- 아래 JSON 형식의 <...>는 자리표시자입니다.
- '문단1', '문단2', 'english scene' 같은 텍스트를 그대로 출력하면 안 됩니다.
- 반드시 실제 스토리 문장/장면을 채워서 출력하세요.

규칙:
- 출력은 JSON 단 하나만 (설명/마크다운/주석 금지)
- chapters는 정확히 5개
- 각 문단(content)은 2~4문장, 순수 한국어
- 주인공 이름 금지: '청년' 또는 '그'로만 지칭
- 각 문단마다 장소 + 행동이 명확해야 함
- 각 문단마다 scene_en(영문 이미지 프롬프트 1문장) 포함 (구체적으로)
- 동일 캐릭터 유지 (안경, 20대, 후드티)
{genre_rules}

JSON 형식(자리표시자):
{{
  "title": "<스토리 제목>",
  "character_desc": "{character_desc}",
  "chapters": [
    {{"content": "<문단 1 실제 내용(한국어)>", "scene_en": "<영문 장면 1(구체적)>"}},
    {{"content": "<문단 2 실제 내용(한국어)>", "scene_en": "<영문 장면 2(구체적)>"}},
    {{"content": "<문단 3 실제 내용(한국어)>", "scene_en": "<영문 장면 3(구체적)>"}},
    {{"content": "<문단 4 실제 내용(한국어)>", "scene_en": "<영문 장면 4(구체적)>"}},
    {{"content": "<문단 5 실제 내용(한국어)>", "scene_en": "<영문 장면 5(구체적)>"}}
  ]
}}

주제: {prompt}
""".strip()

        # 1회 시도 → 템플릿이면 1회 재시도 → 그래도 실패면 fallback
        for attempt in range(2):
            text = self._generate_text(system_prompt, max_new_tokens=420)

            try:
                result = self._parse_story_json(text, default_character_desc=character_desc)
                # ✅ 템플릿 출력 탐지
                if self._looks_like_template(result):
                    raise ValueError("Template output detected")
                return result
            except Exception:
                if attempt == 0:
                    # 재시도: 좀 더 강한 지시 + temperature 살짝 낮춰 안정화
                    system_prompt_retry = system_prompt + "\n\n반드시 실제 문장으로 채워서 출력하세요. 자리표시자(<...>)나 '문단1' 같은 단어를 출력하면 안 됩니다."
                    text = self._generate_text(system_prompt_retry, max_new_tokens=420, temperature=0.6)
                    try:
                        result = self._parse_story_json(text, default_character_desc=character_desc)
                        if self._looks_like_template(result):
                            raise ValueError("Template output detected (retry)")
                        return result
                    except Exception:
                        pass

        # ✅ 최후 fallback: 안전한 스토리 생성(간단 규칙 기반)
        return self._fallback_story(prompt, character_desc, genre)

    # -------------------------
    # 내부: 텍스트 생성
    # -------------------------
    def _generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 420,
        temperature: float = 0.7
    ) -> str:
        inputs = self._tokenizer(prompt, return_tensors="pt")
        model_device = next(self._model.parameters()).device
        inputs = {k: v.to(model_device) for k, v in inputs.items()}

        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=0.92,
                repetition_penalty=1.12,
            )

        return self._tokenizer.decode(out[0], skip_special_tokens=True).strip()

    # -------------------------
    # 내부: JSON 파싱
    # -------------------------
    def _parse_story_json(self, text: str, default_character_desc: str) -> StoryResult:
        json_text = self._extract_json_strict(text)
        data = json.loads(json_text)

        title = (data.get("title") or "AI 스토리북").strip()
        character_desc = (data.get("character_desc") or default_character_desc).strip()

        raw = (data.get("chapters") or [])[:5]
        chapters = []
        for c in raw:
            chapters.append({
                "content": (c.get("content") or "").strip(),
                "scene_en": (c.get("scene_en") or "").strip(),
            })

        while len(chapters) < 5:
            chapters.append({
                "content": "그는 잠시 숨을 고르고 다음 행동을 준비했다.",
                "scene_en": "storybook scene, single person, action, location"
            })

        return StoryResult(title=title, character_desc=character_desc, chapters=chapters)

    # -------------------------
    # 내부: 템플릿 출력 감지
    # -------------------------
    @staticmethod
    def _looks_like_template(result: StoryResult) -> bool:
        # content가 "문단1" 류거나, scene_en이 "english scene" 같은 경우 탐지
        bad = 0
        for i, ch in enumerate(result.chapters, start=1):
            c = (ch.get("content") or "").strip()
            s = (ch.get("scene_en") or "").strip().lower()

            if c in {f"문단{i}", "문단1", "문단2", "문단3", "문단4", "문단5"}:
                bad += 2
            if "english scene" == s or s in {"scene", "a scene"}:
                bad += 2
            if len(c) < 30:  # 너무 짧은 문단도 템플릿 가능성
                bad += 1
            if len(s) < 10:
                bad += 1

        return bad >= 5

    # -------------------------
    # 내부: fallback
    # -------------------------
    @staticmethod
    def _fallback_story(prompt: str, character_desc: str, genre: str) -> StoryResult:
        if genre == "space":
            title = "별빛 너머의 탐험"
            paras = [
                f"청년은 우주선의 조종석에서 {prompt}에 대한 임무 브리핑을 읽었다. 창밖에는 푸른 성운이 천천히 흐르고, 계기판의 불빛이 조용히 반짝였다.",
                "그는 산소 탱크와 통신 장비를 점검한 뒤, 목적지 좌표를 입력했다. 우주선은 엔진을 울리며 어두운 우주로 미끄러지듯 나아갔다.",
                "한참을 날아가던 중, 레이더에 정체불명의 신호가 잡혔다. 청년은 속도를 줄이고 우주선의 조명을 켜, 신호가 오는 방향을 조심스럽게 살폈다.",
                "그가 다가가자 작은 위성 잔해 사이로 고대 유물처럼 보이는 장치가 떠 있었다. 청년은 우주복을 입고 밖으로 나가 장치를 손전등으로 비추며 살펴봤다.",
                "장치가 갑자기 빛나며 좌표를 투사했고, 그는 그 의미를 기록했다. 청년은 우주선으로 돌아와 미소 지으며 다음 탐험을 준비했다."
            ]
            scenes = [
                "astronaut in spaceship cockpit, reading mission briefing, nebula outside window",
                "astronaut checking oxygen tank and console, spaceship accelerating into deep space",
                "spaceship slowing down near mysterious signal, radar screen glowing, dark space",
                "astronaut spacewalk among debris, discovering ancient glowing device, flashlight",
                "astronaut back in cockpit, holographic coordinates projection, hopeful atmosphere"
            ]
        else:
            title = "작은 결심의 큰 도약"
            paras = [
                f"청년은 카페 구석 자리에 앉아 {prompt}에 대한 아이디어를 노트에 적었다. 따뜻한 조명 아래 노트북 화면이 반짝였고, 그는 깊게 숨을 들이켰다.",
                "그는 작은 프로토타입을 만들기 위해 코드를 정리하고, 필요한 기능을 리스트업했다. 커피잔 옆 메모에는 해야 할 일이 빼곡히 채워졌다.",
                "며칠 뒤, 청년은 팀원들과 회의실에서 화이트보드에 흐름도를 그리며 방향을 맞췄다. 서로의 의견이 오가며 계획이 점점 단단해졌다.",
                "발표 날, 그는 프로젝터 앞에 서서 데모를 보여주며 핵심 가치를 설명했다. 관객의 시선이 집중되는 가운데 그는 침착하게 질문에 답했다.",
                "마침내 서비스가 출시되고, 청년은 밤거리에서 휴대폰 화면을 확인하며 웃었다. 그는 다음 목표를 떠올리며 조용히 걸음을 옮겼다."
            ]
            scenes = [
                "young korean man with glasses in cafe, laptop and notebook, warm light",
                "coding on laptop, sticky notes and coffee cup, focused mood",
                "team meeting room, whiteboard diagrams, collaboration scene",
                "presentation in front of projector, demo screen, confident speaker",
                "night street, checking phone with smile, achievement feeling"
            ]

        chapters = [{"content": paras[i], "scene_en": scenes[i]} for i in range(5)]
        return StoryResult(title=title, character_desc=character_desc, chapters=chapters)

    # -------------------------
    # 내부: JSON 추출
    # -------------------------
    @staticmethod
    def _extract_json_strict(text: str) -> str:
        start = text.find("{")
        if start == -1:
            raise ValueError("No JSON start brace")

        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i + 1]

        raise ValueError("JSON braces not balanced")
