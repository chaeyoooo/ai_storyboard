import os
import re
import gradio as gr
import torch
from PIL import Image as PILImage

from db.models import get_engine, create_db_and_tables
from db import crud
from llm.story import StoryGenerator
from image.sd import SDImageGenerator, SDConfig
from ebook.pdf import create_storybook_pdf, ChapterForPDF

# =========================
# 기본 설정
# =========================
DB_URL = "sqlite:///storybook.db"
ENGINE = get_engine(DB_URL)
create_db_and_tables(ENGINE)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LLM_MODEL_NAME = "Bllossom/llama-3.2-Korean-Bllossom-AICA-5B"
SD_MODEL_NAME = "Lykon/DreamShaper"

DEFAULT_CHARACTER_DESC = "young korean man, glasses, blue hoodie"
SEED_BASE = 396135060

llm = StoryGenerator(model_name=LLM_MODEL_NAME, device=DEVICE)
sd = SDImageGenerator(
    device=DEVICE,
    config=SDConfig(
        model_name=SD_MODEL_NAME,
        cache_dir="generated_images",
        height=512,
        width=512,
        steps=20,
        guidance_scale=6.0,
        negative_prompt="realistic, photo, multiple people, crowd, low quality, blurry",
        style_prefix="storybook illustration, soft lighting, high detail"
    )
)


def _safe_open_image(path: str):
    if path and os.path.exists(path):
        return PILImage.open(path)
    return None


def _load_story_plain(story_id: int):
    """세션 밖에서 ORM 접근 금지: dict로만 반환"""
    with crud.session_scope(ENGINE) as session:
        story = crud.get_story(session, story_id)
        chapters = crud.get_chapters(session, story_id)

        story_dict = {
            "id": story.id,
            "prompt": story.prompt,
            "title": story.title,
            "character_desc": story.character_desc or DEFAULT_CHARACTER_DESC,
        }
        chapter_list = [{
            "idx": c.idx,
            "content": c.content,
            "scene_en": c.scene_en,
            "image_path": c.image_path,
        } for c in chapters]

    return story_dict, chapter_list


def _split_into_5_paragraphs(text: str):
    """사용자가 수정한 텍스트를 5문단으로 최대한 안정적으로 분리"""
    t = (text or "").strip()

    # 1) 빈 줄 기준 분리 우선
    paras = [p.strip() for p in re.split(r"\n\s*\n", t) if len(p.strip()) > 0]

    # 2) 문단이 너무 적으면 문장 기준으로 대충 5등분
    if len(paras) < 5:
        sents = re.split(r"(?<=[.!?。])\s+|(?<=\.)\s+|(?<=\?)\s+|(?<=!)\s+", t)
        sents = [s.strip() for s in sents if s.strip()]
        if len(sents) >= 5:
            k = max(1, len(sents)//5)
            paras = []
            for i in range(0, len(sents), k):
                paras.append(" ".join(sents[i:i+k]))
            paras = paras[:5]

    # 3) 그래도 부족하면 채우기
    while len(paras) < 5:
        paras.append("그는 잠시 숨을 고르고 다음 행동을 준비했다.")

    return paras[:5]


# =========================
# 1) 스토리 생성: 스토리 5문단 + 대표 이미지 1장 생성
# =========================
def generate_story_and_image(topic: str, genre: str):
    if not topic.strip():
        return None, "", None, "주제를 입력해줘!"

    try:
        result = llm.generate(prompt=topic, genre=("space" if genre == "우주/SF" else "business"))

        with crud.session_scope(ENGINE) as session:
            story = crud.create_story(
                session,
                prompt=topic,
                title=result.title,
                character_desc=result.character_desc or DEFAULT_CHARACTER_DESC
            )
            story_id = story.id
            chapters_payload = [(c["content"], c["scene_en"]) for c in result.chapters]
            crud.replace_chapters(session, story_id, chapters_payload)

        story_dict, chapters = _load_story_plain(story_id)
        ch1 = chapters[0]
        scene_en = (ch1["scene_en"] or "storybook scene, single person, action, location").strip()
        character_desc = (story_dict["character_desc"] or DEFAULT_CHARACTER_DESC).strip()

        seed = SEED_BASE + 10  # 1번 문단 기준
        cache_key = sd.build_cache_key(character_desc=character_desc, scene_en=scene_en, seed=seed)

        with crud.session_scope(ENGINE) as session:
            cached = crud.get_cached_image(session, cache_key)
            if cached and cached.image_path and os.path.exists(cached.image_path):
                image_path = cached.image_path
            else:
                image_path, cache_key = sd.generate_to_path(character_desc, scene_en, seed)
                crud.upsert_cache_image(session, cache_key, image_path)

            crud.set_chapter_image(session, story_id, 1, image_path, cache_key)

        full_story_text = "\n\n".join([c["content"] for c in chapters])
        img = _safe_open_image(image_path)
        return story_id, full_story_text, img, "스토리 + 대표 이미지 생성 완료!"

    except Exception as e:
        return None, "", None, f"❌ 실패: {type(e).__name__}: {e}"


# =========================
# 2) 이미지 재생성: 사용자가 수정한 story_text 기준으로 대표 이미지 1장 다시 생성
# =========================
def regenerate_image_from_edited_story(story_id: int, edited_story_text: str, genre: str):
    if not story_id:
        return None, "먼저 스토리를 생성해줘!"

    try:
        # 1) 사용자가 수정한 텍스트를 5문단으로 분리해서 DB에 반영
        paras = _split_into_5_paragraphs(edited_story_text)

        # 최소 구현: 1번 문단 텍스트를 그대로 scene으로 사용(수정 반영 우선)
        scene1 = paras[0]

        chapters_payload = [
            (paras[0], scene1),
            (paras[1], "storybook scene, continuation"),
            (paras[2], "storybook scene, continuation"),
            (paras[3], "storybook scene, continuation"),
            (paras[4], "storybook scene, ending"),
        ]

        with crud.session_scope(ENGINE) as session:
            crud.replace_chapters(session, story_id, chapters_payload)

            story = crud.get_story(session, story_id)
            character_desc = (story.character_desc or DEFAULT_CHARACTER_DESC).strip()

            seed = SEED_BASE + 10
            cache_key = sd.build_cache_key(character_desc=character_desc, scene_en=scene1, seed=seed)

            cached = crud.get_cached_image(session, cache_key)
            if cached and cached.image_path and os.path.exists(cached.image_path):
                image_path = cached.image_path
            else:
                image_path, cache_key = sd.generate_to_path(character_desc, scene1, seed)
                crud.upsert_cache_image(session, cache_key, image_path)

            crud.set_chapter_image(session, story_id, 1, image_path, cache_key)

        img = _safe_open_image(image_path)
        return img, "수정된 스토리 기준으로 대표 이미지 재생성 완료!"

    except Exception as e:
        return None, f"❌ 이미지 재생성 실패: {type(e).__name__}: {e}"


# =========================
# 3) PDF 생성: 현재 스토리 + 대표 이미지 1장으로 PDF 저장
# =========================
def create_storybook_pdf_from_current(story_id: int):
    if not story_id:
        return None, "먼저 스토리를 생성해줘!"

    story, chapters = _load_story_plain(story_id)
    if not chapters:
        return None, "문단이 없어서 PDF를 만들 수 없어."

    pdf_chapters = []
    for c in chapters:
        img_path = c["image_path"] if c["idx"] == 1 else ""  # 대표 1장만
        pdf_chapters.append(ChapterForPDF(idx=c["idx"], content=c["content"], image_path=img_path))

    out_path = f"storybook_{story_id}.pdf"
    create_storybook_pdf(
        title=story["title"] or "AI 스토리북",
        chapters=pdf_chapters,
        output_path=out_path,
        font_path=None
    )
    return out_path, "스토리북 PDF 생성 완료!"


# =========================
# Gradio UI (초미니멀)
# =========================
theme = gr.themes.Soft(primary_hue="blue")

with gr.Blocks(title="AI 스토리북 저작 도구", theme=theme) as app:
    gr.Markdown("# AI 스토리북 저작 도구")

    story_id_state = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1):
            topic = gr.Textbox(label="스토리 주제 입력", placeholder="예: 우주 모험 이야기", lines=2)
            genre = gr.Radio(["비즈니스", "우주/SF"], value="비즈니스", label="테마")

            with gr.Row():
                btn_generate = gr.Button("스토리 생성", variant="primary")
                btn_pdf = gr.Button("스토리북 생성(PDF)", variant="primary")

            status = gr.Markdown("")

            # ✅ 커서로 직접 수정 가능
            story_text = gr.Textbox(label="생성된 스토리(직접 수정 가능)", lines=16, interactive=True)

            # ✅ 스토리 텍스트 아래에 이미지 재생성 버튼 배치
            btn_regen_img = gr.Button("이미지 재생성", variant="secondary")

            pdf_file = gr.File(label="PDF 다운로드")

        with gr.Column(scale=1):
            image_view = gr.Image(label="대표 이미지(1장)", type="pil")

    btn_generate.click(
        fn=generate_story_and_image,
        inputs=[topic, genre],
        outputs=[story_id_state, story_text, image_view, status]
    )

    btn_regen_img.click(
        fn=regenerate_image_from_edited_story,
        inputs=[story_id_state, story_text, genre],
        outputs=[image_view, status]
    )

    btn_pdf.click(
        fn=create_storybook_pdf_from_current,
        inputs=[story_id_state],
        outputs=[pdf_file, status]
    )

if __name__ == "__main__":
    app.launch(share=False)
