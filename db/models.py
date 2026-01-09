# db/models.py
from __future__ import annotations

from datetime import datetime
from typing import Optional

from sqlmodel import SQLModel, Field, create_engine


class Story(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    prompt: str
    title: str = ""
    character_desc: str = ""   # 캐릭터 고정 설명(영문 권장)
    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class StoryChapter(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)

    story_id: int = Field(index=True, foreign_key="story.id")
    idx: int = Field(index=True)  # 1..N

    content: str
    scene_en: str = ""           # 이미지용 영어 씬 프롬프트
    image_path: str = ""         # 생성된 이미지 파일 경로
    image_cache_key: str = ""    # 캐시 키(프롬프트/시드/모델 등 포함)
    needs_regen: bool = False    # 수정 후 재생성 필요 플래그

    created_at: datetime = Field(default_factory=datetime.now)
    updated_at: datetime = Field(default_factory=datetime.now)


class ImageCache(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    cache_key: str = Field(index=True, unique=True)
    image_path: str
    created_at: datetime = Field(default_factory=datetime.now)


def get_engine(db_url: str = "sqlite:///storybook.db"):
    # check_same_thread=False : gradio/멀티스레드 접근 대비
    return create_engine(db_url, connect_args={"check_same_thread": False})


def create_db_and_tables(engine):
    SQLModel.metadata.create_all(engine)
