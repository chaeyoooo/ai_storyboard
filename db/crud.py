# db/crud.py
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from typing import List, Optional, Tuple

from sqlmodel import Session, select

from .models import Story, StoryChapter, ImageCache


@contextmanager
def session_scope(engine):
    session = Session(engine)
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------- Story ----------
def create_story(session: Session, prompt: str, title: str = "", character_desc: str = "") -> Story:
    story = Story(prompt=prompt, title=title, character_desc=character_desc)
    session.add(story)
    session.commit()
    session.refresh(story)
    return story


def update_story_meta(session: Session, story_id: int, title: Optional[str] = None, character_desc: Optional[str] = None):
    story = session.get(Story, story_id)
    if not story:
        raise ValueError("Story not found")
    if title is not None:
        story.title = title
    if character_desc is not None:
        story.character_desc = character_desc
    story.updated_at = datetime.now()
    session.add(story)
    session.commit()
    session.refresh(story)
    return story


def get_story(session: Session, story_id: int) -> Story:
    story = session.get(Story, story_id)
    if not story:
        raise ValueError("Story not found")
    return story


def list_stories(session: Session, limit: int = 50) -> List[Story]:
    stmt = select(Story).order_by(Story.created_at.desc()).limit(limit)
    return list(session.exec(stmt))


# ---------- Chapters ----------
def replace_chapters(session: Session, story_id: int, chapters: List[Tuple[str, str]]):
    """
    chapters: List[(content_ko, scene_en)]
    - 기존 챕터 삭제 후 새로 삽입
    """
    # delete old
    old_stmt = select(StoryChapter).where(StoryChapter.story_id == story_id)
    old = list(session.exec(old_stmt))
    for c in old:
        session.delete(c)
    session.commit()

    # insert new
    for i, (content, scene_en) in enumerate(chapters, start=1):
        ch = StoryChapter(
            story_id=story_id,
            idx=i,
            content=content.strip(),
            scene_en=(scene_en or "").strip(),
            needs_regen=True,
            updated_at=datetime.now(),
        )
        session.add(ch)
    session.commit()


def get_chapters(session: Session, story_id: int) -> List[StoryChapter]:
    stmt = select(StoryChapter).where(StoryChapter.story_id == story_id).order_by(StoryChapter.idx.asc())
    return list(session.exec(stmt))


def get_chapter_by_idx(session: Session, story_id: int, idx: int) -> StoryChapter:
    stmt = select(StoryChapter).where(
        (StoryChapter.story_id == story_id) & (StoryChapter.idx == idx)
    )
    ch = session.exec(stmt).first()
    if not ch:
        raise ValueError("Chapter not found")
    return ch


def update_chapter_content(session: Session, story_id: int, idx: int, new_content: str, new_scene_en: Optional[str] = None):
    ch = get_chapter_by_idx(session, story_id, idx)
    ch.content = new_content.strip()
    if new_scene_en is not None:
        ch.scene_en = new_scene_en.strip()
    ch.needs_regen = True
    ch.updated_at = datetime.now()
    session.add(ch)
    session.commit()
    session.refresh(ch)
    return ch


def set_chapter_image(session: Session, story_id: int, idx: int, image_path: str, cache_key: str):
    ch = get_chapter_by_idx(session, story_id, idx)
    ch.image_path = image_path
    ch.image_cache_key = cache_key
    ch.needs_regen = False
    ch.updated_at = datetime.now()
    session.add(ch)
    session.commit()
    session.refresh(ch)
    return ch


def move_chapter(session: Session, story_id: int, idx: int, direction: str):
    """
    direction: 'up' or 'down'
    """
    chapters = get_chapters(session, story_id)
    if not chapters:
        return

    max_idx = chapters[-1].idx
    if direction == "up" and idx <= 1:
        return
    if direction == "down" and idx >= max_idx:
        return

    target_idx = idx - 1 if direction == "up" else idx + 1

    a = get_chapter_by_idx(session, story_id, idx)
    b = get_chapter_by_idx(session, story_id, target_idx)

    a.idx, b.idx = b.idx, a.idx
    a.updated_at = datetime.now()
    b.updated_at = datetime.now()

    session.add(a)
    session.add(b)
    session.commit()


def delete_chapter(session: Session, story_id: int, idx: int):
    ch = get_chapter_by_idx(session, story_id, idx)
    session.delete(ch)
    session.commit()

    # idx 재정렬
    chapters = get_chapters(session, story_id)
    for i, c in enumerate(chapters, start=1):
        if c.idx != i:
            c.idx = i
            c.updated_at = datetime.now()
            session.add(c)
    session.commit()


def insert_chapter_after(session: Session, story_id: int, after_idx: int, content: str = "", scene_en: str = ""):
    chapters = get_chapters(session, story_id)
    # 뒤 idx들 +1
    for c in reversed(chapters):
        if c.idx > after_idx:
            c.idx += 1
            c.updated_at = datetime.now()
            session.add(c)

    new_ch = StoryChapter(
        story_id=story_id,
        idx=after_idx + 1,
        content=content.strip(),
        scene_en=scene_en.strip(),
        needs_regen=True,
        updated_at=datetime.now(),
    )
    session.add(new_ch)
    session.commit()


# ---------- ImageCache ----------
def get_cached_image(session: Session, cache_key: str) -> Optional[ImageCache]:
    stmt = select(ImageCache).where(ImageCache.cache_key == cache_key)
    return session.exec(stmt).first()


def upsert_cache_image(session: Session, cache_key: str, image_path: str) -> ImageCache:
    cached = get_cached_image(session, cache_key)
    if cached:
        cached.image_path = image_path
        session.add(cached)
        session.commit()
        session.refresh(cached)
        return cached

    row = ImageCache(cache_key=cache_key, image_path=image_path)
    session.add(row)
    session.commit()
    session.refresh(row)
    return row
