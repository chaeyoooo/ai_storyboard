# ebook/pdf.py
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Image, PageBreak, Spacer
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY


@dataclass
class ChapterForPDF:
    idx: int
    content: str
    image_path: str = ""


def _find_korean_font_path(prefer: Optional[str] = None) -> Optional[str]:
    """
    한글 폰트 경로를 최대한 자동으로 찾기
    - prefer: 사용자가 넘긴 경로(프로젝트 루트의 malgun.ttf 등)
    """
    candidates = []

    # 1) 사용자가 준 경로 우선
    if prefer:
        candidates.append(prefer)

    # 2) 프로젝트 루트에 있는 malgun.ttf / 맑은 고딕
    candidates.extend([
        "malgun.ttf",
        "MalgunGothic.ttf",
    ])

    # 3) Windows 시스템 폰트 폴더 (가장 확실)
    win_fonts = os.path.join(os.environ.get("WINDIR", "C:\\Windows"), "Fonts")
    candidates.extend([
        os.path.join(win_fonts, "malgun.ttf"),
        os.path.join(win_fonts, "malgunsl.ttf"),
        os.path.join(win_fonts, "malgunbd.ttf"),
    ])

    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def _register_korean_font(font_path: Optional[str]) -> str:
    """
    reportlab에 한글 폰트 등록
    등록 성공 시 폰트 이름 반환, 실패 시 Helvetica 반환(한글 깨질 수 있음)
    """
    if not font_path:
        return "Helvetica"

    try:
        pdfmetrics.registerFont(TTFont("KFont", font_path))
        return "KFont"
    except Exception:
        return "Helvetica"


def create_storybook_pdf(
    title: str,
    chapters: List[ChapterForPDF],
    output_path: str = "storybook.pdf",
    font_path: Optional[str] = None,
):
    # ✅ 한글 폰트 자동 탐색 + 등록
    font_path = _find_korean_font_path(font_path)
    font_name = _register_korean_font(font_path)

    doc = SimpleDocTemplate(output_path, pagesize=A4)
    flow = []

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "Title",
        parent=styles["Heading1"],
        fontName=font_name,
        fontSize=24,
        alignment=TA_CENTER,
        spaceAfter=18
    )

    text_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontName=font_name,
        fontSize=12,
        leading=18,
        alignment=TA_JUSTIFY,
        spaceAfter=12
    )

    flow.append(Paragraph(title or "AI 스토리북", title_style))
    flow.append(Spacer(1, 0.8 * cm))

    for i, ch in enumerate(chapters):
        # Paragraph는 개행을 <br/>로 바꿔줘야 함
        content_html = (ch.content or "").strip().replace("\n", "<br/>")
        flow.append(Paragraph(content_html, text_style))

        if ch.image_path and os.path.exists(ch.image_path):
            img = Image(ch.image_path, width=15 * cm, height=10 * cm)
            flow.append(Spacer(1, 0.4 * cm))
            flow.append(img)
            flow.append(Spacer(1, 0.8 * cm))

        if i < len(chapters) - 1:
            flow.append(PageBreak())

    doc.build(flow)
    return output_path
