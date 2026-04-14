"""
논문_초안.md → 논문_초안.docx 변환 스크립트
markdown 구조를 직접 파싱하여 docx로 변환
"""

from docx import Document
from docx.shared import Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from pathlib import Path
import re

MD_PATH  = Path('d:/beginer/논문초안/논문_초안.md')
OUT_PATH = Path('d:/beginer/논문초안/논문_초안.docx')
FIG_DIR  = Path('d:/beginer/논문초안/figures')

doc = Document()

# ── 페이지 여백 ──
section = doc.sections[0]
section.top_margin    = Cm(2.5)
section.bottom_margin = Cm(2.5)
section.left_margin   = Cm(2.5)
section.right_margin  = Cm(2.5)

# ── 기본 폰트 ──
style = doc.styles['Normal']
style.font.name = '맑은 고딕'
style.font.size = Pt(10)
style.element.rPr.rFonts.set(qn('w:eastAsia'), '맑은 고딕')

def set_font(run, size=10, bold=False, italic=False):
    run.font.name = '맑은 고딕'
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    try:
        run.font.element.rPr.rFonts.set(qn('w:eastAsia'), '맑은 고딕')
    except Exception:
        pass

def add_para(text='', size=10, bold=False, italic=False,
             align=WD_ALIGN_PARAGRAPH.LEFT,
             space_before=0, space_after=6, indent=0):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after  = Pt(space_after)
    if indent:
        p.paragraph_format.left_indent = Pt(indent)
    if text:
        # inline bold/italic 처리 (**text**, *text*)
        parts = re.split(r'(\*\*[^*]+\*\*|\*[^*]+\*)', text)
        for part in parts:
            if part.startswith('**') and part.endswith('**'):
                r = p.add_run(part[2:-2])
                set_font(r, size=size, bold=True, italic=italic)
            elif part.startswith('*') and part.endswith('*'):
                r = p.add_run(part[1:-1])
                set_font(r, size=size, bold=bold, italic=True)
            else:
                r = p.add_run(part)
                set_font(r, size=size, bold=bold, italic=italic)
    return p

def add_h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after  = Pt(6)
    r = p.add_run(text)
    set_font(r, size=13, bold=True)

def add_h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after  = Pt(4)
    r = p.add_run(text)
    set_font(r, size=11, bold=True)

def add_h3(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after  = Pt(3)
    r = p.add_run(text)
    set_font(r, size=10, bold=True)

def add_table_from_md(lines):
    """마크다운 테이블 lines를 docx 테이블로 변환"""
    rows = []
    for line in lines:
        if re.match(r'\s*\|[-: |]+\|\s*$', line):
            continue  # 구분선 건너뜀
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        rows.append(cells)
    if not rows:
        return
    ncols = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=ncols)
    t.style = 'Table Grid'
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            cell = t.rows[ri].cells[ci]
            # ** bold 제거하여 텍스트만
            clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', val)
            clean = re.sub(r'\*([^*]+)\*', r'\1', clean)
            # 각주 표시 제거
            clean = re.sub(r'[¹²³⁴⁵⁶⁷⁸⁹⁰¹⁰¹¹¹²¹³¹⁴¹⁵¹⁶¹⁷¹⁸¹⁹²⁰²¹²²²³²⁴]', '', clean)
            cell.text = clean
            for para in cell.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(9)
                    run.font.name = '맑은 고딕'
                    if ri == 0:
                        run.bold = True
                    try:
                        run.font.element.rPr.rFonts.set(qn('w:eastAsia'), '맑은 고딕')
                    except Exception:
                        pass
    doc.add_paragraph()

def add_image(path_str, caption=''):
    img_path = FIG_DIR / Path(path_str).name
    if img_path.exists():
        try:
            doc.add_picture(str(img_path), width=Cm(14))
        except Exception as e:
            add_para(f'[이미지: {img_path.name}]', italic=True)
    else:
        add_para(f'[이미지 파일 없음: {img_path.name}]', italic=True)
    if caption:
        add_para(caption, size=9, italic=True,
                 align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)

# ── md 파일 파싱 ──────────────────────────────────────
lines = MD_PATH.read_text(encoding='utf-8').splitlines()

i = 0
table_buf = []
in_blockquote = False
in_code = False

def flush_table():
    global table_buf
    if table_buf:
        add_table_from_md(table_buf)
        table_buf = []

def clean_inline(text):
    """각주 기호 등 정리"""
    text = re.sub(r'[¹²³⁴⁵⁶⁷⁸⁹⁰]+', '', text)
    return text

while i < len(lines):
    line = lines[i]

    # 코드블록
    if line.strip().startswith('```'):
        flush_table()
        in_code = not in_code
        i += 1
        continue
    if in_code:
        add_para(line, size=9, indent=10)
        i += 1
        continue

    # 테이블 행
    if line.strip().startswith('|'):
        table_buf.append(line)
        i += 1
        continue
    else:
        flush_table()

    # 구분선
    if re.match(r'^---+\s*$', line.strip()):
        i += 1
        continue

    # 제목
    if line.startswith('# ') and not line.startswith('## '):
        txt = clean_inline(line[2:].strip())
        add_para(txt, size=15, bold=True,
                 align=WD_ALIGN_PARAGRAPH.CENTER,
                 space_before=4, space_after=4)
        i += 1
        continue
    if line.startswith('## '):
        add_h1(clean_inline(line[3:].strip()))
        i += 1
        continue
    if line.startswith('### '):
        add_h2(clean_inline(line[4:].strip()))
        i += 1
        continue
    if line.startswith('#### '):
        add_h3(clean_inline(line[5:].strip()))
        i += 1
        continue

    # 이탤릭 단독 줄 (figure caption)
    m_caption = re.match(r'^\*([^*].+[^*])\*\s*$', line.strip())
    if m_caption:
        add_para(m_caption.group(1), size=9, italic=True,
                 align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8)
        i += 1
        continue

    # 이미지
    m_img = re.match(r'!\[([^\]]*)\]\(([^)]+)\)', line.strip())
    if m_img:
        caption_text = m_img.group(1)
        img_path = m_img.group(2)
        add_image(img_path, '')
        i += 1
        continue

    # 인용(blockquote) — 주석 목록
    if line.startswith('>'):
        content = line.lstrip('> ').strip()
        if content:
            clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
            add_para(clean, size=8, indent=12, space_after=2)
        i += 1
        continue

    # 불릿
    if re.match(r'^[\-\*] ', line):
        content = line[2:].strip()
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
        clean = re.sub(r'\*([^*]+)\*', r'\1', clean)
        clean = re.sub(r'[¹²³⁴⁵⁶⁷⁸⁹]+', '', clean)
        p = doc.add_paragraph(style='List Bullet')
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(clean)
        set_font(r, size=10)
        i += 1
        continue

    # 들여쓰기 불릿 (  - )
    if re.match(r'^  +[\-\*] ', line):
        content = re.sub(r'^  +[\-\*] ', '', line).strip()
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
        p = doc.add_paragraph(style='List Bullet 2')
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(clean)
        set_font(r, size=9)
        i += 1
        continue

    # 번호 목록 (1. 2. 3.)
    if re.match(r'^\d+\. ', line):
        content = re.sub(r'^\d+\. ', '', line).strip()
        clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', content)
        clean = re.sub(r'[¹²³⁴⁵⁶⁷⁸⁹]+', '', clean)
        p = doc.add_paragraph(style='List Number')
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(clean)
        set_font(r, size=10)
        i += 1
        continue

    # 이탤릭 영문 제목 (*text*)
    m_italic = re.match(r'^\*([^*].+)\*$', line.strip())
    if m_italic and not line.strip().startswith('**'):
        add_para(m_italic.group(1), size=10, italic=True,
                 align=WD_ALIGN_PARAGRAPH.CENTER, space_after=4)
        i += 1
        continue

    # 빈 줄
    if not line.strip():
        i += 1
        continue

    # 일반 문단
    clean = re.sub(r'\*\*([^*]+)\*\*', r'\1', line)
    clean = re.sub(r'\*([^*]+)\*', r'\1', clean)
    clean = re.sub(r'[¹²³⁴⁵⁶⁷⁸⁹⁰¹⁰¹¹¹²¹³¹⁴¹⁵¹⁶¹⁷¹⁸¹⁹²⁰²¹²²²³²⁴]', '', clean)
    clean = re.sub(r'\[(\d+)\]', r'[\1]', clean)  # 참고문헌 번호 유지
    clean = clean.strip()
    if clean:
        add_para(clean, space_after=5)
    i += 1

flush_table()

doc.save(str(OUT_PATH))
print(f'저장 완료: {OUT_PATH}')
