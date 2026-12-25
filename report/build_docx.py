"""Export report/REPORT_DRAFT.md to formatted Word (.docx) and plain text (.txt). Requires python-docx and Pandoc on PATH."""
from __future__ import annotations
import re
import subprocess
from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile
from lxml import etree
from docx.oxml import OxmlElement
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "report"
MD_PATH = REPORT_DIR / "REPORT_DRAFT.md"
DOCX_PATH = REPORT_DIR / "NLP_Project_Report.docx"
TXT_PATH = REPORT_DIR / "NLP_Project_Report.txt"

FONT_CN = "Microsoft YaHei"
FONT_MATH = "Cambria Math"
FONT_MONO = "Consolas"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
INK = RGBColor(0x1B, 0x2A, 0x38)
SUB = RGBColor(0x4D, 0x60, 0x72)
BLUE = RGBColor(0x00, 0x72, 0xB2)


def fix_omath(omath: etree._Element) -> None:
    """Normalize Pandoc OMML so MS Word, WPS, and LibreOffice/PDF renderers display all glyphs."""
    # 1. Convert Pandoc's nested limLow(limLow(expr, '⏟'), label) into standard OMML groupChr('⏟') + limLow
    for outer in list(omath.findall(f".//{{{M_NS}}}limLow")):
        e_outer = outer.find(f"{{{M_NS}}}e")
        lim_outer = outer.find(f"{{{M_NS}}}lim")
        if e_outer is None or lim_outer is None or len(e_outer) != 1:
            continue
        inner = e_outer.find(f"{{{M_NS}}}limLow")
        if inner is None:
            continue
        inner_lim = inner.find(f"{{{M_NS}}}lim")
        inner_e = inner.find(f"{{{M_NS}}}e")
        if inner_lim is not None and inner_e is not None and "".join(inner_lim.itertext()).strip() == "\u23df":
            gc = etree.Element(f"{{{M_NS}}}groupChr")
            gc_pr = etree.SubElement(gc, f"{{{M_NS}}}groupChrPr")
            c_el = etree.SubElement(gc_pr, f"{{{M_NS}}}chr")
            c_el.set(f"{{{M_NS}}}val", "\u23df")
            pos_el = etree.SubElement(gc_pr, f"{{{M_NS}}}pos")
            pos_el.set(f"{{{M_NS}}}val", "bot")
            gc_e = etree.SubElement(gc, f"{{{M_NS}}}e")
            for child in list(inner_e):
                gc_e.append(child)
            e_outer.remove(inner)
            e_outer.append(gc)

    # 2. Sanitize literal operators/braces that break StarMath/LibreOffice import and bind explicit fonts
    for r in omath.findall(f".//{{{M_NS}}}r"):
        t = r.find(f"{{{M_NS}}}t")
        txt = t.text if (t is not None and t.text) else ""
        if not txt:
            continue
        if txt == "\u200b":
            t.text = ""
            continue
        rpr = r.find(f"{{{M_NS}}}rPr")
        has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in txt)
        if txt == "\\":
            t.text = "\u2216"  # Unicode set minus '∖'
            txt = t.text
        elif txt == "<":
            parent = r.getparent()
            if parent is not None and list(parent).index(r) == 0:
                # Unary prefix '<' (e.g. y_{<t}): use Cambria Math U+02C2 '˂' so StarMath/LibreOffice won't emit '¿'
                t.text = "\u02c2"
                txt = t.text
        if txt in ("\u02c2", "<", ">", "{", "}", "\u2216") or has_cjk:
            if rpr is None:
                rpr = etree.Element(f"{{{M_NS}}}rPr")
                r.insert(0, rpr)
            if rpr.find(f"{{{M_NS}}}nor") is None:
                rpr.insert(0, etree.Element(f"{{{M_NS}}}nor"))
        if r.find(f"{{{W_NS}}}rPr") is None:
            wrpr = etree.Element(f"{{{W_NS}}}rPr")
            rfonts = etree.SubElement(wrpr, f"{{{W_NS}}}rFonts")
            ascii_font = FONT_CN if has_cjk else FONT_MATH
            rfonts.set(f"{{{W_NS}}}ascii", ascii_font)
            rfonts.set(f"{{{W_NS}}}hAnsi", ascii_font)
            rfonts.set(f"{{{W_NS}}}eastAsia", FONT_CN)
            rfonts.set(f"{{{W_NS}}}cs", FONT_MATH)
            insert_idx = 1 if r.find(f"{{{M_NS}}}rPr") is not None else 0
            r.insert(insert_idx, wrpr)


def set_run_font(run, name=FONT_CN, size=10.5, bold=False, color=INK):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    run.font.size = Pt(size)
    run.bold = bold
    run.font.color.rgb = color


def load_math(md_text):
    """Convert this report's LaTeX to editable Word equations in one Pandoc call."""
    formulas = list(dict.fromkeys(re.findall(r"\$\$.*?\$\$|\$[^\n$]+\$", md_text)))
    if not formulas:
        return {}
    result = subprocess.run(
        ["pandoc", "-f", "markdown", "-t", "docx", "-o", "-"],
        input="\n\n".join(formulas).encode("utf-8"), capture_output=True, check=True,
    )
    with ZipFile(BytesIO(result.stdout)) as archive:
        xml = etree.fromstring(archive.read("word/document.xml"))
    equations = xml.findall(".//{*}oMath")
    if len(equations) != len(formulas):
        raise ValueError("Incomplete conversion of report formulas")
    for eq in equations:
        fix_omath(eq)
    return dict(zip(formulas, equations))


def add_inline(p, text, size, color, bold=False):
    pattern = r"(\*\*.*?\*\*|`[^`]+`|\$\$.*?\$\$|\$[^$]+\$)" if not bold else r"(`[^`]+`|\$\$.*?\$\$|\$[^$]+\$)"
    for tok in re.split(pattern, text):
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            add_inline(p, tok[2:-2], size, color, True)
        elif tok in equations:
            p._p.append(deepcopy(equations[tok]))
        elif tok.startswith("`") and tok.endswith("`"):
            set_run_font(p.add_run(tok[1:-1]), FONT_MONO, max(size - .6, 8.5), bold, BLUE)
        else:
            set_run_font(p.add_run(re.sub(r"\*([^*]+)\*", r"\1", tok)), size=size, bold=bold, color=color)


def add_rich_paragraph(doc, text, size=10.5, color=INK, space_after=5, left_indent=0.0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.line_spacing = Pt(16.2 if size >= 10 else 14)
    pf.left_indent = Inches(left_indent)
    if text.startswith("$$"):
        pf.line_spacing = 1.05
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif "$" in text:
        pf.line_spacing = 1.08
    add_inline(p, text, size, color)
    return p


# Relative widths for the report's more densely populated tables.
TABLE_SIZES = {
    "关键结果": [23, 45, 32],
    "正确数": [9, 15, 12, 14, 11, 13, 13, 13],
    "A": [8, 6, 6, 6, 8, 8, 8, 13, 37],
    "T*": [10, 10, 12, 21, 23, 24],
    "λ": [12, 8, 15, 15, 13, 21, 16],
    "策略": [13, 21, 15, 17, 17, 17],
    "总准确率差（pp）": [13, 21, 23, 23, 20],
    "种子 42": [11, 12, 12, 12, 18, 18, 17],
    "正确编号": [16, 17, 16, 30, 21],
    "原表 ↑": [18, 13, 13, 13, 16, 14, 13],
    "种子": [18, 9, 12, 12, 12, 14, 12, 11],
    "项目内路径": [16, 50, 34],
    "姓名": [12, 16, 17, 40, 15],
}


def add_table(doc, rows: list[list[str]]):
    ncols = len(rows[0])
    if any(len(row) != ncols for row in rows):
        raise ValueError(f"Inconsistent row lengths: {rows[0]}")
    tbl = doc.add_table(rows=len(rows), cols=ncols)
    tbl.autofit = False
    widths = TABLE_SIZES.get(rows[0][1].strip(), [1] * ncols)
    for col, pct in zip(tbl.columns, widths):
        col.width = Inches(6.6 * pct / sum(widths))
    for i, row in enumerate(rows):
        tr = tbl.rows[i]._tr.get_or_add_trPr()
        tr.append(OxmlElement("w:cantSplit"))
        if not i:
            tr.append(OxmlElement("w:tblHeader"))
        for j, cell in enumerate(tbl.rows[i].cells):
            cell.width = tbl.columns[j].width
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            val = row[j].strip()
            bg = OxmlElement("w:shd")
            bg.set(qn("w:fill"), "155A80" if not i else ("EAF3F8" if i % 2 else "F7F9FB"))
            cell._tc.get_or_add_tcPr().append(bg)
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.space_before = pf.space_after = Pt(2.2)
            pf.line_spacing = Pt(12.7)
            pf.keep_with_next = i < len(rows) - 1
            if ncols != 3 or not j:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            clean = val.replace("**", "").replace("`", "").replace("*[待填]*", "[待填]")
            set_run_font(p.add_run(clean), size=8.7 if ncols > 6 or ncols == 3 else 9,
                         bold=(i == 0 or "**" in val), color=INK if i else RGBColor.from_string("FFFFFF"))
    space = doc.add_paragraph().paragraph_format
    space.space_after = Pt(0)
    space.line_spacing = Pt(5)


def build_docx(md_text: str):
    global equations
    equations = load_math(md_text)
    doc = Document()
    doc.styles["Normal"].font.size = Pt(10)
    doc.styles["Normal"].paragraph_format.space_after = Pt(0)
    doc.styles["Normal"].paragraph_format.line_spacing = 1.0
    for sec in doc.sections:
        sec.page_width = Inches(8.3)
        sec.page_height = Inches(11.7)
        sec.header_distance = sec.footer_distance = Inches(.38)
        footer = sec.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        set_run_font(footer.add_run("自然语言处理    /    结构化决策与后训练优化          "), size=8, color=SUB)
        page = OxmlElement("w:fldSimple")
        page.set(qn("w:instr"), "PAGE")
        footer._p.append(page)
        sec.top_margin = Inches(0.74)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    lines = md_text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        s = line.strip()

        if not s or s == "---":
            i += 1
            continue

        # Code block (pseudocode)
        if s.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(6)
            p.paragraph_format.line_spacing = Pt(12.5)
            p.paragraph_format.keep_together = True
            r = p.add_run("\n".join(block))
            set_run_font(r, name=FONT_MONO, size=8.5, color=INK)
            i += 1
            continue

        # Markdown table
        if s.startswith("|") and s.endswith("|"):
            tbl_rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                raw = [c for c in lines[i].strip().strip("|").split("|")]
                # Skip separator row (---)
                if not all(re.fullmatch(r"[\s:\-]+", c) for c in raw):
                    tbl_rows.append(raw)
                i += 1
            add_table(doc, tbl_rows)
            continue

        # Image embed ![caption](path)
        m_img = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", s)
        if m_img:
            cap, rel = m_img.group(1), m_img.group(2)
            img_path = (REPORT_DIR / rel).resolve()
            if not img_path.is_file():
                img_path = (ROOT / rel).resolve()
            if img_path.is_file():
                pic_p = doc.add_paragraph()
                pic_p.paragraph_format.keep_with_next = True
                pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pic_p.paragraph_format.space_before = Pt(6)
                pic_p.paragraph_format.space_after = Pt(2)
                width = {"stage2_multiseed": 5.25, "stage2_hard_negatives": 5.8,
                         "training": 5.9, "ablation": 6.0, "reliability": 6.25}.get(img_path.stem, 6.5)
                pic_p.add_run().add_picture(str(img_path), width=Inches(width))
                cp = doc.add_paragraph()
                cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                cp.paragraph_format.space_after = Pt(8)
                rc = cp.add_run(cap)
                set_run_font(rc, size=9.0, color=SUB)
            else:
                raise FileNotFoundError(img_path)
            i += 1
            continue

        # Headings
        if s.startswith("# "):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(10)
            r = p.add_run(s[2:].strip())
            set_run_font(r, size=14.5, bold=True, color=INK)
        elif s.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(12)
            p.paragraph_format.space_after = Pt(5)
            r = p.add_run(s[3:].strip())
            set_run_font(r, size=13.5, bold=True, color=BLUE)
        elif s.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(8)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run(s[4:].strip())
            set_run_font(r, size=11.5, bold=True, color=INK)
        elif s.startswith("#### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(3)
            r = p.add_run(s[5:].strip())
            set_run_font(r, size=10.5, bold=True, color=SUB)
        elif s.startswith("> "):
            add_rich_paragraph(doc, s[2:].strip(), size=9.3, color=SUB, space_after=4, left_indent=0.2)
        elif s.startswith("- ") or re.match(r"^\d+\.\s+", s):
            add_rich_paragraph(doc, s, size=10.0, space_after=3, left_indent=0.2)
        else:
            add_rich_paragraph(doc, s, size=10.2, space_after=4)
        if s.startswith("#"):
            pf = p.paragraph_format
            pf.keep_with_next = True
            pf.keep_together = True
            if s.startswith(("## 2.", "### 2.3 ", "### 2.4 ", "## 3.", "## 4.", "### 4.2 ",
                             "### 4.3 ", "### 5.2 ", "### 5.3 ", "### 5.4 ", "### 5.5 ", "## 6.", "### 6.2 ", "### 6.3 ",
                             "### 6.4 ", "## 7.", "## 8.", "### 附录 A", "### 附录：小组")):
                pf.page_break_before = True
                pf.space_before = Pt(0)
        i += 1

    doc.save(str(DOCX_PATH))
    print(f"Saved Word report: {DOCX_PATH} ({DOCX_PATH.stat().st_size:,} bytes)")


def build_txt(md_text: str):
    # Clean plain text version for plagiarism & AI check
    text = re.sub(r"^```[a-zA-Z0-9_-]*\s*$", "", md_text, flags=re.MULTILINE)
    text = re.sub(r"!\[(.*?)\]\(.*?\)", r"[\1]", text)
    text = re.sub(r"^#{1,4}\s*", "", text, flags=re.MULTILINE)
    text = re.sub(r"^>\s?", "", text, flags=re.MULTILINE)
    text = text.replace("**", "").replace("`", "").replace("*[待填]*", "[待填]")
    text = re.sub(r"\*([A-Za-z][^*\n]+)\*", r"\1", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    TXT_PATH.write_text(text.strip() + "\n", encoding="utf-8")
    print(f"Saved plain-text report: {TXT_PATH} ({TXT_PATH.stat().st_size:,} bytes)")


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    build_docx(md_text)
    build_txt(md_text)


if __name__ == "__main__":
    main()
