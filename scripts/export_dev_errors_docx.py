"""Export dev error table to Word (.docx) with full Arabic text."""
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Pt, Cm
from docx.oxml.ns import qn

sys.path.insert(0, str(Path(__file__).parent.parent))


from docx.oxml import OxmlElement


def set_paragraph_rtl(paragraph):
    p_pr = paragraph._element.get_or_add_pPr()
    bidi = OxmlElement("w:bidi")
    bidi.set(qn("w:val"), "1")
    p_pr.append(bidi)


def set_cell_rtl(cell, text: str, bold: bool = False, size: int = 11):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    set_paragraph_rtl(p)
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = "Arial"
    run._element.rPr.rFonts.set(qn("w:ascii"), "Arial")
    run._element.rPr.rFonts.set(qn("w:hAnsi"), "Arial")
    run._element.rPr.rFonts.set(qn("w:cs"), "Arial")
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")


def main():
    root = Path(__file__).parent.parent
    texts = {r["id"]: r["text"] for r in json.load(open(root / "data/dev.json", encoding="utf-8"))}
    gold = {r["id"]: r for r in json.load(open(root / "data/dev_gold.json", encoding="utf-8"))}
    pred = {r["id"]: r for r in json.load(open(root / "outputs/dev_predictions.json", encoding="utf-8"))}

    errors = []
    for gid in sorted(gold.keys()):
        g, p = gold[gid], pred[gid]
        if g["specific_genre"] != p["specific_genre"]:
            errors.append({
                "id": gid,
                "text": texts[gid],
                "pred": p["specific_genre"],
                "gold": g["specific_genre"],
            })

    out = root / "outputs/dev_errors_table.docx"
    out_alt = root / "outputs/جدول_أخطاء_dev.docx"
    out.parent.mkdir(parents=True, exist_ok=True)

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(29.7)
    section.page_height = Cm(21.0)
    section.left_margin = Cm(1.5)
    section.right_margin = Cm(1.5)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    t_run = title.add_run("جدول أخطاء SynAnchor على بيانات dev (14 عينة)")
    t_run.bold = True
    t_run.font.size = Pt(16)
    t_run.font.name = "Arial"

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    s_run = subtitle.add_run("AraGenre 2026 — تقييم dev مع gold labels")
    s_run.font.size = Pt(11)
    s_run.font.name = "Arial"

    doc.add_paragraph()

    headers = ["#", "ID", "النص (كامل)", "التوقع", "الصح"]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    widths = [Cm(1.0), Cm(2.8), Cm(14.0), Cm(4.5), Cm(4.5)]
    for i, h in enumerate(headers):
        set_cell_rtl(table.rows[0].cells[i], h, bold=True, size=12)
        table.rows[0].cells[i].width = widths[i]

    for idx, row in enumerate(errors, start=1):
        cells = table.add_row().cells
        values = [str(idx), row["id"], row["text"], row["pred"], row["gold"]]
        for i, val in enumerate(values):
            set_cell_rtl(cells[i], val, bold=(i == 0), size=11)
            cells[i].width = widths[i]

    note = doc.add_paragraph()
    note.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    n_run = note.add_run(
        f"إجمالي الأخطاء: {len(errors)} من 110 عينة | الدقة: {((110 - len(errors)) / 110) * 100:.1f}%"
    )
    n_run.font.size = Pt(10)
    n_run.font.name = "Arial"

    doc.save(out)
    doc.save(out_alt)
    print(f"Saved -> {out}")
    print(f"Saved -> {out_alt}")


if __name__ == "__main__":
    main()
