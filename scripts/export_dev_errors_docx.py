"""Export dev error table to Word-compatible formats with full Arabic text."""
import html
import json
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Cm

sys.path.insert(0, str(Path(__file__).parent.parent))


def load_errors(root: Path) -> list[dict]:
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
    return errors


def write_docx(errors: list[dict], out: Path) -> None:
    """Minimal python-docx export — avoids custom OOXML that breaks Microsoft Word."""
    doc = Document()
    section = doc.sections[0]
    section.orientation = 1  # landscape via python-docx: need enum
    from docx.enum.section import WD_ORIENT
    section.orientation = WD_ORIENT.LANDSCAPE
    section.page_width, section.page_height = section.page_height, section.page_width
    section.left_margin = Cm(1.5)
    section.right_margin = Cm(1.5)

    title = doc.add_paragraph("جدول أخطاء SynAnchor على بيانات dev (14 عينة)")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for run in title.runs:
        run.bold = True
        run.font.size = Pt(16)

    sub = doc.add_paragraph("AraGenre 2026 — النص كامل")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER

    headers = ["#", "ID", "النص (كامل)", "التوقع", "الصح"]
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"

    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = p.add_run(h)
        r.bold = True
        r.font.size = Pt(12)

    for idx, row in enumerate(errors, start=1):
        cells = table.add_row().cells
        values = [str(idx), row["id"], row["text"], row["pred"], row["gold"]]
        for i, val in enumerate(values):
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            r = p.add_run(val)
            r.font.size = Pt(11)

    note = doc.add_paragraph(
        f"إجمالي الأخطاء: {len(errors)} من 110 | الدقة: {((110 - len(errors)) / 110) * 100:.1f}%"
    )
    note.alignment = WD_ALIGN_PARAGRAPH.RIGHT

    doc.save(out)


def write_word_html(errors: list[dict], out: Path) -> None:
    """HTML saved as .doc — opens reliably in Microsoft Word."""
    rows = []
    for idx, row in enumerate(errors, start=1):
        rows.append(
            "<tr>"
            f"<td>{idx}</td>"
            f"<td>{html.escape(row['id'])}</td>"
            f"<td>{html.escape(row['text'])}</td>"
            f"<td>{html.escape(row['pred'])}</td>"
            f"<td>{html.escape(row['gold'])}</td>"
            "</tr>"
        )

    body = f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="utf-8">
  <title>جدول أخطاء dev</title>
  <style>
    body {{ font-family: Arial, sans-serif; direction: rtl; }}
    h1, h2 {{ text-align: center; }}
    table {{ border-collapse: collapse; width: 100%; table-layout: fixed; }}
    th, td {{ border: 1px solid #000; padding: 8px; vertical-align: top; text-align: right; }}
    th {{ background: #f0f0f0; }}
    col.c-num {{ width: 4%; }}
    col.c-id {{ width: 10%; }}
    col.c-text {{ width: 52%; }}
    col.c-pred {{ width: 17%; }}
    col.c-gold {{ width: 17%; }}
  </style>
</head>
<body>
  <h1>جدول أخطاء SynAnchor على بيانات dev (14 عينة)</h1>
  <h2>AraGenre 2026 — النص كامل</h2>
  <table>
    <colgroup>
      <col class="c-num"><col class="c-id"><col class="c-text"><col class="c-pred"><col class="c-gold">
    </colgroup>
    <thead>
      <tr>
        <th>#</th><th>ID</th><th>النص (كامل)</th><th>التوقع</th><th>الصح</th>
      </tr>
    </thead>
    <tbody>
      {''.join(rows)}
    </tbody>
  </table>
  <p>إجمالي الأخطاء: {len(errors)} من 110 | الدقة: {((110 - len(errors)) / 110) * 100:.1f}%</p>
</body>
</html>"""
    out.write_text(body, encoding="utf-8")


def validate_docx(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as z:
            if z.testzip() is not None:
                return False
            xml = z.read("word/document.xml").decode("utf-8")
            if "<w:r/>" in xml:
                return False
        Document(path)
        return True
    except Exception:
        return False


def main():
    root = Path(__file__).parent.parent
    errors = load_errors(root)
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    docx_path = out_dir / "dev_errors_table.docx"
    html_doc_path = out_dir / "dev_errors_table.doc"
    arabic_docx_path = out_dir / "جدول_أخطاء_dev.docx"
    arabic_doc_path = out_dir / "جدول_أخطاء_dev.doc"

    write_docx(errors, docx_path)
    write_docx(errors, arabic_docx_path)
    write_word_html(errors, html_doc_path)
    write_word_html(errors, arabic_doc_path)

    ok = validate_docx(docx_path)
    print(f"Saved -> {docx_path} (valid={ok})")
    print(f"Saved -> {arabic_docx_path}")
    print(f"Saved -> {html_doc_path}  (Word HTML fallback — use if .docx fails)")
    print(f"Saved -> {arabic_doc_path}")


if __name__ == "__main__":
    main()
