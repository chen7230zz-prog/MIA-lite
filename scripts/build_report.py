#!/usr/bin/env python
"""Build the process report deliverables: DOCX/PDF/HTML, XLSX, copies, audit sample.

The report source is ``reports/论文.md`` (written from the generated tables
and digest).  This script never invents numbers: it only converts, packages and
copies artefacts that already exist.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from pdf_utils import html_to_pdf

EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

REPORT_CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
:root { --ink:#16221c; --muted:#5c6b63; --green:#166b4e; --cream:#f7f5ef; --line:#dbe4dd; --accent:#c08457; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", "Microsoft YaHei", "PingFang SC", Arial, sans-serif;
       color: var(--ink); line-height: 1.72; font-size: 10.6pt; max-width: 820px; margin: 0 auto;
       padding: 28px 30px 50px; background: #fff; }
h1 { font-family: "Georgia", "Noto Serif SC", "Songti SC", serif; font-size: 23pt; color: #0f3d2e;
     line-height: 1.3; margin: 0 0 8px; border-bottom: 3px solid #166b4e; padding-bottom: 12px; }
h2 { font-family: "Georgia", "Noto Serif SC", "Songti SC", serif; font-size: 15pt; color: #0f3d2e;
     margin: 28px 0 10px; border-left: 5px solid #c08457; padding-left: 10px; page-break-after: avoid; }
h3 { font-size: 11.6pt; color: #1d4e3d; margin: 18px 0 7px; page-break-after: avoid; }
h4 { font-size: 10.8pt; color: #2c4638; margin: 14px 0 5px; }
p { margin: 7px 0; text-align: justify; }
a { color: #166b4e; text-decoration: none; }
code { background: #eef3ef; padding: 1px 5px; border-radius: 4px; font-family: Consolas, monospace; font-size: 9pt; }
pre { background: #0f1d18; color: #d9efe5; padding: 12px 14px; border-radius: 8px; font-size: 8.6pt;
      line-height: 1.5; overflow-x: auto; page-break-inside: avoid; }
pre code { background: transparent; color: inherit; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 10px 0 14px; font-size: 8.4pt; page-break-inside: avoid; }
th { background: #eef5f0; color: #1c3a2d; text-align: left; padding: 6px 7px; border-bottom: 1.4px solid #b9d2c2; }
td { padding: 5px 7px; border-bottom: 0.7px solid #e3ebe6; vertical-align: top; }
tr:nth-child(even) td { background: #fafcfa; }
blockquote { margin: 12px 0; padding: 10px 14px; background: #f7f5ef; border-left: 4px solid #c08457;
             color: #405148; font-size: 9.8pt; }
figure { margin: 16px 0; text-align: center; page-break-inside: avoid; }
figure img { max-width: 100%; border: 1px solid #e0e8e2; border-radius: 6px; }
figcaption, .caption { color: var(--muted); font-size: 8.8pt; margin-top: 5px; }
hr { border: none; border-top: 1px solid #dbe4dd; margin: 24px 0; }
ul, ol { padding-left: 22px; }
li { margin: 3px 0; }
.small { font-size: 9pt; color: var(--muted); }
strong { color: #10271f; }
@media print {
  body { max-width: none; padding: 0; font-size: 10.2pt; }
  h2 { page-break-before: auto; }
  table { font-size: 8pt; }
  figure img { max-height: 155mm; object-fit: contain; }
}
"""


def _copy(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return True


def copy_assets() -> None:
    reports = ROOT / "reports"
    fig_src = ROOT / "results" / "figures"
    fig_dst = reports / "figures"
    if fig_src.exists():
        fig_dst.mkdir(parents=True, exist_ok=True)
        for p in fig_src.glob("*.png"):
            shutil.copyfile(p, fig_dst / p.name)
    for src, dst in [
        (ROOT / "docs" / "00_项目清单.md", reports / "项目清单.md"),
        (ROOT / "docs" / "03_标注手册.md", reports / "标注手册.md"),
        (ROOT / "docs" / "06_质量与复现清单.md", reports / "质量与复现清单.md"),
    ]:
        _copy(src, dst)


def markdown_to_html(md_path: Path, html_path: Path) -> str:
    import markdown

    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(
        text,
        extensions=["tables", "fenced_code", "sane_lists", "toc", "attr_list"],
    )
    html = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MemAudit-Lite：面向对话记忆筛选过程的轻量级可观测工具</title>
<style>{REPORT_CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    html_path.write_text(html, encoding="utf-8")
    return html


def build_reference_docx(path: Path) -> bool:
    """Create a pandoc reference DOCX with Chinese-friendly fonts."""
    try:
        import pypandoc
        from docx import Document
        from docx.oxml.ns import qn
        from docx.shared import Mm, Pt

        path.parent.mkdir(parents=True, exist_ok=True)
        pypandoc.convert_text("", "docx", format="markdown", outputfile=str(path))
        doc = Document(str(path))
        for section in doc.sections:
            section.page_width = Mm(210)
            section.page_height = Mm(297)
            section.left_margin = Mm(18)
            section.right_margin = Mm(18)
            section.top_margin = Mm(18)
            section.bottom_margin = Mm(20)
        for style_name in ["Normal", "Body Text", "First Paragraph", "Compact"]:
            try:
                st = doc.styles[style_name]
                st.font.name = "Times New Roman"
                st.font.size = Pt(10.5)
                st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
                st.paragraph_format.line_spacing = 1.35
                st.paragraph_format.space_after = Pt(4)
            except Exception:
                continue
        for style_name, size in [("Title", 22), ("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)]:
            try:
                st = doc.styles[style_name]
                st.font.name = "Times New Roman"
                st.font.size = Pt(size)
                st.font.bold = True
                st.font.color.rgb = None
                if st.element.rPr is not None:
                    st.element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
            except Exception:
                continue
        doc.save(str(path))
        return True
    except Exception as exc:
        print("reference docx failed:", exc)
        return False


def markdown_to_docx(md_path: Path, docx_path: Path, ref_path: Path) -> bool:
    try:
        import pypandoc

        extra = ["--resource-path=" + str(md_path.parent)]
        if ref_path.exists():
            extra += ["--reference-doc=" + str(ref_path)]
        pypandoc.convert_file(
            str(md_path),
            "docx",
            outputfile=str(docx_path),
            extra_args=extra,
        )
        return docx_path.exists() and docx_path.stat().st_size > 5000
    except Exception as exc:
        print("docx conversion failed:", exc)
        return False


def build_xlsx(out_path: Path) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    reports = ROOT / "reports"
    results = ROOT / "results"
    sheets: dict[str, pd.DataFrame] = {}
    mappings = {
        "T02_Main_B200": results / "tables" / "t02_main_b200.md",
    }
    csvs = {
        "Main_Summary": results / "main" / "main_summary.csv",
        "Main_PerQuery": results / "main" / "per_query.csv",
        "Budget_Summary": results / "main" / "budget_summary.csv",
        "K_Sensitivity": results / "main" / "k_sensitivity.csv",
        "Fold_Params": results / "main" / "fold_params.csv",
        "DP_PerQuery": results / "main" / "dp_reference_per_query.csv",
        "Ablation_Grid": results / "ablation" / "grid_summary.csv",
        "Ablation_Controls": results / "ablation" / "controls.csv",
        "Keyword_Variants": results / "ablation" / "keyword_variants.csv",
        "Wilcoxon_Primary": results / "stats" / "wilcoxon_primary.csv",
        "Bootstrap_CI": results / "stats" / "bootstrap_ci_primary.csv",
        "Wilcoxon_Budget": results / "stats" / "wilcoxon_budget.csv",
        "Cost_Summary": results / "cost" / "cost_summary.csv",
        "Cost_Runs": results / "cost" / "cost_runs.csv",
        "Fullpool_Summary": results / "fullpool" / "fullpool_summary.csv",
    }
    for name, path in csvs.items():
        if path.exists():
            df = pd.read_csv(path)
            if name == "Main_PerQuery" and len(df) > 5000:
                df = df  # keep full for auditability
            sheets[name] = df
    # Benchmark summary sheet
    stats_path = ROOT / "data" / "processed" / "benchmark_stats.json"
    if stats_path.exists():
        s = json.loads(stats_path.read_text(encoding="utf-8"))
        rows = []
        for d, v in s.get("sampling", {}).items():
            primary = s.get("primary", {}).get("label_distribution_by_dataset", {}).get(d, {})
            pools = s.get("candidate_pool", {}).get("per_dataset", {}).get(d, {})
            rows.append(
                {
                    "dataset": d,
                    "n_queries": s.get("counts", {}).get("queries_by_dataset", {}).get(d),
                    "primary_pairs": sum(primary.values()) if primary else None,
                    "primary_label0": primary.get("0"),
                    "primary_label1": primary.get("1"),
                    "primary_label2": primary.get("2"),
                    "pool_min": pools.get("min"),
                    "pool_mean": pools.get("mean"),
                    "pool_max": pools.get("max"),
                }
            )
        if rows:
            sheets["Dataset_Composition"] = pd.DataFrame(rows)
        sheets["Benchmark_Counts"] = pd.DataFrame(
            [{"metric": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v} for k, v in s.get("counts", {}).items()]
        )
    # Test summary
    test_json = results / "report" / "test_summary.json"
    if test_json.exists():
        t = json.loads(test_json.read_text(encoding="utf-8"))
        sheets["Test_Summary"] = pd.DataFrame([t])
    # UI leaderboard
    ui = results / "dashboard.json"
    if ui.exists():
        try:
            u = json.loads(ui.read_text(encoding="utf-8"))
            lb = u.get("leaderboard", [])
            if lb:
                rows = []
                for r in lb:
                    row = {"rank": r.get("rank"), "method": r.get("method"), "label": r.get("label"), "n": r.get("n")}
                    for m in ["ndcg", "recall", "precision", "utilization", "e_rel", "i_irr"]:
                        row[m] = r.get(m)
                        row[m + "_std"] = r.get(m + "_std")
                    rows.append(row)
                sheets["Leaderboard"] = pd.DataFrame(rows)
        except Exception:
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for name, df in sheets.items():
            sheet_name = name[:31]
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            ws = writer.sheets[sheet_name]
            ws.freeze_panes = "A2"
            header_fill = PatternFill("solid", fgColor="166B4E")
            for cell in ws[1]:
                cell.fill = header_fill
                cell.font = Font(color="FFFFFF", bold=True, size=10)
                cell.alignment = Alignment(vertical="center", wrap_text=True)
            # Column widths (bounded)
            for idx, col in enumerate(df.columns[:40], start=1):
                width = min(48, max(10, min(42, len(str(col)) + 2)))
                if len(df) > 0:
                    try:
                        sample = df[col].astype(str).head(100)
                        width = min(52, max(width, int(sample.str.len().quantile(0.9)) + 2))
                    except Exception:
                        pass
                ws.column_dimensions[get_column_letter(idx)].width = width
            ws.row_dimensions[1].height = 28
    print(f"xlsx written: {out_path} ({len(sheets)} sheets)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", default=str(ROOT / "reports" / "论文.md"))
    parser.add_argument("--skip-pdf", action="store_true")
    parser.add_argument("--skip-docx", action="store_true")
    args = parser.parse_args()
    reports = ROOT / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    copy_assets()

    # Test summary from junit if present
    junit = ROOT / "results" / "report" / "junit.xml"
    if junit.exists():
        try:
            import xml.etree.ElementTree as ET

            tree = ET.parse(junit)
            root = tree.getroot()
            suites = root.findall(".//testsuite") if root.tag == "testsuites" else [root]
            tests = sum(int(s.get("tests", 0)) for s in suites)
            failures = sum(int(s.get("failures", 0)) for s in suites)
            errors = sum(int(s.get("errors", 0)) for s in suites)
            skipped = sum(int(s.get("skipped", 0)) for s in suites)
            tsec = sum(float(s.get("time", 0)) for s in suites)
            summary = {
                "tests": tests,
                "failures": failures,
                "errors": errors,
                "skipped": skipped,
                "passed": tests - failures - errors - skipped,
                "time_seconds": round(tsec, 2),
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "source": "results/report/junit.xml",
            }
            (ROOT / "results" / "report" / "test_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception as exc:
            print("junit parse failed:", exc)

    build_xlsx(reports / "实验数据汇总.xlsx")

    md_path = Path(args.md)
    if not md_path.exists():
        print(f"report markdown not found: {md_path}")
        return 1
    html_path = reports / "论文.html"
    markdown_to_html(md_path, html_path)
    print(f"html written: {html_path}")
    if not args.skip_pdf:
        pdf_path = reports / "论文.pdf"
        ok = html_to_pdf(html_path, pdf_path)
        print(f"pdf: {ok} ({pdf_path.stat().st_size if pdf_path.exists() else 0} bytes)")
    if not args.skip_docx:
        ref = reports / "_reference.docx"
        build_reference_docx(ref)
        ok = markdown_to_docx(md_path, reports / "论文.docx", ref)
        print(f"docx: {ok} ({(reports / '论文.docx').stat().st_size if (reports / '论文.docx').exists() else 0} bytes)")
    print("report build complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
