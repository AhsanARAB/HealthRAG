"""Build report.docx and report.pdf from report_template.md and the files in results/ and images/.

    python report/build_report.py        (needs pandoc, LibreOffice and python-docx)

Every number in a table comes from results/. Anything not measured yet is shown as "Pending".
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, IMG, OUT = ROOT / "results", ROOT / "images", ROOT / "report"
sys.path.insert(0, str(ROOT))
from src import project as P  # noqa: E402

METHOD = {"tfidf": "TF-IDF + cosine", "dense": "Dense K-NN (FAISS)", "kmeans": "K-means filtered"}
MODEL = {"bge": "BGE-small", "minilm": "MiniLM", "-": ""}
HEAD = {"recall@1": "Recall@1", "recall@3": "Recall@3", "recall@5": "Recall@5", "mrr": "MRR", "f1": "F1", "n": "Questions",
        "method": "Method", "size": "Chunk size", "model": "Model", "n_clusters": "Clusters", "n_probe": "Searched",
        "questions": "Question style", "threshold": "Threshold", "precision": "Precision", "recall": "Recall",
        "accuracy": "Accuracy", "rule": "Rule", "judge": "Judge", "answers_scored": "Answers", "faithfulness": "Faithfulness",
        "mean_correctness": "Mean correctness (1-5)", "fold": "Fold", "chosen_method": "Chosen method", "chosen_size": "Chunk size",
        "chosen_model": "Model", "train_recall@5": "Recall@5 on 4 folds", "heldout_recall@5": "Recall@5 on held-out fold",
        "heldout_mrr": "MRR on held-out fold", "system": "System", "answered (not NOT_FOUND)": "Share answered",
        "retrieval_s": "Retrieval (s)", "generation_s": "Generation (s)", "total_s": "Total (s)"}
TABLES = {
    "grid_search_dev": "Ten best settings and the best TF-IDF and K-means settings on the 240 answerable development questions",
    "cv_folds": "5-fold cross-validation of the model selection",
    "test_retrieval": "Retrieval on the 60 answerable test questions",
    "test_not_found": '"Not found" by the similarity threshold alone, 70 test questions',
    "test_not_found_final": 'Final "not found" decisions, 70 test questions',
    "test_answer_quality": "Answers on the 60 answerable test questions: with and without retrieval",
    "faithfulness_summary": "Faithfulness and correctness of 50 answers",
    "response_time": "Response time on the Colab GPU, 70 test questions",
}
counter = {"Table": 0, "Figure": 0}


def csv(name):
    p = RES / f"{name}.csv"
    return pd.read_csv(p) if p.exists() else None


def pending(what):
    return f"*Pending: {what}.*"


def numbered(kind, caption):
    counter[kind] += 1
    return f"{kind} {counter[kind]}. {caption}"


def md_table(df, digits=3):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{digits}f}")
        if c in ("method", "chosen_method"):
            df[c] = df[c].map(METHOD)
        if c in ("model", "chosen_model"):
            df[c] = df[c].map(MODEL)
        if c in ("n_clusters", "n_probe"):
            df[c] = df[c].replace(0, "")
    head = [HEAD.get(c, str(c)) for c in df.columns]
    return ("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n"
            + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in df.itertuples(index=False)))


def table(name):
    df = csv(name)
    if df is None:
        return pending(TABLES[name])
    if name == "grid_search_dev":
        df = df.sort_values(["recall@5", "mrr"], ascending=False)
        df = pd.concat([df.head(10), df[df.method == "tfidf"].head(1), df[df.method == "kmeans"].head(1)]).drop_duplicates()
        df = df[["method", "size", "model", "n_clusters", "n_probe", "recall@1", "recall@3", "recall@5", "mrr"]]
    if name == "cv_folds":
        df = df[["fold", "chosen_method", "chosen_size", "chosen_model", "train_recall@5", "heldout_recall@5", "heldout_mrr"]]
    if name == "response_time":
        df = df.rename(columns={df.columns[0]: "Statistic"})
        df = df[df.Statistic.isin(["mean", "50%", "max"])].replace({"50%": "median"})
    if name == "test_retrieval":
        df = df[["questions", "method", "n", "recall@1", "recall@3", "recall@5", "mrr"]].sort_values("questions", kind="stable")
    return f"**{numbered('Table', TABLES[name])}**\n\n" + md_table(df, 2 if name == "response_time" else 3)


def fig(name, caption):
    if not (IMG / f"{name}.png").exists():
        return pending(f"figure '{caption}'")
    return f"![{numbered('Figure', caption)}](../images/{name}.png){{width=85%}}"


def kmeans_figure():
    """Inertia and silhouette side by side (two scales, so two panels)."""
    k = csv("kmeans_k_scan")
    if k is None:
        return pending("K-means figure")
    fg, axes = plt.subplots(1, 2, figsize=(9, 3.3), dpi=170)
    for ax, col, title in zip(axes, ("inertia", "silhouette"), ("Inertia (elbow)", "Silhouette (cosine)")):
        ax.plot(k.k, k[col], "o-", color="#257de0", lw=2, ms=5)
        ax.set(xlabel="Number of clusters", title=title)
        ax.grid(color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(IMG / "10_kmeans_elbow_silhouette.png")
    return fig("10_kmeans_elbow_silhouette", "Choosing the number of K-means clusters (300-word chunks)")


def values():
    allqa, kb = pd.read_parquet(P.DATA / "medquad_all.parquet", columns=["qid"]), P.load_kb()
    per_topic = kb.groupby("focus").size()
    v = {"n_all": f"{len(allqa):,}", "n_kb": f"{len(kb):,}", "n_topics": f"{kb.focus.nunique():,}",
         "n_chunks": f"{len(pd.read_parquet(P.DATA / 'chunks_300.parquet', columns=['chunk_id'])):,}",
         "n_qtypes": kb.qtype.nunique(), "ans_median": f"{kb.answer_words.median():.0f}", "ans_max": f"{kb.answer_words.max():,}",
         "n_single": int((per_topic == 1).sum())}
    cfg_path = P.MODELS / "config.json"
    if cfg_path.exists():
        c = json.loads(cfg_path.read_text())
        v["selected_config"] = (
            f"**Selected settings.** {METHOD[c['default_method']]} with {c['embedding_model'].split('/')[-1]}, {c['chunk_size']}-word "
            f"chunks and top-k {c['top_k']}. K-means uses {c['n_clusters']} clusters and searches the nearest {c['n_probe']}. "
            '"Not found" thresholds: ' + ", ".join(f"{METHOD[k]} {t:.3f}" for k, t in c["thresholds"].items()) + ".")
    tr, nf, fs, rt = (csv(n) for n in ("test_retrieval", "test_not_found_final", "faithfulness_summary", "response_time"))
    rows = []
    if tr is not None:
        r = tr.set_index(["method", "questions"])
        best = tr[tr.questions == "all"].sort_values("recall@5", ascending=False).iloc[0]
        gain = 100 * (r.loc[("dense", "paraphrase"), "recall@5"] - r.loc[("tfidf", "paraphrase"), "recall@5"])
        rows += [("Recall@5, answerable questions", "at least 0.80", f"{best['recall@5']:.3f}", best["recall@5"] >= .8),
                 ("MRR", "at least 0.60", f"{best.mrr:.3f}", best.mrr >= .6),
                 ("Dense vs TF-IDF, Recall@5 on paraphrased questions", "at least +10 points", f"{gain:+.1f} points", gain >= 10)]
    mr = csv("manual_review_summary")
    if fs is not None:
        rows.append(("Faithfulness of 50 answers (scored by a second model)", "at least 85%", f"{fs.faithfulness[0]:.0%}" + (f" (manual review: {mr.share_supported[0]:.0%} of {mr.answers_reviewed[0]})" if mr is not None else ""), fs.faithfulness[0] >= .85))
    if nf is not None:
        rows.append(('"Not found" F1', "at least 0.80", f"{nf.f1[0]:.3f}", nf.f1[0] >= .8))
    if rt is not None:
        t = float(rt.set_index(rt.columns[0]).loc["mean", "total_s"])
        live = ROOT / "report" / "live_time.txt"
        shown = live.read_text().strip() if live.exists() else None
        rows.append(("Average response time", "under 10 s on the live app",
                     f"{float(shown):.1f} s live; {t:.1f} s on Colab" if shown else f"{t:.1f} s on Colab", float(shown or t) < 10))
    v["targets"] = (f"**{numbered('Table', 'Results against the targets set in the proposal')}**\n\n| Measure | Target | Result | Met |\n|---|---|---|---|\n"
                    + "".join(f"| {a} | {b} | {c} | {'Yes' if m else 'No'} |\n" for a, b, c, m in rows)) if rows else pending("targets")
    url = OUT / "app_url.txt"
    v["app_url"] = url.read_text().strip() if url.exists() else pending("public URL")
    return v


def style_docx(path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor
    d = Document(path)
    for s in d.sections:
        s.page_width, s.page_height = Cm(21), Cm(29.7)
        s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(2.3)
        p = s.footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
            run = p.add_run()
            el = OxmlElement("w:fldChar" if kind else "w:instrText")
            if kind:
                el.set(qn("w:fldCharType"), kind)
            else:
                el.text = text
            run._r.append(el)
    for st in d.styles:
        if st.type == 1 and getattr(st, "font", None) is not None and st.name != "Source Code":
            st.font.name = "Calibri"
            rpr = st.element.get_or_add_rPr()
            fonts = rpr.find(qn("w:rFonts"))
            for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
                if fonts is not None and fonts.get(qn(a)) is not None:
                    del fonts.attrib[qn(a)]
            if st.name.startswith("Heading") or st.name in ("Title", "TOC Heading"):
                st.font.color.rgb = RGBColor(0x1F, 0x2A, 0x44)
    sizes = {"Normal": 11, "Body Text": 11, "First Paragraph": 11, "Compact": 10, "Heading 1": 17, "Heading 2": 13}
    for st in d.styles:
        if st.name in sizes:
            st.font.size = Pt(sizes[st.name])
    for t in d.tables:
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        pr = t._tbl.tblPr
        b = OxmlElement("w:tblBorders")
        for side in ("top", "bottom", "insideH"):
            e = OxmlElement(f"w:{side}")
            for k, val in (("val", "single"), ("sz", "4"), ("space", "0"), ("color", "BFC5D2")):
                e.set(qn(f"w:{k}"), val)
            b.append(e)
        pr.append(b)
        for i, row in enumerate(t.rows):
            no_split = OxmlElement("w:cantSplit")
            row._tr.get_or_add_trPr().append(no_split)
            for cell in row.cells:
                for p in cell.paragraphs:
                    p.paragraph_format.space_before = p.paragraph_format.space_after = Pt(2)
                    p.paragraph_format.keep_with_next = i < len(t.rows) - 1 and len(t.rows) < 14
                    for r in p.runs:
                        r.font.size = Pt(9.5)
                        r.font.bold = r.font.bold or i == 0
                if i == 0:
                    sh = OxmlElement("w:shd")
                    for k, val in (("val", "clear"), ("color", "auto"), ("fill", "E9EDF5")):
                        sh.set(qn(f"w:{k}"), val)
                    cell._tc.get_or_add_tcPr().append(sh)
    for p in d.paragraphs:
        if p.style.name == "Captioned Figure":
            p.alignment, p.paragraph_format.keep_with_next = WD_ALIGN_PARAGRAPH.CENTER, True
        if p.style.name == "Image Caption":
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for r in p.runs:
                r.font.size, r.font.italic = Pt(9.5), False
        if re.match(r"Table \d+\. ", p.text):
            p.paragraph_format.keep_with_next = True
    d.save(path)


UPDATE_TOC = '''
import sys, uno, time
from com.sun.star.beans import PropertyValue
def prop(n, v):
    p = PropertyValue(); p.Name = n; p.Value = v; return p
ctx = uno.getComponentContext()
res = ctx.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", ctx)
for _ in range(60):
    try:
        c = res.resolve("uno:socket,host=localhost,port=2002;urp;StarOffice.ComponentContext"); break
    except Exception: time.sleep(0.5)
desk = c.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", c)
doc = desk.loadComponentFromURL("file://" + sys.argv[1], "_blank", 0, (prop("Hidden", True),))
for _ in range(2):
    for i in range(doc.DocumentIndexes.Count): doc.DocumentIndexes.getByIndex(i).update()
styles = doc.StyleFamilies.getByName("ParagraphStyles")
for n in ("Contents 1", "Contents 2"):
    styles.getByName(n).ParaTopMargin = 0; styles.getByName(n).ParaBottomMargin = 60
for i in range(doc.DocumentIndexes.Count): doc.DocumentIndexes.getByIndex(i).update()
doc.storeToURL("file://" + sys.argv[2], (prop("FilterName", "MS Word 2007 XML"),))
doc.storeToURL("file://" + sys.argv[3], (prop("FilterName", "writer_pdf_Export"),))
doc.close(True)
try: desk.terminate()
except Exception: pass
'''


def build():
    text = (OUT / "report_template.md").read_text(encoding="utf-8")
    # numbered in reading order: each placeholder is filled as it is met
    vals = {}

    def fill(m):
        key = m.group(1)
        if key.startswith("table:"):
            return table(key[6:])
        if key.startswith("fig:"):
            return fig(*key[4:].split("|", 1))
        if key == "pagebreak":
            return '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'
        if key == "kmeans_fig":
            return kmeans_figure()
        if key == "targets":
            return values()["targets"]
        if not vals:
            saved = dict(counter)
            vals.update(values())
            counter.update(saved)
        return str(vals.get(key, pending(key)))
    text = re.sub(r"\{\{([^}]+)\}\}", fill, text)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    left = re.findall(r"\*Pending: [^*]+\*", text)
    print("still pending:", left or "nothing")
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "raw.docx"
        subprocess.run(["pandoc", "report.md", "-o", str(raw), "--toc", "--toc-depth=2", "--resource-path=.:../images"], cwd=OUT, check=True)
        style_docx(raw)
        script = Path(tmp) / "toc.py"
        script.write_text(UPDATE_TOC)
        office = subprocess.Popen(["soffice", "--headless", "--norestore", f"-env:UserInstallation=file://{tmp}/profile",
                                   "--accept=socket,host=localhost,port=2002;urp;"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            subprocess.run(["/usr/bin/python3", str(script), str(raw), str(OUT / "report.docx"), str(ROOT / "report.pdf")], check=True, timeout=120)
        finally:
            office.terminate()
    print("wrote report/report.docx and report.pdf")


if __name__ == "__main__":
    build()
