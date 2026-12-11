"""Build the project report (PDF) from results/ and report/report_content.md.

    python scripts/make_report.py [--config configs/default.yaml] [--out report/Pet_Segmentation_Report.pdf]

The text lives in report/report_content.md, a light markdown dialect:
    ## Section / ### Subsection / - bullet / **bold** / *italic*
    {{key}}                         a number taken from results/ (see `values()`)
    [[table:main]]  [[table:A1_architecture]] ...   tables built from metrics
    [[fig:file.png|0.9|Caption]]    one figure (width as fraction of text width)
    [[figs:a.png,b.png|Caption]]    figures side by side
    [[pagebreak]]
No number in the report is typed by hand: it is either a {{placeholder}} or a table.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from _common import setup

FMT = ".3f"


# --------------------------------------------------------------------------- #
# Values available to {{placeholders}}
# --------------------------------------------------------------------------- #
def values(cfg, res, paths) -> dict:
    import json

    import pandas as pd
    v = {}
    for n, r in res.items():
        t = r["test"]
        v.update({f"{n}.miou": t["miou"], f"{n}.mdice": t["mdice"], f"{n}.acc": t["pixel_acc"],
                  f"{n}.prec": t["mprecision"], f"{n}.rec": t["mrecall"],
                  f"{n}.pet_iou": t["per_class"]["pet"]["iou"],
                  f"{n}.bg_iou": t["per_class"]["background"]["iou"],
                  f"{n}.border_iou": t["per_class"]["border"]["iou"],
                  f"{n}.val_miou": r["best_val_miou"], f"{n}.epoch": r["best_epoch"],
                  f"{n}.params": r["params_m"], f"{n}.speed": r["inference_img_per_s"]})
    for a, b, key in [("unet_ce_aug", "baseline_ce_aug", "gain_arch"),
                      ("baseline_ce_aug", "baseline_ce_noaug", "gain_aug_base"),
                      ("unet_ce_aug", "unet_ce_noaug", "gain_aug_unet"),
                      ("unet_dice_aug", "unet_ce_aug", "gain_dice"),
                      ("unet_combined_aug", "unet_ce_aug", "gain_comb")]:
        if a in res and b in res:
            for m in ("miou", "mdice", "acc", "pet_iou", "border_iou"):
                v[f"{key}.{m}"] = v[f"{a}.{m}"] - v[f"{b}.{m}"]
    summ = json.loads((paths["root"] / "summary.json").read_text())
    best = summ["best_experiment_by_val_miou"]
    v["best.name"] = cfg["display_names"].get(best, best)
    for k in list(v):
        if k.startswith(best + "."):
            v["best." + k[len(best) + 1:]] = v[k]
    ds = paths["root"] / "dataset_stats.json"
    if ds.exists():
        d = json.loads(ds.read_text())
        v.update({"n_train": d["train"], "n_val": d["val"], "n_test": d["test"],
                  "share_bg": 100 * d["class_pixel_share_train"]["background"],
                  "share_pet": 100 * d["class_pixel_share_train"]["pet"],
                  "share_border": 100 * d["class_pixel_share_train"]["border"]})
    sp = paths["tables"] / "per_species_best_model.csv"
    if sp.exists():
        s = pd.read_csv(sp).set_index("species")["mean"]
        v["cat_iou"], v["dog_iou"] = s.get("cat", float("nan")), s.get("dog", float("nan"))
    br = paths["tables"] / "per_breed_best_model.csv"
    if br.exists():
        b = pd.read_csv(br).sort_values("pet_iou")
        v["worst_breeds"] = ", ".join(f"{r.breed.replace('_', ' ')} ({r.pet_iou:.2f})" for r in b.head(3).itertuples())
        v["best_breeds"] = ", ".join(f"{r.breed.replace('_', ' ')} ({r.pet_iou:.2f})" for r in b.tail(3)[::-1].itertuples())
    pi = paths["metrics"] / f"{best}_per_image.csv"
    if pi.exists():
        p = pd.read_csv(pi)
        small = p[p.pet_fraction < p.pet_fraction.quantile(0.1)].pet_iou.mean()
        large = p[p.pet_fraction > p.pet_fraction.quantile(0.9)].pet_iou.mean()
        v.update({"small_pet_iou": small, "large_pet_iou": large,
                  "frac_below_05": 100 * (p.pet_iou < 0.5).mean(),
                  "median_pet_iou": p.pet_iou.median()})
    t = paths["root"] / "timings_last_session.json"
    if t.exists():
        v["total_minutes"] = json.loads(t.read_text())["total_s_this_session"] / 60
    return v


def fill(text: str, v: dict) -> str:
    text = "\n".join(l for l in text.splitlines() if not l.startswith("% "))   # drop comments
    def rep(m):
        key, _, fmt = m.group(1).partition(":")
        if key not in v:
            raise KeyError(f"Unknown placeholder {{{{{key}}}}}")
        val = v[key]
        if isinstance(val, str):
            return val
        if fmt == "pct":                     # 0.0123 -> "1.2"
            return f"{100 * val:.1f}"
        if fmt == "+pct":
            return f"{100 * val:+.1f}"
        if isinstance(val, int):
            return f"{val:,}"
        return f"{val:{fmt or FMT}}"
    return re.sub(r"\{\{([^}]+)\}\}", rep, text)


# --------------------------------------------------------------------------- #
# PDF building (reportlab)
# --------------------------------------------------------------------------- #
def build_pdf(cfg, res, paths, content_md: str, out: Path):
    import pandas as pd
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (Image, KeepTogether, ListFlowable, ListItem, PageBreak,
                                    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle)

    ss = getSampleStyleSheet()
    ink, ink2, accent = colors.HexColor("#191919"), colors.HexColor("#555555"), colors.HexColor("#1f5fa8")
    body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10,
                          leading=12.6, alignment=TA_JUSTIFY, spaceAfter=4, textColor=ink)
    h1 = ParagraphStyle("h1", parent=body, fontName="Helvetica-Bold", fontSize=11.5, leading=14,
                        spaceBefore=8, spaceAfter=3, textColor=accent, alignment=0)
    h2 = ParagraphStyle("h2", parent=h1, fontSize=10, spaceBefore=4, spaceAfter=2, textColor=ink)
    h1.keepWithNext = h2.keepWithNext = 1
    cap = ParagraphStyle("cap", parent=body, fontName="Times-Italic", fontSize=8.6, leading=10.4,
                         alignment=TA_CENTER, textColor=ink2, spaceAfter=6)
    title = ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=17, leading=21,
                           alignment=TA_CENTER, spaceAfter=4)
    sub = ParagraphStyle("sub", parent=body, fontName="Helvetica", fontSize=10, alignment=TA_CENTER,
                         textColor=ink2, spaceAfter=2)
    cell = ParagraphStyle("cell", parent=body, fontName="Helvetica", fontSize=7.6, leading=9, alignment=0)
    cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold")

    W = A4[0] - 3.6 * cm
    names = cfg["display_names"]

    def md_inline(s: str) -> str:
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
        s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)\*(?!\w)", r"<i>\1</i>", s)
        s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
        return s

    def table(df: pd.DataFrame, bold_max: list[str] = (), col_w=None):
        data = [[Paragraph(f"<b>{c}</b>", cellb) for c in df.columns]]
        best = {c: df[c].max() for c in bold_max if c in df}
        for _, r in df.iterrows():
            row = []
            for c in df.columns:
                val = r[c]
                if isinstance(val, float):
                    txt = f"{val:+.3f}" if c.startswith("Δ") else f"{val:.3f}"
                    if c in best and abs(val - best[c]) < 1e-12:
                        txt = f"<b>{txt}</b>"
                else:
                    txt = str(val)
                row.append(Paragraph(txt, cell))
            data.append(row)
        t = Table(data, colWidths=col_w, repeatRows=1, hAlign="CENTER")
        t.setStyle(TableStyle([
            ("LINEABOVE", (0, 0), (-1, 0), 0.9, ink), ("LINEBELOW", (0, 0), (-1, 0), 0.5, ink),
            ("LINEBELOW", (0, -1), (-1, -1), 0.9, ink),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f9")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 1.6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]))
        return t

    df = pd.read_csv(paths["tables"] / "all_results.csv")
    df["Model"] = df.experiment.map(lambda n: names.get(n, n))

    def make_table(key: str):
        metric_cols = ["mIoU", "mDice", "PixelAcc", "Precision", "Recall", "IoU_pet", "IoU_border"]
        if key == "main":
            d = df[["Model"] + metric_cols + ["params_M"]].rename(columns={
                "PixelAcc": "Pix. acc.", "IoU_pet": "IoU pet", "IoU_border": "IoU border", "params_M": "Params (M)"})
            d["Params (M)"] = d["Params (M)"].map(lambda x: f"{x:.1f}")
            return table(d, ["mIoU", "mDice", "Pix. acc.", "Precision", "Recall", "IoU pet", "IoU border"],
                         [4.4 * cm] + [1.55 * cm] * 7 + [1.55 * cm])
        ab = cfg["ablations"][key]
        runs = [r for r in ab["runs"] if r in set(df.experiment)]
        d = df.set_index("experiment").loc[runs].reset_index()
        d = d[["Model", "mIoU", "mDice", "PixelAcc", "IoU_pet", "IoU_border"]].rename(columns={
            "PixelAcc": "Pix. acc.", "IoU_pet": "IoU pet", "IoU_border": "IoU border"})
        d["Δ mIoU"] = d["mIoU"] - d["mIoU"].iloc[0]
        return table(d, ["mIoU", "mDice", "Pix. acc.", "IoU pet", "IoU border"],
                     [4.6 * cm] + [1.7 * cm] * 6)

    def image(fname: str, width: float):
        from reportlab.lib.utils import ImageReader
        p = paths["figures"] / fname
        iw, ih = ImageReader(str(p)).getSize()
        return Image(str(p), width=width, height=width * ih / iw)

    story = []
    lines = content_md.splitlines()
    i, para, bullets = 0, [], []

    def flush():
        nonlocal para, bullets
        if para:
            story.append(Paragraph(md_inline(" ".join(para)), body)); para = []
        if bullets:
            story.append(ListFlowable([ListItem(Paragraph(md_inline(b), body), leftIndent=10) for b in bullets],
                                      bulletType="bullet", start="•", leftIndent=12, bulletFontSize=7))
            bullets = []

    for raw in lines:
        line = raw.rstrip()
        if line.startswith("% "):                       # comment
            continue
        if not line.strip():
            flush(); continue
        if line.startswith("@title "):
            flush(); story.append(Paragraph(md_inline(line[7:]), title)); continue
        if line.startswith("@sub "):
            flush(); story.append(Paragraph(md_inline(line[5:]), sub)); continue
        if line.startswith("## "):
            flush(); story.append(Paragraph(md_inline(line[3:]), h1)); continue
        if line.startswith("### "):
            flush(); story.append(Paragraph(md_inline(line[4:]), h2)); continue
        if line.startswith("- "):
            if para:
                flush()
            bullets.append(line[2:]); continue
        m = re.match(r"\[\[(\w+):?(.*)\]\]$", line.strip())
        if m:
            flush()
            kind, arg = m.groups()
            if kind == "pagebreak":
                story.append(PageBreak())
            elif kind == "table":
                key, _, caption = arg.partition("|")
                story.append(KeepTogether([Paragraph(md_inline(caption), cap) if caption else Spacer(1, 1),
                                           make_table(key), Spacer(1, 6)]))
            elif kind == "fig":
                fname, frac, caption = (arg.split("|") + ["", ""])[:3]
                if (paths["figures"] / fname).exists():
                    story.append(KeepTogether([image(fname, W * float(frac or 1)), Paragraph(md_inline(caption), cap)]))
                else:
                    story.append(Paragraph(f"[missing figure {fname}]", cap))
            elif kind == "figs":
                files, _, caption = arg.partition("|")
                files = [f for f in files.split(",") if (paths["figures"] / f).exists()]
                if files:
                    w = W / len(files) - 0.2 * cm
                    row = Table([[image(f, w) for f in files]], colWidths=[W / len(files)] * len(files))
                    row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                                             ("LEFTPADDING", (0, 0), (-1, -1), 1), ("RIGHTPADDING", (0, 0), (-1, -1), 1)]))
                    story.append(KeepTogether([row, Paragraph(md_inline(caption), cap)]))
            continue
        para.append(line.strip())
    flush()

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 7.5); canvas.setFillColor(ink2)
        canvas.drawString(1.8 * cm, 1.1 * cm, "Pet Image Segmentation Using Deep Learning: Project Report")
        canvas.drawRightString(A4[0] - 1.8 * cm, 1.1 * cm, f"{doc.page}")
        canvas.restoreState()

    out.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.5 * cm, bottomMargin=1.6 * cm,
                            title="Pet Image Segmentation Using Deep Learning",
                            author="Madhur Jain, Pallav Surana")
    doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
    return doc.page


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--content", default="report/report_content.md")
    ap.add_argument("--out", default="report/Pet_Segmentation_Report.pdf")
    args = ap.parse_args()
    cfg_path = setup(args.config)
    content_path, out = Path(args.content).resolve(), Path(args.out).resolve()

    from make_figures import load_results
    from src.utils import load_config
    cfg = load_config(cfg_path)
    paths, res, _ = load_results(cfg)
    if not res:
        raise SystemExit(f"No results in {paths['root']}: run scripts/run_all.py first.")
    v = values(cfg, res, paths)
    text = fill(content_path.read_text(), v)
    pages = build_pdf(cfg, res, paths, text, out)
    print(f"Report written to {out} ({pages} pages)")


if __name__ == "__main__":
    main()
