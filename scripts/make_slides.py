"""Build the 15-minute presentation (PPTX, 16:9, with speaker notes) from results/.

    python scripts/make_slides.py [--config configs/default.yaml] [--out slides/Pet_Segmentation_Presentation.pptx]

Slide text is defined in slides/slides_content.py (SLIDES list); numbers use the
same {{placeholders}} as the report, so slides and report always agree.
With --with-viva, the questions in docs/viva_questions.md are added as appendix slides.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
from pathlib import Path

from _common import setup

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

INK = RGBColor(0x19, 0x19, 0x19)
INK2 = RGBColor(0x5a, 0x5a, 0x5a)
ACCENT = RGBColor(0x1f, 0x5f, 0xa8)
LIGHT = RGBColor(0xee, 0xf3, 0xfa)
RULE = RGBColor(0xd0, 0xd7, 0xe2)
WHITE = RGBColor(0xff, 0xff, 0xff)
SW, SH = Inches(13.333), Inches(7.5)
FONT = "Calibri"


# --------------------------------------------------------------------------- #
# Low-level helpers
# --------------------------------------------------------------------------- #
def textbox(slide, x, y, w, h, paras, size=18, color=INK, bold=False, align=PP_ALIGN.LEFT,
            anchor=MSO_ANCHOR.TOP, bullets=False, spacing=6):
    """paras: list of str (a leading '- ' makes a sub-bullet, '**x**' bold)."""
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, text in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        level = 1 if text.startswith("- ") else 0
        text = text[2:] if level else text
        prefix = ("•  " if level == 0 else "–  ") if bullets else ""
        p.alignment = align
        p.space_after = Pt(spacing)
        if bullets and level:
            p.level = 1
        parts = re.split(r"(\*\*.+?\*\*)", prefix + text)
        for part in parts:
            if not part:
                continue
            r = p.add_run()
            r.text = part.strip("*") if part.startswith("**") else part
            r.font.size = Pt(size - (2 if level else 0))
            r.font.name = FONT
            r.font.bold = bold or part.startswith("**")
            r.font.color.rgb = color
    return tb


def box(slide, x, y, w, h, text, fill=LIGHT, line=ACCENT, size=12, color=INK, bold=False,
        shape=MSO_SHAPE.ROUNDED_RECTANGLE):
    s = slide.shapes.add_shape(shape, x, y, w, h)
    s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.color.rgb = line; s.line.width = Pt(1)
    s.shadow.inherit = False
    tf = s.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.04)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line_txt in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = line_txt
        r.font.size = Pt(size if i == 0 else size - 2); r.font.name = FONT
        r.font.bold = bold if i == 0 else False
        r.font.color.rgb = color
    return s


def arrow(slide, x1, y1, x2, y2, color=INK2):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, x1, y1, x2, y2)
    c.line.color.rgb = color; c.line.width = Pt(1.5)
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd",
                          {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def picture(slide, path: Path, x, y, w=None, h=None):
    """Add a picture fitted inside the w x h box (keeps aspect ratio, centred)."""
    from PIL import Image as PILImage
    iw, ih = PILImage.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = int(iw * scale), int(ih * scale)
    return slide.shapes.add_picture(str(path), x + (w - pw) // 2, y + (h - ph) // 2, pw, ph)


def table(slide, x, y, w, rows, col_w=None, size=12, header_fill=ACCENT, bold_cols_max=()):
    nr, nc = len(rows), len(rows[0])
    row_h = Inches(0.36)
    shp = slide.shapes.add_table(nr, nc, x, y, w, row_h * nr)
    t = shp.table
    if col_w:
        tot = sum(col_w)
        for j, cw in enumerate(col_w):
            t.columns[j].width = int(w * cw / tot)
    best = {}
    for j in bold_cols_max:
        vals = [float(rows[i][j]) for i in range(1, nr) if re.match(r"^-?[\d.]+$", str(rows[i][j]))]
        best[j] = max(vals) if vals else None
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.text = str(val)
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else (WHITE if i % 2 else LIGHT)
            c.margin_left = c.margin_right = Inches(0.06)
            c.margin_top = c.margin_bottom = Inches(0.03)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            for p in c.text_frame.paragraphs:
                p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
                for r in p.runs:
                    r.font.size = Pt(size); r.font.name = FONT
                    r.font.color.rgb = WHITE if i == 0 else INK
                    is_best = j in best and best[j] is not None and i > 0 and \
                        re.match(r"^-?[\d.]+$", str(val)) and abs(float(val) - best[j]) < 1e-9
                    r.font.bold = i == 0 or bool(is_best)
    return shp


# --------------------------------------------------------------------------- #
# Slide scaffolding
# --------------------------------------------------------------------------- #
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = SW, SH
        self.blank = self.prs.slide_layouts[6]
        self.n = 0

    def new(self, title: str | None, notes: str = "", section: str = ""):
        s = self.prs.slides.add_slide(self.blank)
        self.n += 1
        if title:
            bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), SH)
            bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
            if section:
                textbox(s, Inches(0.55), Inches(0.28), Inches(9), Inches(0.35), [section.upper()],
                        size=11, color=ACCENT, bold=True)
            textbox(s, Inches(0.55), Inches(0.55), Inches(12.3), Inches(0.8), [title], size=30, bold=True)
            ln = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(0.6), Inches(1.38), Inches(12.75), Inches(1.38))
            ln.line.color.rgb = RULE; ln.line.width = Pt(1)
            textbox(s, Inches(11.3), Inches(7.0), Inches(1.8), Inches(0.35), [str(self.n)], size=10,
                    color=INK2, align=PP_ALIGN.RIGHT)
            textbox(s, Inches(0.55), Inches(7.0), Inches(8), Inches(0.35),
                    ["Pet Image Segmentation Using Deep Learning"], size=10, color=INK2)
        if notes:
            s.notes_slide.notes_text_frame.text = notes.strip()
        return s

    def save(self, out: Path):
        out.parent.mkdir(parents=True, exist_ok=True)
        self.prs.save(out)


# Content area constants
CX, CY, CW, CH = Inches(0.6), Inches(1.6), Inches(12.15), Inches(5.3)


def render_slide(deck: Deck, spec: dict, ctx: dict):
    """spec keys: title, section, notes, bullets, image(s), layout, table, diagram, custom."""
    figs = ctx["figures"]
    s = deck.new(spec.get("title"), spec.get("notes", ""), spec.get("section", ""))
    layout = spec.get("layout", "bullets")
    if layout == "title":
        # white background, blue accent bar, text left; real predictions on a light panel right
        bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.22), SH)
        bar.fill.solid(); bar.fill.fore_color.rgb = ACCENT; bar.line.fill.background()
        px = Inches(7.25)
        panel = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, px, 0, SW - px, SH)
        panel.fill.solid(); panel.fill.fore_color.rgb = LIGHT; panel.line.fill.background()
        lx, lw = Inches(0.85), Inches(6.1)
        textbox(s, lx, Inches(1.35), lw, Inches(0.4), [spec.get("kicker", "DEEP LEARNING · COURSE PROJECT")],
                size=13, bold=True, color=ACCENT)
        textbox(s, lx, Inches(1.8), lw, Inches(1.5), spec["heading"].split("\n"), size=36, bold=True, color=INK)
        textbox(s, lx, Inches(3.4), lw, Inches(0.9), [spec["subheading"]], size=17, color=INK2)
        rule = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, lx, Inches(4.5), Inches(1.2), Inches(0.06))
        rule.fill.solid(); rule.fill.fore_color.rgb = ACCENT; rule.line.fill.background()
        names, info = spec["authors"][:-1], spec["authors"][-1]
        textbox(s, lx, Inches(4.75), lw, Inches(0.45 * len(names)), names, size=17, bold=True, color=INK)
        textbox(s, lx, Inches(4.8) + Inches(0.45 * len(names)), lw, Inches(0.5), [info], size=14, color=INK2)
        cover = figs / spec.get("image", "cover.png")
        if cover.exists():
            iw = SW - px - Inches(0.9)
            textbox(s, px + Inches(0.45), Inches(1.65), iw, Inches(0.4), ["Test photos  →  our model's predicted masks"],
                    size=12, bold=True, color=ACCENT)
            picture(s, cover, px + Inches(0.45), Inches(2.1), iw, Inches(3.45))
            textbox(s, px + Inches(0.45), Inches(5.7), iw, Inches(0.4),
                    ["blue = pet   ·   yellow = border   ·   U-Net / ResNet-18"], size=11, color=INK2,
                    align=PP_ALIGN.CENTER)
        return
    if layout == "bullets":
        textbox(s, CX, CY, CW, CH, spec["bullets"], size=spec.get("size", 22), bullets=True, spacing=10)
    elif layout == "bullets_image":                       # bullets left, image right
        frac = spec.get("split", 0.42)
        textbox(s, CX, CY, int(CW * frac), CH, spec["bullets"], size=spec.get("size", 19), bullets=True, spacing=8)
        img = figs / spec["image"]
        if img.exists():
            picture(s, img, CX + int(CW * frac) + Inches(0.2), CY, int(CW * (1 - frac)) - Inches(0.2), CH)
    elif layout == "image":                               # full-width image + optional caption line
        cap = spec.get("caption")
        h = CH - (Inches(0.75) if cap else 0)
        img = figs / spec["image"]
        if img.exists():
            picture(s, img, CX, CY, CW, h)
        if cap:
            textbox(s, CX, CY + h + Inches(0.05), CW, Inches(0.7), [cap], size=15, color=INK2, align=PP_ALIGN.CENTER)
    elif layout == "two_images":
        cap = spec.get("caption")
        h = CH - (Inches(0.6) if cap else 0)
        half = (CW - Inches(0.3)) // 2
        for k, f in enumerate(spec["images"]):
            if (figs / f).exists():
                picture(s, figs / f, CX + k * (half + Inches(0.3)), CY, half, h)
        if cap:
            textbox(s, CX, CY + h + Inches(0.05), CW, Inches(0.55), [cap], size=15, color=INK2, align=PP_ALIGN.CENTER)
    elif layout == "table":
        rows = spec["rows"]
        table(s, CX, CY, CW, rows, spec.get("col_w"), spec.get("size", 14), bold_cols_max=spec.get("bold_max", ()))
        if spec.get("caption"):
            textbox(s, CX, CY + Inches(0.36) * len(rows) + Inches(0.25), CW, Inches(1.6),
                    spec["caption"] if isinstance(spec["caption"], list) else [spec["caption"]],
                    size=16, color=INK2, bullets=isinstance(spec["caption"], list))
    if "custom" in spec:
        spec["custom"](s, ctx)


# --------------------------------------------------------------------------- #
# Viva appendix
# --------------------------------------------------------------------------- #
def parse_viva(md: str) -> list[tuple[str, str]]:
    qa, q, a = [], None, []
    for line in md.splitlines():
        m = re.match(r"^###\s*Q\d+\.?\s*(.*)", line)
        if m:
            if q:
                qa.append((q, " ".join(a).strip()))
            q, a = m.group(1).strip(), []
        elif q and line.strip() and not line.startswith("#"):
            a.append(line.strip())
    if q:
        qa.append((q, " ".join(a).strip()))
    return qa


def strip_md(s: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"\1", s).replace("`", "")


def add_viva(deck: Deck, qa, per_slide=3):
    for k in range(0, len(qa), per_slide):
        chunk = qa[k:k + per_slide]
        s = deck.new(f"Viva preparation ({k // per_slide + 1}/{(len(qa) + per_slide - 1) // per_slide})",
                     "Backup slides with likely viva questions and short answers. Not presented.",
                     "Appendix")
        y = CY
        hq = CH // per_slide
        for i, (q, a) in enumerate(chunk, start=k + 1):
            textbox(s, CX, y, CW, Inches(0.4), [f"Q{i}. {strip_md(q)}"], size=15, bold=True, color=ACCENT)
            ans = strip_md(a)
            if len(ans) > 560:
                ans = ans[:557].rsplit(" ", 1)[0] + " …"
            textbox(s, CX + Inches(0.3), y + Inches(0.4), CW - Inches(0.3), hq - Inches(0.45), [ans], size=12.5, color=INK)
            y += hq


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--content", default="slides/slides_content.py")
    ap.add_argument("--viva", default="docs/viva_questions.md")
    ap.add_argument("--with-viva", action="store_true", help="append viva Q&A appendix slides")
    ap.add_argument("--out", default="slides/Pet_Segmentation_Presentation.pptx")
    args = ap.parse_args()
    cfg_path = setup(args.config)
    content, viva, out = (Path(p).resolve() for p in (args.content, args.viva, args.out))

    from make_figures import load_results
    from make_report import fill, values
    from src.utils import load_config
    cfg = load_config(cfg_path)
    paths, res, _ = load_results(cfg)
    if not res:
        raise SystemExit(f"No results in {paths['root']}: run scripts/run_all.py first.")
    v = values(cfg, res, paths)

    spec_mod = importlib.util.spec_from_file_location("slides_content", content)
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    ctx = {"figures": paths["figures"], "res": res, "cfg": cfg, "v": v, "fill": lambda t: fill(t, v),
           "helpers": {"box": box, "arrow": arrow, "textbox": textbox, "table": table, "picture": picture,
                       "Inches": Inches, "Pt": Pt, "colors": {"INK": INK, "INK2": INK2, "ACCENT": ACCENT,
                                                              "LIGHT": LIGHT, "WHITE": WHITE}}}
    deck = Deck()
    for spec in mod.build_slides(ctx):
        render_slide(deck, spec, ctx)
    if args.with_viva and viva.exists():
        add_viva(deck, parse_viva(fill(viva.read_text(), v)))
    deck.save(out)
    print(f"Presentation written to {out} ({deck.n} slides)")


if __name__ == "__main__":
    main()
