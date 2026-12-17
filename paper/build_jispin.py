"""Build the manuscript in the IEEE J-ISPIN Word template.

python paper/build_jispin.py <JISPIN_Word_Template.docx> <out.docx>

Reads paper/content.py and paper/figs/*.png. Keeps the template's page setup, styles, headers, title frame,
footnote and section structure; replaces the template's sample text with the article. All mathematics is
written as native Word equations (OMML) through omml.py (house style: italic scalars, bold italic vectors and
matrices, double-struck sets, upright operators, functions and units; thin space before units)."""
import os, re, sys, zipfile
from xml.sax.saxutils import escape
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import content as C
from omml import omml

TPL, OUT = sys.argv[1], sys.argv[2]
ROM = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]
UNIT = re.compile(r"(\d) (m|km|dB|dBm|GHz|MHz|s)(?=[\s,.;:)]|$)")
THIN = "\u2009"
UNNUMBERED = {"Data and Code Availability"}

# ------------------------------------------------------------------ numbering (figures, tables, equations, refs)
fignum, tabnum, eqnum, cite_order = {}, {}, {}, []
for b in C.B:
    if b[0] == "fig": fignum[os.path.splitext(b[1])[0]] = len(fignum) + 1
    if b[0] == "tab": tabnum[(b[6] if len(b) > 6 else None) or f"t{len(tabnum)}"] = len(tabnum) + 1
    if b[0] == "eq": eqnum[b[2]] = len(eqnum) + 1


def cite(m):
    out = []
    for k in [k.strip()[1:] for k in m.group(1).split(",")]:
        assert k in C.REFS, k
        if k not in cite_order: cite_order.append(k)
        out.append(str(cite_order.index(k) + 1))
    return "[" + "], [".join(out) + "]"


def resolve(t):
    t = re.sub(r"\{eq:(\w+)\}", lambda m: f"({eqnum[m.group(1)]})", t)
    t = re.sub(r"\{fig:(\w+)\}", lambda m: str(fignum[m.group(1)]), t)
    t = re.sub(r"\{tab:(\w+)\}", lambda m: ROM[tabnum[m.group(1)] - 1], t)
    t = re.sub(r"\[(@[\w]+(?:,\s*@[\w]+)*)\]", cite, t)
    assert "\u2014" not in t, "em dash in: " + t[:60]
    return t


def segs(t):
    """text with $math$ -> [('t', text) | ('m', latex)]; units get a thin space."""
    t = UNIT.sub("\\1" + THIN + "\\2", resolve(t))
    out = []
    for i, s in enumerate(t.split("$")):
        if i % 2: out.append(("m", s))
        elif s: out.append(("t", s.replace("~", THIN)))
    return out


# ------------------------------------------------------------------ XML helpers
def rpr(font=None, sz=None, b=False, i=False, color=None, caps=False, kern=False, spacing=None):
    x = ""
    if font: x += f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
    if b: x += "<w:b/><w:bCs/>"
    if i: x += "<w:i/><w:iCs/>"
    if caps: x += "<w:smallCaps/>"
    if color: x += f'<w:color w:val="{color}"/>'
    if spacing is not None: x += f'<w:spacing w:val="{spacing}"/>'
    if kern: x += '<w:kern w:val="28"/>'
    if sz: x += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    return f"<w:rPr>{x}</w:rPr>" if x else ""


def run(t, **k):
    return f'<w:r>{rpr(**k)}<w:t xml:space="preserve">{escape(t)}</w:t></w:r>'


def runs(t, **k):
    return "".join(omml(s) if kind == "m" else run(s, **k) for kind, s in segs(t))


def para(ppr, body):
    return f"<w:p><w:pPr>{ppr}</w:pPr>{body}</w:p>"


TEXT = '<w:pStyle w:val="Text"/>'
TEXT_NI = '<w:pStyle w:val="Text"/><w:ind w:firstLine="0"/>'
CAPTION = ('<w:widowControl w:val="0"/><w:spacing w:before="60" w:after="160" w:line="252" w:lineRule="auto"/>'
           '<w:jc w:val="both"/>')
H2PPR = ('<w:pStyle w:val="Heading2"/><w:numPr><w:ilvl w:val="0"/><w:numId w:val="0"/></w:numPr>'
         '<w:rPr><w:rFonts w:cs="Arial"/><w:color w:val="004495"/><w:kern w:val="28"/></w:rPr>')

media, rels = [], []          # (zip name, bytes), (rId, target)


def png_size(b):
    return int.from_bytes(b[16:20], "big"), int.from_bytes(b[20:24], "big")


def figure(fname, cap, n):
    data = open(os.path.join(HERE, "figs", fname), "rb").read()
    w, h = png_size(data)
    cx = int(3.45 * 914400); cy = int(cx * h / w)
    rid = f"rIdFig{n}"; target = f"media/cafu_fig{n}.png"
    media.append(("word/" + target, data)); rels.append((rid, target))
    drawing = (f'<w:r><w:rPr><w:noProof/></w:rPr><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
               f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
               f'<wp:docPr id="{1000 + n}" name="Figure {n}" descr="Fig. {n}. {escape(cap[:200])}"/>'
               '<wp:cNvGraphicFramePr><a:graphicFrameLocks xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
               '<a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
               '<pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">'
               f'<pic:nvPicPr><pic:cNvPr id="0" name="fig{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
               f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
               f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm><a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
               '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')
    out = para('<w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/>', drawing)
    out += para(CAPTION, run(f"Fig. {n}.", font="Arial", sz=16, color="004495", kern=True)
                + runs(" " + cap, font="Arial", sz=16))
    return out


BORDER = '<w:{0} w:val="single" w:sz="{1}" w:space="0" w:color="000000"/>'


def table(cap, head, rows, widths, notes, n):
    out = para('<w:keepNext/><w:spacing w:before="160" w:after="20"/><w:jc w:val="center"/>',
               run(f"TABLE {ROM[n - 1]}", font="Arial", sz=16, color="004495", kern=True))
    out += para('<w:keepNext/><w:spacing w:after="80"/><w:jc w:val="center"/>', runs(cap, font="Arial", sz=16, caps=True))
    tw = sum(widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
    xml = (f'<w:tbl><w:tblPr><w:tblW w:w="{tw}" w:type="dxa"/><w:jc w:val="center"/>'
           '<w:tblBorders><w:top w:val="nil"/><w:left w:val="nil"/><w:bottom w:val="nil"/><w:right w:val="nil"/>'
           '<w:insideH w:val="nil"/><w:insideV w:val="nil"/></w:tblBorders>'
           '<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="57" w:type="dxa"/><w:right w:w="57" w:type="dxa"/></w:tblCellMar>'
           f'</w:tblPr><w:tblGrid>{grid}</w:tblGrid>')
    allrows = [(head, True)] + [(r, False) for r in rows]
    for ri, (r, hdr) in enumerate(allrows):
        last = ri == len(allrows) - 1
        xml += '<w:tr><w:trPr><w:cantSplit/></w:trPr>'
        for j, c in enumerate(r):
            bold = hdr or c.startswith("**")
            c = c[2:] if c.startswith("**") else c
            bd = ""
            if hdr: bd = BORDER.format("top", 8) + BORDER.format("bottom", 4)
            elif last: bd = BORDER.format("bottom", 8)
            xml += (f'<w:tc><w:tcPr><w:tcW w:w="{widths[j]}" w:type="dxa"/><w:tcBorders>{bd}</w:tcBorders></w:tcPr>'
                    + para(('' if last else '<w:keepNext/>') + '<w:spacing w:before="10" w:after="10"/>'
                           + f'<w:jc w:val="{"left" if j == 0 else "center"}"/>', runs(c, sz=16, b=bold)) + '</w:tc>')
        xml += '</w:tr>'
    out += xml + '</w:tbl>'
    out += para('<w:spacing w:before="40" w:after="160"/><w:jc w:val="both"/>', runs(notes, sz=15) if notes else "")
    return out


def algorithm(title, lines):
    rule = BORDER.format("top", 8) + BORDER.format("bottom", 8)
    ps = para('<w:keepNext/><w:pBdr><w:bottom w:val="single" w:sz="4" w:space="1" w:color="000000"/></w:pBdr>'
              '<w:spacing w:after="40"/>', runs(title, sz=17, b=True))
    for k, l in enumerate(lines):
        ps += para(('' if k == len(lines) - 1 else '<w:keepNext/>') + '<w:spacing w:after="10"/><w:ind w:left="230" w:hanging="230"/>',
                   runs(l, sz=17))
    return (para('<w:spacing w:before="60"/>', "") +
            '<w:tbl><w:tblPr><w:tblW w:w="5040" w:type="dxa"/><w:jc w:val="center"/><w:tblLayout w:type="fixed"/></w:tblPr>'
            '<w:tblGrid><w:gridCol w:w="5040"/></w:tblGrid><w:tr><w:trPr><w:cantSplit/></w:trPr>'
            f'<w:tc><w:tcPr><w:tcW w:w="5040" w:type="dxa"/><w:tcBorders>{rule}</w:tcBorders></w:tcPr>{ps}</w:tc></w:tr></w:tbl>'
            + para('<w:spacing w:after="120"/>', ""))


def equation(latex, n):
    return para('<w:widowControl w:val="0"/><w:tabs><w:tab w:val="center" w:pos="2520"/><w:tab w:val="right" w:pos="5040"/></w:tabs>'
                '<w:spacing w:before="80" w:after="80"/>',
                '<w:r><w:tab/></w:r>' + omml(latex) + f'<w:r><w:tab/><w:t>({n})</w:t></w:r>')


def dropcap_para(t):
    word, rest = t.split(" ", 1)
    out = para('<w:keepNext/><w:framePr w:dropCap="drop" w:lines="2" w:wrap="around" w:vAnchor="text" w:hAnchor="text"/>'
               '<w:spacing w:line="481" w:lineRule="exact"/><w:jc w:val="both"/><w:textAlignment w:val="baseline"/>',
               run(word[0], caps=True, sz=58))
    out += para('<w:pStyle w:val="Text"/><w:ind w:firstLine="0"/>', run(word[1:].upper(), caps=True) + runs(" " + rest))
    return out


VENUE_END = re.compile(r", (?:vol\.|pp\.|Art\.|doi|LNCS|Tel Aviv|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\.? \d{4}|\d{4})")


def reference(r, n):
    if "\u2039" in r:                                    # explicit italic span ‹...›
        a, rest = r.split("\u2039", 1); v, b = rest.split("\u203a", 1)
        parts = [(a, False), (v, True), (b, False)]
    elif "\u201d" in r:                                  # italic venue after the quoted title
        head, tail = r.split("\u201d", 1)
        st = re.match(r"\s*(in )?", tail).end(); e = VENUE_END.search(tail, st)
        v = tail[st:e.start()] if e else ""
        if v and not re.match(r"(arXiv|TS |TR |Open|data)", v) and "white paper" not in v:
            parts = [(head + "\u201d" + tail[:st], False), (v, True), (tail[e.start():], False)]
        else:
            parts = [(r, False)]
    else:
        parts = [(r, False)]
    body = "".join(run(t, sz=16, i=it) for t, it in parts if t)
    return para('<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr><w:ind w:left="400" w:hanging="400"/><w:jc w:val="both"/>', body)


# ------------------------------------------------------------------ body
body, sec, first_text = [], [0, 0], True
for b in C.B:
    k = b[0]
    if k == "h1":
        if b[1] in UNNUMBERED:
            body.append(para('<w:pStyle w:val="Heading1"/>', run(b[1])))
        else:
            sec = [sec[0] + 1, 0]
            body.append(para('<w:pStyle w:val="Heading1"/>', run(f"{ROM[sec[0] - 1]}. {b[1]}")))
    elif k == "h2":
        sec[1] += 1
        body.append(para(H2PPR, run(f"{chr(64 + sec[1])}. {b[1]}", color="004495", kern=True)))
    elif k == "p":
        if first_text:
            body.append(dropcap_para(b[1])); first_text = False
        else:
            body.append(para(TEXT_NI if b[1][:1].islower() else TEXT, runs(b[1])))
    elif k == "bul":
        for it in b[1]:
            body.append(para('<w:pStyle w:val="Text"/><w:ind w:left="288" w:hanging="288"/>', runs(it)))
    elif k == "eq":
        body.append(equation(b[1], eqnum[b[2]]))
    elif k == "fig":
        body.append(figure(b[1], b[2], fignum[os.path.splitext(b[1])[0]]))
    elif k == "tab":
        key = (b[6] if len(b) > 6 else None)
        body.append(table(b[1], b[2], b[3], b[4], b[5], tabnum[key]))
    elif k == "alg":
        body.append(algorithm(b[1], b[2]))
body.append(para('<w:pStyle w:val="Heading1"/>', run("Acknowledgment")))
body.append(para(TEXT, runs(C.ACK)))
body.append(para('<w:pStyle w:val="Heading1"/>', run("References")))
unused = set(C.REFS) - set(cite_order)
assert not unused, f"uncited refs: {unused}"
body += [reference(C.REFS[k], i + 1) for i, k in enumerate(cite_order)]
body += [para('<w:jc w:val="both"/>', "")] * 2
name, grade, text = C.BIO[0]
body.append(para('<w:jc w:val="both"/>', run(name, font="Arial", b=True, color="004495", kern=True)
                 + run(f" ({grade})", font="Arial") + runs(text, font="Arial")))
for _, _, text in C.BIO[1:]:
    body.append(para('<w:ind w:firstLine="202"/><w:jc w:val="both"/>', runs(text, font="Arial")))

# ------------------------------------------------------------------ assemble document.xml from the template
zin = zipfile.ZipFile(TPL)
doc = zin.read("word/document.xml").decode("utf8")
head, rest = doc.split("<w:body>", 1)
P = [x for x in re.findall(r"<w:p[ >].*?</w:p>|<w:tbl>.*?</w:tbl>|<w:sectPr.*?</w:sectPr>", rest, flags=re.S)]


def keep_ppr(p):
    return re.search(r"<w:pPr>.*?</w:pPr>", p, re.S).group(0)


title = "<w:p>" + keep_ppr(P[2]) + f'<w:r><w:rPr><w:rFonts w:ascii="Arial" w:hAnsi="Arial" w:cs="Arial"/></w:rPr><w:t xml:space="preserve">{escape(C.TITLE)}</w:t></w:r></w:p>'
a_rpr = dict(font="Arial", sz=22, color="000000")
authors = "<w:p>" + keep_ppr(P[4]) + run(C.AUTHOR_LINE[0] + ", ", **a_rpr) + run(C.AUTHOR_LINE[1], i=True, **a_rpr) + "</w:p>"
lab = dict(font="Arial", b=True, i=True, color="004495", kern=True, sz=18)
txt = dict(font="Arial", b=True, sz=18, spacing=-2)
abstract = "<w:p>" + keep_ppr(P[6]) + run("Abstract", **lab) + run("\u2014", font="Arial", b=True, sz=18) + runs(C.ABSTRACT, **txt) + "</w:p>"
index = "<w:p>" + keep_ppr(P[7]) + run("Index Terms", **lab) + run("\u2014", font="Arial", b=True, sz=18) + run(C.INDEX_TERMS, **txt) + "</w:p>"
front = P[0] + P[1] + title + P[3] + authors + P[5] + abstract + index
new_doc = head + "<w:body>" + front + "".join(body) + P[-1] + "</w:body></w:document>"
new_doc = new_doc.replace("<w:p><w:pPr></w:pPr>", "<w:p>")

# ------------------------------------------------------------------ footnote, running head, relationships
fn = zin.read("word/footnotes.xml").decode("utf8")
f1 = re.search(r'<w:footnote w:id="1">.*?</w:footnote>', fn, re.S).group(0)
fppr = keep_ppr(re.findall(r"<w:p[ >].*?</w:p>", f1, re.S)[0])
fref = re.search(r"<w:r[ >](?:(?!</w:r>).)*?<w:footnoteRef/></w:r>", f1, re.S).group(0)
fparas = [ "<w:p>" + fppr + (fref if i == 0 else "") + runs(t, font="Arial", sz=16, color="000000") + "</w:p>"
           for i, t in enumerate(C.FOOTNOTE)]
fn = fn.replace(f1, '<w:footnote w:id="1">' + "".join(fparas) + "</w:footnote>")
fn = re.sub(r'<w:footnote w:id="2">.*?</w:footnote>', "", fn, flags=re.S)
new_doc = re.sub(r'<w:r[ >](?:(?!</w:r>).)*?<w:footnoteReference w:id="2"/></w:r>', "", new_doc, flags=re.S)

h3 = zin.read("word/header3.xml").decode("utf8")
ts = list(re.finditer(r"(<w:t[^>]*>)([^<]*)(</w:t>)", h3))
targets = [m for m in ts if m.group(2).strip() in ("AUTHOR", "et al.", ": TITLE") or m.group(2) in ("AUTHOR ",)]
for j, m in enumerate(reversed(targets)):
    newtxt = C.RUNNING_HEAD if j == len(targets) - 1 else ""
    h3 = h3[:m.start()] + m.group(1) + escape(newtxt) + m.group(3) + h3[m.end():]

rel = zin.read("word/_rels/document.xml.rels").decode("utf8")
drop = {}
for rid in re.findall(r'Id="(rId\d+)"', rel):
    if f'"{rid}"' not in new_doc and re.search(rf'Id="{rid}"[^>]*Type="[^"]*/(image|oleObject)"', rel):
        tgt = re.search(rf'Id="{rid}"[^>]*Target="([^"]+)"', rel).group(1)
        drop[rid] = "word/" + tgt
        rel = re.sub(rf'<Relationship Id="{rid}"[^>]*/>', "", rel)
rel = rel.replace("</Relationships>", "".join(
    f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{t}"/>'
    for rid, t in rels) + "</Relationships>")
used_elsewhere = set()
for n in zin.namelist():
    if n.endswith(".rels") and n != "word/_rels/document.xml.rels":
        used_elsewhere |= {"word/" + t for t in re.findall(r'Target="([^"]+)"', zin.read(n).decode("utf8"))}
drop_files = {v for v in drop.values() if v not in used_elsewhere}

zout = zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED)
for it in zin.infolist():
    n = it.filename
    if n.endswith("/") or n in drop_files:
        continue
    data = {"word/document.xml": new_doc, "word/footnotes.xml": fn, "word/header3.xml": h3,
            "word/_rels/document.xml.rels": rel}.get(n)
    zout.writestr(it, data.encode("utf8") if data is not None else zin.read(n))
for n, d in media:
    zout.writestr(n, d)
zout.close()
print(f"ok: {len(cite_order)} refs, {len(fignum)} figs, {len(tabnum)} tables, {len(eqnum)} equations, "
      f"dropped {sorted(drop_files)} -> {OUT}")
