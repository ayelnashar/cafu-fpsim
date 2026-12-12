"""content.py -> spec.json -> (node build.js) -> raw.docx -> OMML post-process -> manuscript .docx"""
import json, re, subprocess, sys, zipfile, shutil, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
C = importlib.import_module(os.environ.get('CONTENT', 'content'))
from omml import omml

ROM = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]
cite_order, inline, display = [], [], []
UNIT = re.compile(r"(\d) (m|km|dB|dBm|GHz|MHz|s)(?=[\s,.;:)]|$)")

# figure and table numbers (by order of appearance)
fignum, tabnum = {}, {}
for b in C.B:
    if b[0] == "fig":
        fignum[os.path.splitext(b[1])[0]] = len(fignum) + 1
    if b[0] == "tab":
        tabnum[(b[6] if len(b) > 6 else None) or f"t{len(tabnum)}"] = len(tabnum) + 1
# equation numbers
eqnum = {}
for b in C.B:
    if b[0] == "eq":
        eqnum[b[2]] = len(eqnum) + 1


def cite(m):
    keys = [k.strip()[1:] for k in m.group(1).split(",")]
    out = []
    for k in keys:
        assert k in C.REFS, k
        if k not in cite_order:
            cite_order.append(k)
        out.append(str(cite_order.index(k) + 1))
    return "[" + "], [".join(out) + "]"


def cell(t):
    t = re.sub(r"\[(@[\w]+(?:,\s*@[\w]+)*)\]", cite, t)
    return UNIT.sub("\\1\u202f\\2", t)


def runs(t):
    t = re.sub(r"\{eq:(\w+)\}", lambda m: f"({eqnum[m.group(1)]})", t)
    t = re.sub(r"\{fig:(\w+)\}", lambda m: str(fignum[m.group(1)]), t)
    t = re.sub(r"\{tab:(\w+)\}", lambda m: ROM[tabnum[m.group(1)] - 1], t)
    t = re.sub(r"\[(@[\w]+(?:,\s*@[\w]+)*)\]", cite, t)
    t = UNIT.sub("\\1\u202f\\2", t)
    assert "\u2014" not in t, "em dash"
    out = []
    for i, seg in enumerate(t.split("$")):
        if i % 2:
            inline.append(seg); out.append({"m": len(inline) - 1})
        elif seg:
            out.append({"t": seg.replace("~", "\u202f")})
    return out


body, tabn, fign = [], 0, 0
sec = [0, 0]
for b in C.B:
    k = b[0]
    if k == "h1":
        sec = [sec[0] + 1, 0]
        body.append({"k": "h1", "t": f"{ROM[sec[0]-1]}. {b[1].upper()}"})
    elif k == "h2":
        sec[1] += 1
        body.append({"k": "h2", "t": f"{chr(64+sec[1])}. {b[1]}"})
    elif k == "p":
        body.append({"k": "p", "r": runs(b[1]), "ni": b[1][:1].islower()})
    elif k == "bul":
        for it in b[1]:
            body.append({"k": "bul", "r": runs(it)})
    elif k == "eq":
        display.append(b[1])
        body.append({"k": "eq", "i": len(display) - 1, "n": eqnum[b[2]]})
    elif k == "fig":
        fign += 1
        body.append({"k": "fig", "f": os.path.join(os.path.dirname(os.path.abspath(__file__)), "figs", b[1]),
                     "r": [{"t": f"FIG. {fign}. ", "b": True}] + runs(b[2])})
    elif k == "alg":
        body.append({"k": "alg", "title": b[1], "lines": [runs(x) for x in b[2]]})
    elif k == "tab":
        tabn += 1
        cap, head, rows, widths, notes = b[1:6]
        assert sum(widths) <= 5040, (cap, sum(widths))
        body.append({"k": "tab", "n": ROM[tabn - 1], "cap": runs(cap), "head": head,
                     "rows": [[cell(c) for c in r] for r in rows], "w": widths,
                     "notes": runs(notes) if notes else None})

# sanity: section cross-refs (Section VI-C etc.) resolved by hand in content; check numbers exist
refs = [f"[{i+1}] {C.REFS[k]}" for i, k in enumerate(cite_order)]
unused = set(C.REFS) - set(cite_order)
assert not unused, f"uncited refs: {unused}"
spec = {"title": C.TITLE, "author": C.AUTHOR, "affil": C.AFFIL, "corr": C.CORR,
        "abstract": runs(C.ABSTRACT), "index": C.INDEX_TERMS, "body": body, "refs": refs}
json.dump(spec, open("spec.json", "w"), ensure_ascii=False, indent=0)
subprocess.run(["node", "build.js"], check=True)

# ---- OMML post-process
src, out = "raw.docx", sys.argv[1] if len(sys.argv) > 1 else "manuscript.docx"
zin = zipfile.ZipFile(src)
xml = zin.read("word/document.xml").decode("utf8")
if 'xmlns:m=' not in xml[:3000]:
    xml = xml.replace("<w:document ", '<w:document xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" ', 1)
n_in = n_eq = 0
def rep_in(m):
    global n_in; n_in += 1
    return omml(inline[int(m.group(1))])
xml = re.sub(r"<w:r>(?:(?!</w:r>).)*?\u27e6IM(\d+)\u27e7</w:t></w:r>", rep_in, xml, flags=re.S)
def rep_eq(m):
    global n_eq; n_eq += 1
    return omml(display[int(m.group(1))])
xml = re.sub(r"<w:r>(?:(?!</w:r>).)*?\u27e6EQ(\d+)\u27e7</w:t></w:r>", rep_eq, xml, flags=re.S)
assert "\u27e6" not in xml, "unreplaced placeholder"
assert n_in == len(inline) and n_eq == len(display), (n_in, len(inline), n_eq, len(display))
zout = zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED)
for it in zin.infolist():
    if it.filename.endswith("/"):
        continue
    zout.writestr(it, xml.encode("utf8") if it.filename == "word/document.xml" else zin.read(it.filename))
zout.close()
print(f"ok: {n_in} inline, {n_eq} display equations, {len(refs)} refs, {fign} figs, {tabn} tables -> {out}")
