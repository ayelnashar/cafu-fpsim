// spec.json -> raw.docx (IEEE Access-like layout: Letter, Times New Roman, two-column body)
const fs = require("fs");
const D = require("docx");
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  BorderStyle, ShadingType, TabStopType, SectionType, LevelFormat, HeightRule } = D;
const S = JSON.parse(fs.readFileSync("spec.json", "utf8"));
const FONT = "Times New Roman";
const COLW = 5040, GAP = 360;
let im = 0;

function rr(runs, size = 20, extra = {}) {
  return runs.map(r => {
    if (r.m !== undefined) return new TextRun({ text: `⟦IM${r.m}⟧`, font: FONT, size });
    return new TextRun({ text: r.t, font: FONT, size, bold: !!r.b, ...extra });
  });
}
function pngSize(f) {
  const b = fs.readFileSync(f);
  return [b.readUInt32BE(16), b.readUInt32BE(20)];
}
const body = [];
for (const b of S.body) {
  if (b.k === "h1") body.push(new Paragraph({ style: "H1", children: [new TextRun({ text: b.t })] }));
  else if (b.k === "h2") body.push(new Paragraph({ style: "H2", children: [new TextRun({ text: b.t })] }));
  else if (b.k === "p") body.push(new Paragraph({ style: b.ni ? "BodyNI" : "Body", children: rr(b.r) }));
  else if (b.k === "bul") body.push(new Paragraph({ style: "Body", numbering: { reference: "bul", level: 0 }, children: rr(b.r) }));
  else if (b.k === "eq") body.push(new Paragraph({
    style: "Eq", tabStops: [{ type: TabStopType.CENTER, position: COLW / 2 }, { type: TabStopType.RIGHT, position: COLW }],
    children: [new TextRun({ text: "\t", font: FONT, size: 20 }), new TextRun({ text: `⟦EQ${b.i}⟧`, font: FONT, size: 20 }),
      new TextRun({ text: `\t(${b.n})`, font: FONT, size: 20 })] }));
  else if (b.k === "fig") {
    const [w, h] = pngSize(b.f); const W = 3.4 * 96; const H = W * h / w;
    body.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 60 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(b.f), transformation: { width: W, height: H },
        altText: { title: `Figure`, description: "figure", name: `fig${im++}` } })] }));
    body.push(new Paragraph({ style: "Cap", children: rr(b.r, 16) }));
  } else if (b.k === "alg") {
    const line = { style: BorderStyle.SINGLE, size: 6, color: "000000" };
    const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
    const paras = [new Paragraph({ spacing: { after: 40 }, border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "000000", space: 2 } },
      children: [new TextRun({ text: b.title, font: FONT, size: 17, bold: true })] })]
      .concat(b.lines.map(l => new Paragraph({ spacing: { after: 20 }, indent: { left: 160, hanging: 160 }, children: rr(l, 17) })));
    body.push(new Paragraph({ spacing: { before: 120 }, children: [] }));
    body.push(new Table({ width: { size: COLW, type: WidthType.DXA }, columnWidths: [COLW], rows: [new TableRow({ cantSplit: true,
      children: [new TableCell({ width: { size: COLW, type: WidthType.DXA }, margins: { top: 40, bottom: 40, left: 60, right: 60 },
        borders: { top: line, bottom: line, left: none, right: none }, children: paras })] })] }));
    body.push(new Paragraph({ spacing: { after: 120 }, children: [] }));
  } else if (b.k === "tab") {
    body.push(new Paragraph({ style: "TabNo", children: [new TextRun({ text: `TABLE ${b.n}` })] }));
    body.push(new Paragraph({ style: "TabCap", children: rr(b.cap, 16) }));
    const tw = b.w.reduce((a, c) => a + c, 0);
    const line = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
    const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
    const mk = (cells, hdr, last) => new TableRow({ tableHeader: hdr, cantSplit: true, children: cells.map((c, j) =>
      new TableCell({ width: { size: b.w[j], type: WidthType.DXA },
        margins: { top: 30, bottom: 30, left: 60, right: 60 },
        borders: { top: hdr ? line : none, bottom: (hdr || last) ? line : none, left: none, right: none },
        children: [new Paragraph({ keepNext: !last, alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: [new TextRun({ text: c, font: FONT, size: 16, bold: hdr })] })] })) });
    const rows = [mk(b.head, true, false)].concat(b.rows.map((r, i) => mk(r, false, i === b.rows.length - 1)));
    body.push(new Table({ width: { size: tw, type: WidthType.DXA }, columnWidths: b.w, alignment: AlignmentType.CENTER, rows }));
    if (b.notes) body.push(new Paragraph({ style: "Note", children: rr(b.notes, 15) }));
    else body.push(new Paragraph({ style: "Note", children: [] }));
  }
}
body.push(new Paragraph({ style: "H1", children: [new TextRun({ text: "REFERENCES" })] }));
for (const r of S.refs) {
  const m = r.match(/^(\[\d+\]) (.*)$/);
  body.push(new Paragraph({ style: "Ref", tabStops: [{ type: TabStopType.LEFT, position: 400 }],
    children: [new TextRun({ text: m[1] + "\t" }), new TextRun({ text: m[2] })] }));
}

const front = [
  new Paragraph({ style: "Title", children: [new TextRun({ text: S.title })] }),
  new Paragraph({ style: "Auth", children: [new TextRun({ text: S.author })] }),
  new Paragraph({ style: "Aff", children: [new TextRun({ text: S.affil })] }),
  new Paragraph({ style: "Aff", spacing: { after: 240 }, children: [new TextRun({ text: S.corr })] }),
  new Paragraph({ style: "AbsHead", children: [new TextRun({ text: "ABSTRACT" })] }),
  new Paragraph({ style: "Abs", children: rr(S.abstract, 18) }),
  new Paragraph({ style: "AbsHead", children: [new TextRun({ text: "INDEX TERMS" })] }),
  new Paragraph({ style: "Abs", border: { bottom: { style: BorderStyle.SINGLE, size: 6, color: "000000", space: 6 } },
    spacing: { after: 240 }, children: [new TextRun({ text: S.index, font: FONT, size: 18 })] }),
];
const ps = (id, run, para) => ({ id, name: id, basedOn: "Normal", next: "Body", quickFormat: true,
  run: { font: FONT, size: 20, ...run }, paragraph: { spacing: { before: 0, after: 0 }, ...para } });
const page = { size: { width: 12240, height: 15840 }, margin: { top: 1080, bottom: 1080, left: 900, right: 900 } };
const doc = new Document({
  creator: "A. Elnashar", title: S.title,
  styles: { default: { document: { run: { font: FONT, size: 20 } } }, paragraphStyles: [
    ps("Title", { size: 40 }, { spacing: { after: 200 }, keepNext: true }),
    ps("Auth", { size: 20, bold: true }, { spacing: { after: 60 } }),
    ps("Aff", { size: 16 }, { spacing: { after: 30 } }),
    ps("AbsHead", { size: 18, bold: true }, { spacing: { before: 60, after: 40 }, keepNext: true }),
    ps("Abs", { size: 18 }, { alignment: AlignmentType.JUSTIFIED, spacing: { after: 100 } }),
    ps("H1", { size: 20, bold: true }, { spacing: { before: 200, after: 80 }, keepNext: true, keepLines: true }),
    ps("H2", { size: 20, italics: true }, { spacing: { before: 120, after: 60 }, keepNext: true, keepLines: true }),
    ps("Body", {}, { alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 245 }, spacing: { after: 0, line: 240 } }),
    ps("BodyNI", {}, { alignment: AlignmentType.JUSTIFIED, spacing: { after: 0, line: 240 } }),
    ps("Eq", {}, { spacing: { before: 80, after: 80 } }),
    ps("Cap", { size: 16 }, { alignment: AlignmentType.JUSTIFIED, spacing: { after: 160 } }),
    ps("TabNo", { size: 16 }, { alignment: AlignmentType.CENTER, spacing: { before: 160, after: 20 }, keepNext: true }),
    ps("TabCap", { size: 16 }, { alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true }),
    ps("Note", { size: 15 }, { spacing: { before: 40, after: 160 } }),
    ps("Ref", { size: 16 }, { alignment: AlignmentType.LEFT, indent: { left: 400, hanging: 400 }, spacing: { after: 30 } }),
  ] },
  numbering: { config: [{ reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 200 } } } }] }] },
  sections: [
    { properties: { page }, children: front },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: GAP, equalWidth: true } }, children: body },
  ],
});
Packer.toBuffer(doc).then(b => fs.writeFileSync("raw.docx", b));
