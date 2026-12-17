"""Tiny LaTeX-like to OMML converter for the manuscript (Word-native equations).

Syntax: letters -> italic variables; digits upright; \\rm{..} upright text; \\bf{..} bold italic
(vectors); \\bfu{..} bold upright (matrices are not used); \\bb{E} double-struck upright;
_x / _{..} subscript; ^x / ^{..} superscript; \\frac{a}{b}; \\sum_{a}^{b}{body};
\\abs{..} |..|; \\norm{..} ||..||; \\paren{..} auto-size ( ); \\brack{..} [ ];
\\hat{x}; \\bar{x}; \\fn{name}{arg} upright function name; Greek \\tau \\rho ...;
\\le \\ge \\times \\cdot \\in \\minus (U+2212) \\pm \\neq \\to \\approx \\ldots ; '~' = thin space.
"""
from xml.sax.saxutils import escape

GREEK = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "eta": "η",
         "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "rho": "ρ", "sigma": "σ", "tau": "τ",
         "phi": "φ", "Delta": "Δ", "Sigma": "Σ", "omega": "ω", "xi": "ξ", "nu": "ν", "pi": "π", "chi": "χ", "psi": "ψ", "zeta": "ζ", "Pi": "Π"}
SYM = {"le": "≤", "ge": "≥", "times": "×", "cdot": "⋅", "in": "∈", "minus": "−", "pm": "±",
       "neq": "≠", "to": "→", "approx": "≈", "leftarrow": "←", "ldots": "…", "infty": "∞", "notin": "∉",
       "setminus": "∖", "cup": "∪", "cap": "∩", "subset": "⊂", "forall": "∀", "propto": "∝"}
FONT = '<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'


def run(t, sty=None, scr=None):
    pr = ""
    if sty or scr:
        pr = "<m:rPr>" + (f'<m:scr m:val="{scr}"/>' if scr else "") + (f'<m:sty m:val="{sty}"/>' if sty else "") + "</m:rPr>"
    return f'<m:r>{pr}{FONT}<m:t xml:space="preserve">{escape(t)}</m:t></m:r>'


class P:
    def __init__(self, s):
        self.s, self.i = s, 0

    def peek(self):
        return self.s[self.i] if self.i < len(self.s) else None

    def group(self):
        """Parse {...} and return OMML for the content."""
        assert self.s[self.i] == "{", (self.s, self.i)
        self.i += 1
        out = self.seq(stop="}")
        self.i += 1
        return out

    def word(self):
        j = self.i
        while self.i < len(self.s) and self.s[self.i].isalpha():
            self.i += 1
        return self.s[j:self.i]

    def raw_group(self):
        assert self.s[self.i] == "{"
        depth, j = 0, self.i
        while True:
            c = self.s[self.i]
            depth += c == "{"
            depth -= c == "}"
            self.i += 1
            if depth == 0:
                return self.s[j + 1:self.i - 1]

    def atom(self):
        c = self.peek()
        if c == "{":
            return self.group()
        if c == "\\":
            self.i += 1
            if self.peek() in ("{", "}"):
                ch = self.s[self.i]; self.i += 1
                return run(ch, sty="p")
            w = self.word()
            if w in GREEK:
                return run(GREEK[w], sty="p" if w[0].isupper() else None)
            if w in SYM:
                return run(SYM[w], sty="p")
            if w == "rm":
                return run(self.raw_group(), sty="p")
            if w == "bf":
                return run(self.raw_group(), sty="bi")
            if w == "bfu":
                return run(self.raw_group(), sty="b")
            if w == "bb":
                return run(self.raw_group(), sty="p", scr="double-struck")
            if w == "frac":
                a = self.group(); b = self.group()
                return f"<m:f><m:num>{a}</m:num><m:den>{b}</m:den></m:f>"
            if w in ("abs", "norm", "paren", "brack", "brace"):
                e = self.group()
                b, en = {"abs": ("|", "|"), "norm": ("‖", "‖"), "paren": ("(", ")"),
                         "brack": ("[", "]"), "brace": ("{", "}")}[w]
                return (f'<m:d><m:dPr><m:begChr m:val="{escape(b)}"/><m:endChr m:val="{escape(en)}"/></m:dPr>'
                        f"<m:e>{e}</m:e></m:d>")
            if w == "hat":
                return f'<m:acc><m:accPr><m:chr m:val="̂"/></m:accPr><m:e>{self.group()}</m:e></m:acc>'
            if w == "sqrt":
                return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{self.group()}</m:e></m:rad>'
            if w == "tilde":
                return f'<m:acc><m:accPr><m:chr m:val="\u0303"/></m:accPr><m:e>{self.group()}</m:e></m:acc>'
            if w == "bar":
                return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{self.group()}</m:e></m:bar>'
            if w == "fn":
                name = self.raw_group()
                sub = ""
                if self.peek() == "_":
                    self.i += 1
                    sub = self.atom()
                arg = self.group()
                fname = run(name, sty="p")
                if sub:
                    fname = f"<m:limLow><m:e>{fname}</m:e><m:lim>{sub}</m:lim></m:limLow>"
                return f"<m:func><m:fName>{fname}</m:fName><m:e>{arg}</m:e></m:func>"
            if w == "sum":
                lo = hi = ""
                if self.peek() == "_":
                    self.i += 1; lo = self.atom()
                if self.peek() == "^":
                    self.i += 1; hi = self.atom()
                body = self.group()
                pr = '<m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>' + \
                     ("" if lo else '<m:subHide m:val="1"/>') + ("" if hi else '<m:supHide m:val="1"/>') + "</m:naryPr>"
                return f"<m:nary>{pr}<m:sub>{lo}</m:sub><m:sup>{hi}</m:sup><m:e>{body}</m:e></m:nary>"
            raise ValueError(f"unknown command \\{w} in {self.s}")
        if c == "~":
            self.i += 1
            return run(" ", sty="p")
        if c.isdigit() or c == ".":
            j = self.i
            while self.i < len(self.s) and (self.s[self.i].isdigit() or self.s[self.i] == "."):
                self.i += 1
            return run(self.s[j:self.i], sty="p")
        self.i += 1
        if c == "-":
            return run("−", sty="p")
        if c in "+=<>(),;:|/[]'!*":
            return run(c, sty="p")
        return run(c)

    def seq(self, stop=None):
        out = []
        while self.i < len(self.s) and self.peek() != stop:
            if self.peek() == " ":
                self.i += 1
                continue
            base = self.atom()
            sub = sup = None
            while self.peek() in ("_", "^"):
                op = self.s[self.i]; self.i += 1
                a = self.atom()
                if op == "_":
                    sub = a
                else:
                    sup = a
            if sub is not None and sup is not None:
                base = f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"
            elif sub is not None:
                base = f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"
            elif sup is not None:
                base = f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"
            out.append(base)
        return "".join(out)


def omml(s):
    return "<m:oMath>" + P(s).seq() + "</m:oMath>"


if __name__ == "__main__":
    print(omml(r"\hat{\bf{x}} = \frac{\sum_{k \in \rm{K}}{w_k \bf{x}_k}}{\sum_{k}{w_k}}"))
