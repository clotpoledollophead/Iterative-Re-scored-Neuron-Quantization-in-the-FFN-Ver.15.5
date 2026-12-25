import sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import parse_xml
from docx.oxml.ns import qn

M = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
FIG, OUT = sys.argv[1], sys.argv[2]
STATUS = sys.argv[3:]  # status.json files (main campaign run first, then side-GPU runs); fill the tables


# ---------- OMML helpers ----------
def esc(t): return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')
def r(t, plain=False):
    pr = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ''
    return f'<m:r>{pr}<m:t xml:space="preserve">{esc(t)}</m:t></m:r>'
def e(*xs): return '<m:e>' + ''.join(xs) + '</m:e>'
def sub(b, s): return f'<m:sSub>{e(b)}<m:sub>{s}</m:sub></m:sSub>'
def sup(b, s): return f'<m:sSup>{e(b)}<m:sup>{s}</m:sup></m:sSup>'
def subsup(b, s, p): return f'<m:sSubSup>{e(b)}<m:sub>{s}</m:sub><m:sup>{p}</m:sup></m:sSubSup>'
def acc(b, ch): return f'<m:acc><m:accPr><m:chr m:val="{ch}"/></m:accPr>{e(b)}</m:acc>'
def hat(b): return acc(b, '\u0302')
def bar(b): return acc(b, '\u0305')
def delim(x, a='(', b=')'): return f'<m:d><m:dPr><m:begChr m:val="{a}"/><m:endChr m:val="{b}"/></m:dPr>{e(x)}</m:d>'
def frac(n, d): return f'<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>'
def nsum(lo, hi, body): return f'<m:nary><m:naryPr><m:chr m:val="∑"/></m:naryPr><m:sub>{lo}</m:sub><m:sup>{hi}</m:sup>{e(body)}</m:nary>'
def omath(*xs): return f'<m:oMath {M}>' + ''.join(xs) + '</m:oMath>'
def omathpara(*xs): return f'<m:oMathPara {M}><m:oMath>' + ''.join(xs) + '</m:oMath></m:oMathPara>'

zj, dj = sub(r('z'), r('j')), sub(r('d'), r('j'))
zh, dh = sub(hat(r('z')), r('j')), sub(hat(r('d')), r('j'))
Ex = sub(r('𝔼'), r('x'))
ur = sub(r('u'), r('r'))
uT = subsup(r('u'), r('r'), r('⊤'))
gT = sup(r('g'), r('⊤'))
rho = sub(bar(r('ρ')), r('r'))

eq_score = [sub(r('s'), r('j')), r('='), sub(r('B'), r('j')), r('+'), r('λH'), sub(r('S'), r('j')), r('+'), r('μ'), sub(r('D'), r('j'))]
eq_B = [sub(r('B'), r('j')), r('='), Ex, sup(delim(zj + dj + r('−') + zh + dh, '‖', '‖'), r('2'))]
eq_S = [sub(r('S'), r('j')), r('='), nsum(r('r=1'), r('128'), rho + Ex + sup(delim(zj + uT + dj + r('−') + zh + uT + dh), r('2')))]
eq_D = [sub(r('D'), r('j')), r('='), Ex, frac(sup(delim(zj + gT + dj + r('−') + zh + gT + dh), r('2')), sup(delim(r('g'), '‖', '‖'), r('2')))]

inline = {
    'zj_def': [zj, r('='), r('σ'), delim(sub(sup(r('w'), r('g')), r('j')) + r('x')), delim(sub(sup(r('w'), r('u')), r('j')) + r('x'))],
    'j': [r('j')], 'dj': [dj], 'ur': [ur], 'rho': [rho], 'sumrho': [f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="subSup"/><m:supHide m:val="1"/></m:naryPr><m:sub>{r("r")}</m:sub><m:sup/>{e(rho)}</m:nary>', r('=1')],
    'g': [r('g')], 'H': [r('H=2560')], 'lm': [r('λ=μ=1')], 'Bj': [sub(r('B'), r('j'))], 'Sj': [sub(r('S'), r('j'))], 'Dj': [sub(r('D'), r('j'))],
}

# ---------- document ----------
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
for side in ('left_margin', 'right_margin'): setattr(sec, side, Cm(2.2))
sec.top_margin = sec.bottom_margin = Cm(2.0)

st = doc.styles['Normal']
st.font.name = 'Times New Roman'; st.font.size = Pt(11)
st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
st.paragraph_format.space_after = Pt(6); st.paragraph_format.line_spacing = 1.1
for name, size, before in (('Title', 17, 0), ('Heading 1', 13, 10)):
    h = doc.styles[name]; h.font.name = 'Times New Roman'; h.font.size = Pt(size); h.font.bold = True
    h.font.color.rgb = RGBColor(0x19, 0x19, 0x19)
    h.paragraph_format.space_before = Pt(before); h.paragraph_format.space_after = Pt(4); h.paragraph_format.keep_with_next = True
    rpr = h.element.get_or_add_rPr(); rf = rpr.find(qn('w:rFonts'))
    if rf is None: rf = parse_xml(f'<w:rFonts {M}/>'); rpr.append(rf)
    for a in ('w:ascii', 'w:hAnsi', 'w:cs', 'w:eastAsia'): rf.set(qn(a), 'Times New Roman')
    for a in ('w:asciiTheme', 'w:hAnsiTheme', 'w:cstheme', 'w:eastAsiaTheme'):
        if rf.get(qn(a)) is not None: del rf.attrib[qn(a)]


def para(*segs, style=None, align=None, size=None, italic_all=False):
    """segs: str (plain), ('b', s), ('i', s), ('c', s) code, ('m', key) inline math."""
    p = doc.add_paragraph(style=style)
    if align: p.alignment = align
    for s in segs:
        if isinstance(s, str): kind, txt = 't', s
        else: kind, txt = s
        if kind == 'm':
            p._p.append(parse_xml(omath(*inline[txt])))
            continue
        run = p.add_run(txt)
        run.bold = kind == 'b'; run.italic = kind == 'i' or italic_all
        if kind == 'c': run.font.name = 'Courier New'; run.font.size = Pt(10)
        if size: run.font.size = Pt(size)
    return p


def equation(xs):
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2)
    p._p.append(parse_xml(omathpara(*xs)))


WIDE = {'HellaSwag': 2.05, 'WinoGrande': 2.25, 'KL': 1.15, 'Saving': 1.45}
def table(header, rows):
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = 'Table Grid'; t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    fixed = sum(WIDE[h] for h in header if h in WIDE)
    other = (16.6 - fixed) / sum(h not in WIDE for h in header)
    ws = [WIDE.get(h, other) for h in header]
    for gc, w in zip(t._tbl.tblGrid.findall(qn('w:gridCol')), ws): gc.set(qn('w:w'), str(int(w * 567)))
    for i, row in enumerate([header] + rows):
        for j, val in enumerate(row):
            c = t.cell(i, j); c.width = Cm(ws[j])
            c.text = ''; pr = c.paragraphs[0]; pr.paragraph_format.space_after = Pt(0)
            pr.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = pr.add_run(val); run.font.size = Pt(9); run.bold = i == 0
            if i == 0:
                c._tc.get_or_add_tcPr().append(parse_xml(f'<w:shd {M} w:val="clear" w:color="auto" w:fill="EDEDED"/>'))
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


TASKS = ['ARC-C', 'ARC-E', 'BoolQ', 'HellaSwag', 'OBQA', 'PIQA', 'SIQA', 'WinoGrande']
D = '—'

doc.add_paragraph('Iterative Re-scored Neuron Quantization (STRIP v15.5) on Qwen3-4B', style='Title')
para(('i', 'Blank cells (—) are experiments still running.'))

doc.add_paragraph('1. Introduction', style='Heading 1')
para('Serving a large language model is mainly a memory problem: each generated token reads every weight, so checkpoint size decides which devices can host the model and how fast it responds. In Qwen3-4B, about two-thirds of the parameters sit in the MLP blocks, the natural target for compression.')
para('Quantizing every weight to one or two bits usually breaks the model, because the weights are not equally important. A few channels carry large activations or task-critical features, and errors there spread through every later layer, while many others tolerate a crude approximation. Mixed precision exploits this difference: it keeps the sensitive parts in BF16 and pushes the rest to 1 bit, reaching the same saving with far less damage. We choose precision per MLP ', ('i', 'neuron'), ', meaning row ', ('m', 'j'), ' of ', ('c', 'gate_proj'), ', row ', ('m', 'j'), ' of ', ('c', 'up_proj'), ' and column ', ('m', 'j'), ' of ', ('c', 'down_proj'), '. A neuron is a natural functional unit, and treating it as a whole keeps the storage format structured.')
para('The hard question is which neurons to quantize. Our earlier method, STRIP v15.1, scored neurons once on the original model, but that ranking goes stale once thousands of neurons have been quantized. v15.5, ', ('i', 'Iterative Re-scored Neuron Quantization'), ' (IRNQ), instead compresses gradually and re-scores the current model at every step.')

doc.add_paragraph('2. Methodology', style='Heading 1')
para('Quantized weights keep only their sign, plus one scale (mean |w|) per group of 64. For neuron ', ('m', 'j'), ' with activation ', ('m', 'zj_def'), ' and ', ('c', 'down_proj'), ' column ', ('m', 'dj'), ', hats denote the 1-bit versions. Its score sums the output error ', ('m', 'Bj'), ', the error along task-relevant SVD directions ', ('m', 'Sj'), ', and the error along the answer gradient ', ('m', 'Dj'), ':')
for x in (eq_score, eq_B, eq_S, eq_D): equation(x)
para('where ', ('m', 'ur'), ' are the top left singular vectors of ', ('c', 'down_proj'), ', ', ('m', 'rho'), ' their normalized task relevance (', ('m', 'sumrho'), '), ', ('m', 'g'), ' the gradient of the answer margin with respect to the MLP output, ', ('m', 'H'), ' the hidden size, and ', ('m', 'lm'), '. Lower scores mean safer to quantize.')
para('The whole-model saving target ρ is reached over 32 rounds on a linear schedule. In each round, IRNQ runs the current mixed model on calibration data and recomputes gradients and scores. It then picks the per-layer count whose exact serialized size meets the round\'s target, and quantizes the lowest-scoring BF16 neurons in every layer. Quantized neurons are never restored, and no weights are retrained.')
para('Each model is calibrated on 64k tokens from one task, at savings of 0.2, 0.3, 0.4 or 0.5. Every model is evaluated zero-shot on 8 tasks with lm-eval-harness, giving 32 models in total.')

doc.add_paragraph('3. Results', style='Heading 1')
para(('b', 'Table 1. '), 'Accuracy of the model calibrated on ARC-C, evaluated on all 8 tasks, and final KL to the original model\'s answers.', size=10)
KEYS = ['arcc', 'arce', 'boolq', 'hellaswag', 'obqa', 'piqa', 'siqa', 'winogrande']
SAVINGS = ['0.2', '0.3', '0.4', '0.5']
import json
models = {}
for path in STATUS:
    for k, m in json.load(open(path))['models'].items():
        if m.get('status') == 'complete' and k not in models: models[k] = m
def done(task, sv):
    m = models.get(f'{task}/{sv}')
    return m if m and m.get('status') == 'complete' else None
def acc(m, ev): return f"{m['datasets'][ev]['acc']:.3f}" if m and ev in m.get('datasets', {}) else D
rows1 = [['BF16'] + [D] * 8 + ['0']]
for sv in SAVINGS:
    m = done('arcc', sv)
    rows1.append([sv] + [acc(m, ev) for ev in KEYS] + [f"{m['final_kl']:.2f}" if m else D])
table(['Saving'] + TASKS + ['KL'], rows1)
para(('b', 'Table 2. '), 'Accuracy of each model on its own calibration task.', size=10)
table(['Saving'] + TASKS, [[sv] + [acc(done(t, sv), t) for t in KEYS] for sv in SAVINGS])
para(f'So far {sum(1 for m in models.values())} of the 32 models are finished, and an audit of every round of each found no deviation from the specification. At 20% saving, 66% of MLP neurons are 1-bit and every model remains usable. Calibrating on a task usually helps that task a little (SIQA 0.473 against 0.426 when calibrated on ARC-C), but the cost elsewhere depends on the calibration set: BoolQ calibration drops OBQA to 0.184 and averages 0.50 over the 8 tasks, against 0.55–0.56 for ARC-C, ARC-E and OBQA. Their 1-bit sets differ too (Jaccard 0.71 between ARC-C and ARC-E, 0.26–0.32 between BoolQ and the others).')
para('Every calibration task collapses beyond 30% saving: ARC-C, ARC-E and SIQA at 40%, BoolQ already at 30%, and all at 50%, with several tasks below chance. KL to the original model does not reliably warn of this: for ARC-E at 40% it stays below 0.7 for 25 rounds before climbing to 9.2, while BoolQ at 30% ends at 0.52 with the transfer tasks at chance, since KL only covers the calibration task\'s answer options. The answer-gradient term is inert: one direction captures about 1/H of the error, so with μ = 1 it is 0.002% of the score and removing it changes no selection.')
para('Re-scoring changes the selection (by round 25, a round\'s additions overlap the round-1 ranking by only 0.1), yet a one-shot control at 20% is about as accurate (ARC-C 0.446). Figure 1 shows the break point: below it only 1.5–3.5% of neurons ranked beyond k are 1-bit, while at 40% 37.5% (ARC-C) and 38.1% (ARC-E) are, mostly in layers 5–33.')
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.keep_with_next = True
p.add_run().add_picture(FIG, width=Cm(15.5))
para(('b', 'Figure 1. '), 'Left: share of 1-bit neurons by final-round score rank (dashed: perfect agreement). Right: per layer, the share of k explained by the final ranking.', size=10)

doc.add_paragraph('4. Conclusion and future work', style='Heading 1')
para('IRNQ works as specified and keeps a usable model at 20% saving, but every calibration task breaks between 30% and 40%. Re-scoring brings no clear gain over one-shot selection, the answer-gradient term is inert, and the calibration task decides which abilities survive. ' f'Next come the remaining {32 - len(models)} models, the BF16 and one-shot baselines, and a rerun with μ ≈ H. The recomputed scores should also set per-layer budgets and undo stale choices, and the schedule should stop on a held-out multi-task check, not the calibration KL that missed the BoolQ collapse.')

doc.save(OUT)
print(OUT)
