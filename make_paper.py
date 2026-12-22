"""All numbers and figures of the paper. Inputs: exact formulas and the measured NASA records (Rummel et al. 1975). No assumed values."""
import json, pathlib
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.stats import beta
HERE = pathlib.Path(__file__).resolve().parent; FIG = HERE/'manuscript/figs'; SRC = HERE/'data'
AL = .05; B, O, K, L = '#205C73', '#C8553D', '#172631', '#8FA9B5'
def cp(x, n): return 1. if x >= n else float(beta.ppf(1-AL, x+1, n-x))
def ceiling(n): return 1/(1-AL**(1/n))
def need(F): return int(np.ceil(np.log(AL)/np.log(1-1/F)-1e-12))
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
  'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight', 'savefig.pad_inches': .02})
def save(f, name): f.savefig(FIG/(name+'.pdf'), metadata={'CreationDate': None})
# ---- measured records: crack length (0.001 in) and number of the three operators who missed it
M = {'III4': 'P1 P2 P3 U1 U2 E1 E2'.split(), 'weld': 'P1 P2 P3'.split()}; D = {}
for s in M:
    r = [l.split() for l in open(SRC/(s+'.txt'))]; r = [w for w in r if len(w) == 3 and w[2] != '---']
    D[s] = (np.array([int(w[1]) for w in r]), np.array([[int(c) for c in w[2][:len(M[s])]] for w in r]))
def stats(s, j, cut):
    ln, c = D[s]; c = c[ln >= cut, j]; n = len(c); x = int((c == 3).sum()); p = c.sum()/3/n
    return dict(series=s, method=M[s][j], n=n, single=float(p), all3=x, independent=float(p**-3) if p else None, justified=1/cp(x, n), no_miss=ceiling(n))
CUTS = [0, 100, 200, 300]  # 0, 2.5, 5.1 and 7.6 mm
R = {'cuts': {c: [stats(s, j, c) for s in M for j in range(len(M[s]))] for c in CUTS}}
R['need'] = {F: need(F) for F in (2, 5, 10, 20, 50, 100, 200, 1000)}; R['ceiling'] = {n: ceiling(n) for n in (10, 29, 59, 60, 100, 139, 238)}  # 10: ASME XI App. VIII; 29, 59: ENIQ 41; 60: MIL-HDBK-1823A; 100: ENIQ 36; 139, 238: Rummel
R['eight_of_ten'] = 1/cp(2, 10); R['perfect_tool_29_100'] = AL/.99**29
json.dump(R, open(HERE/'paper_numbers.json', 'w'), indent=1)
for c in CUTS:
    print('cut', c)
    for r in R['cuts'][c]: print('  ', {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
# ---- Fig 1
f, ax = plt.subplots(1, 2, figsize=(7.0, 2.75)); a = ax[0]; n = np.arange(3, 1001); y = np.array([ceiling(k) for k in n])
a.plot(n, y, color=B, lw=1.8); a.fill_between(n, y, 1e3, color=O, alpha=.09, lw=0)
for m, t, off in ((10, '10 cracks: 3.9', (7, -9)), (29, '29 cracks: 10.2', (7, -9)), (299, '299 cracks: 100', (-6, 6))):
    a.plot(m, ceiling(m), 'o', color=K, ms=4); a.annotate(t, (m, ceiling(m)), xytext=off, textcoords='offset points', fontsize=8, ha='right' if off[0] < 0 else 'left')
a.text(3.6, 235, 'cannot be justified at\nany inspection interval', color=O, fontsize=8.5); a.set_xscale('log'); a.set_yscale('log'); a.set_ylim(1, 500); a.set_xlim(3, 1000)
a.set_xlabel('Different cracks in the trial, all found'); a.set_ylabel('Largest justified risk reduction'); a.set_title('a', loc='left', fontweight='bold', fontsize=10)
a = ax[1]
for F, c in ((10, L), (20, B), (50, K), (100, O)): a.plot(n, np.minimum(1, AL/(1-1/F)**n), color=c, lw=1.6, label=f'{F}-fold')
a.axvline(29, color='.6', lw=.7, ls=':'); a.text(30, .02, '29', fontsize=8, color='.4'); a.set_xscale('log'); a.set_xlim(3, 1000); a.set_ylim(0, 1.03)
a.legend(title='Reduction needed', fontsize=8, title_fontsize=8, loc='upper left', handlelength=1.4)
a.set_xlabel('Different cracks in the trial'); a.set_ylabel('Highest chance that a perfect\ntool can be certified'); a.set_title('b', loc='left', fontweight='bold', fontsize=10)
f.tight_layout(w_pad=2); save(f, 'ceiling')
# ---- Fig 2
tab = R['cuts'][0]; f, a = plt.subplots(figsize=(3.45, 3.1)); nm = {'P': 'penetrant', 'U': 'ultrasonic', 'E': 'eddy current'}
for i, r in enumerate(tab[::-1]):
    a.plot([r['justified'], r['independent']], [i, i], color='#D5DEE2', lw=2.5, zorder=1, solid_capstyle='round'); a.plot(r['justified'], i, 'o', color=B, ms=5); a.plot(r['independent'], i, 's', mfc='white', mec=O, ms=4.6, mew=1.2)
a.set_yticks(range(10), [f"{'Weld' if r['series'] == 'weld' else 'Panel'}, {nm[r['method'][0]]} {r['method'][1]}" for r in tab[::-1]], fontsize=8); a.set_xscale('log'); a.set_xlabel('Reduction in missed cracks after three inspections')
a.plot([], [], 'o', color=B, ms=5, label='justified by the trial'); a.plot([], [], 's', mfc='white', mec=O, ms=4.6, label='assuming independence')
a.legend(fontsize=8, loc='lower center', bbox_to_anchor=(.4, 1), ncol=2, handletextpad=.2, columnspacing=1); a.tick_params(axis='y', length=0); save(f, 'nasa')
# ---- Fig 3: every length limit
f, ax = plt.subplots(1, 2, figsize=(7.0, 2.65)); cuts = np.arange(0, 451, 5); st = ['-', '--', '-.']
for a, s, t in zip(ax, ('weld', 'III4'), 'ab'):
    for j, m in enumerate(M[s]):
        a.plot(cuts*.0254, [stats(s, j, c)['justified'] for c in cuts], color={'P': B, 'U': O, 'E': L}[m[0]], ls=st[int(m[1])-1], lw=1.4, label=f"{nm[m[0]]} {m[1]}")
    a.plot(cuts*.0254, [stats(s, 0, c)['no_miss'] for c in cuts], color=K, lw=.9, ls=':', label='if no crack were missed')
    a.set_xlim(0, 11.43); a.set_ylim(0, 85 if s == 'weld' else 66); a.set_xlabel('Shortest crack included (mm)'); a.set_ylabel('Justified reduction factor'); a.set_title(t, loc='left', fontweight='bold', fontsize=10)
    a.legend(fontsize=7.5, loc='upper right', handlelength=2.2, labelspacing=.25, ncol=1 if s == 'weld' else 2, columnspacing=1)
f.tight_layout(w_pad=2); save(f, 'length')
