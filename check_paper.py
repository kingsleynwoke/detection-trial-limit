"""Check the numbers of the manuscript against the measured records and the exact formulas."""
import json, math, pathlib
from scipy.stats import binom
H = pathlib.Path(__file__).resolve().parent
t = (H/"manuscript/Paper_4.tex").read_text(encoding="utf-8"); R = json.load(open(H/"paper_numbers.json")); N = 0
def has(x):
    global N
    assert x in t, x
    N += 1
z = R["cuts"]["0"]
# Table 2, recounted here from the digit files without using make_paper.py
rows = []
for f, k, name in (("III4", 7, ["Panel " + m for m in ("P1", "P2", "P3", "U1", "U2", "E1", "E2")]), ("weld", 3, ["Weld " + m for m in ("P1", "P2", "P3")])):
    d = [l.split() for l in open(H/f"data/{f}.txt")]; d = [x[2] for x in d if len(x) == 3 and x[2] != "---"]
    for j in range(k):
        c = [int(x[j]) for x in d]; n = len(c); s = sum(c)/3/n; a = c.count(3)
        lo, hi = 0., 1.                       # upper 95% limit by bisection on the binomial law
        for _ in range(80):
            q = (lo+hi)/2; lo, hi = (q, hi) if binom.cdf(a, n, q) > .05 else (lo, q)
        rows.append((name[j], n, s, a, s**-3, 1/hi))
for (name, n, s, a, i, u), r in zip(rows, z):
    assert (n, a) == (r["n"], r["all3"]) and abs(i-r["independent"]) < 1e-6 and abs(u-r["justified"]) < 1e-6
    assert a > n*s**3
    has(f"{name} & {n} & {100*s:.1f} & {n*s**3:.1f} & {a} & {i:,.0f} & {u:.1f}\\\\")
# Table 1 and the limit
F = (2, 5, 10, 20, 50, 100, 1000); need = [next(n for n in range(1, 4000) if (1-1/f)**n <= .05) for f in F]
has("Cracks needed & " + " & ".join(f"{n:,}" for n in need)); assert all(R["need"][str(f)] == n for f, n in zip(F, need))
S = (10, 29, 59, 60, 100, 139, 238); cap = [1/(1-.05**(1/n)) for n in S]
has("Largest $F$ & " + " & ".join(f"{x:.1f}" for x in cap))
for n in range(1, 2000): assert n/-math.log(.05) < 1/(1-.05**(1/n)) < n/-math.log(.05)+1
has(f"chance of at most {.05/.99**29:.3f}"); assert abs(R["eight_of_ten"]-2.0) < .05; has(f"need {next(n for n in range(1, 4000) if (1-1/200)**n <= .05)} flaws")
W = rows[7:]; r = [x[4]/x[5] for x in W]; has(f"{min(r):.0f} to {max(r):.0f} times larger"); has(f"{min(x[3] for x in W)} to {max(x[3] for x in W)} cracks were missed every time")
P = rows[:7]; has(f"justified factors are {min(x[5] for x in P):.1f} to {max(x[5] for x in P):.1f}")
print(N, "values agree. All ten procedures: more cracks missed by all three operators than independence predicts.")
