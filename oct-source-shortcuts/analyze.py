"""Recomputes the numbers in the paper from results/predictions.csv.gz. Needs numpy, pandas and scipy; takes about a minute."""
import numpy as np, pandas as pd
from scipy.stats import binomtest

p = pd.read_csv('results/predictions.csv.gz'); p['ok'] = p.pred == p.y
NAME = {'tf_efficientnetv2_s': 'EfficientNetV2-S', 'convnextv2_tiny': 'ConvNeXt V2-Tiny'}
h = pd.read_csv('results/history.csv')

# Two runs did not train. They are found on validation data only.
best = h.groupby(['model', 'config', 'fold']).val_balanced_acc.max(); failed = set(best[best < .5].index)
print('runs that did not train:', {k: round(best[k], 3) for k in failed})
used = p[[k not in failed for k in zip(p.model, p.config, p.run)]]
healthy = lambda d: (d.source == 'OCTID') & (d.label == 'NORMAL')

def wilson(x, n):
    c = binomtest(int(x), int(n)).proportion_ci(method='wilson'); return f'{x}/{n} = {100 * x / n:.1f}% ({100 * c.low:.1f} to {100 * c.high:.1f})'

def balanced(frames, reps=10000, seed=1):
    "Mean recall over classes, with patients resampled jointly for all frames."
    pat = pd.concat([f[['source', 'patient']] for f in frames]).drop_duplicates(); at = {t: i for i, t in enumerate(map(tuple, pat.values))}
    cl = np.unique(frames[0].y); M = []
    for f in frames:
        i = [at[t] for t in zip(f.source, f.patient)]; j = np.searchsorted(cl, f.y); ok = np.zeros((len(at), len(cl))); n = ok.copy()
        np.add.at(ok, (i, j), f.ok); np.add.at(n, (i, j), 1); M.append((ok, n))
    g = np.random.default_rng(seed); W = (g.multinomial(len(at), np.full(len(at), 1 / len(at))) for _ in range(reps))
    return 100 * np.array([(o.sum(0) / n.sum(0)).mean() for o, n in M]), 100 * np.array([[((w @ o) / (w @ n)).mean() for o, n in M] for w in W])

ci = lambda b: '({:.1f} to {:.1f})'.format(*np.percentile(b, [2.5, 97.5]))
out = {}
for m, name in NAME.items():
    print(f'\n=== {name}'); d = used[used.model == m]; V = sorted(d.config.unique())
    for part, sel in (('all runs that trained', d), ('all runs', p[p.model == m])):
        for v in V:
            t = sel[(sel.config == v) & (sel.set == 'test') & healthy(sel)]; x = int((t.pred >= 4).sum()); out[m, part, v] = (x, len(t)); print(f'{v} healthy OCTID called diseased, {part}: {wilson(x, len(t))}')
    whole = set.intersection(*(set(d[d.config == v].run) for v in V))      # folds in which every version trained, for paired differences
    for test, q in (('standard test', (d.set == 'test') & ~healthy(d)), ('OCTDL', d.set == 'external')):
        for v in V:
            a, b = balanced([d[q & (d.config == v)]]); out[m, test, v] = a[0]; print(f'{v} balanced accuracy, {test}: {a[0]:.1f} {ci(b[:, 0])}')
        a, b = balanced([d[q & (d.config == v) & d.run.isin(whole)] for v in V])
        for i, v in enumerate(V[1:], 1): print(f'   {v} minus A, {test}: {a[i] - a[0]:+.1f} {ci(b[:, i] - b[:, 0])}')
    print(d[d.set == 'external'].groupby(['config', 'label']).ok.mean().mul(100).round(0).unstack().to_string())
    A = d[d.config == 'A']; T = A[A.set == 'test'].set_index('row')
    e = A[A.set == 'mark_erased'].set_index('row'); y, s = e[e.label == 'NORMAL'], e[e.label != 'NORMAL']; was = T.loc[y.index].pred >= 4
    print('glyph erased, misread healthy scans back to Normal:', wilson(int(((y.pred == 3) & was).sum()), int(was.sum())), '| still diseased:', wilson(int((y.pred >= 4).sum()), len(y)))
    b, c = int((T.loc[s.index].ok & ~s.ok).sum()), int((~T.loc[s.index].ok & s.ok).sum()); print(f'glyph erased, diseased OCTID correct: {T.loc[s.index].ok.sum()} -> {s.ok.sum()} of {len(s)}, McNemar p = {binomtest(b, b + c).pvalue:.1g}')
    for k in ('mark_added', 'mark_scattered'):
        z = A[A.set == k].set_index('row'); z = z[T.loc[z.index].pred == 3]; print(f'{k}, healthy Kermany moved to disease:', wilson(int((z.pred >= 4).sum()), len(z)))
    z = A[A.set == 'border_erased'].set_index('row'); print(f'border filled: {100 * (z.pred != T.loc[z.index].pred).mean():.1f}% of labels changed')

# self-check against the paper
E, C = NAME; r = 'all runs that trained'
assert [out[E, r, v][0] for v in 'ABCDE'] == [200, 178, 0, 1, 0] and [out[C, r, v] for v in 'ABCE'] == [(164, 164), (188, 206), (0, 206), (0, 165)]
assert [round(out[E, 'standard test', v], 1) for v in 'ABCDE'] == [92.3, 91.5, 91.9, 89.6, 90.7] and [round(out[C, 'standard test', v], 1) for v in 'ABCE'] == [94.9, 94.4, 93.5, 93.3]
print('\nAll checks against the paper passed.')
