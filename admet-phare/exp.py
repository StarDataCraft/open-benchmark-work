"""Fast experiment loop for ADMET: one LightGBM config, cluster CV, macro RAE.

The baseline for THIS config is measured here too, so a change is always compared against
the same model under the same folds -- not against the full ensemble's published number.
"""
import sys, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from common import *
warnings.filterwarnings('ignore')

E = dict(objective='regression_l1', n_estimators=1800, learning_rate=0.015, num_leaves=15,
         min_child_samples=40, subsample=0.8, subsample_freq=1, colsample_bytree=0.3,
         reg_lambda=1.0, verbose=-1, n_jobs=2)
logit = lambda y, hi: np.log(np.clip(y, 1e-6, hi) / (hi * 1.0001 - np.clip(y, 1e-6, hi)))
ilogit = lambda p, hi: hi * 1.0001 / (1 + np.exp(-p))
TF = {'HLM_CLint': (lambda y: np.log10(y), lambda p: 10 ** p),
      'MDCK-MDR1_Papp': (lambda y: np.log10(y), lambda p: 10 ** p),
      'PPB_fu': (lambda y: logit(y, 1.0), lambda p: np.clip(ilogit(p, 1.0), 1e-6, 0.9999)),
      'RPTEC_Cytotoxicity': (lambda y: logit(y, 100.0),
                             lambda p: np.clip(ilogit(p, 100.0), 1e-6, 99.99))}


def evaluate(XTR, tr, fold, w=None, eps=REG, tag=''):
    out = {}
    for ep in eps:
        f_, i_ = TF[ep]
        y_lin = tr[ep].values; m = ~np.isnan(y_lin)
        yl = y_lin[m]; yt = f_(yl); ys = to_scored(yl, ep); fi = fold[m]; Xi = XTR[m]
        wi = None if w is None else w[m]
        p = np.zeros(len(yl))
        for f in range(5):
            v = fi == f
            mdl = lgb.LGBMRegressor(**E, random_state=0)
            mdl.fit(Xi[~v], yt[~v], sample_weight=None if wi is None else wi[~v])
            p[v] = mdl.predict(Xi[v])
        r = rae(ys, to_scored(np.clip(i_(p), 1e-9, None), ep))
        out[ep] = float(r)
    out['macro'] = float(np.mean([out[e] for e in eps]))
    if tag:
        print('%-28s ' % tag + '  '.join('%s=%.4f' % (e.split('_')[0][:6], out[e]) for e in eps)
              + '  macro=%.4f' % out['macro'], flush=True)
    return out


if __name__ == '__main__':
    Xtr, Xte, tr, te, raw, meta = load(); fold = folds()
    t = time.time()
    evaluate(Xtr.values, tr, fold, tag='baseline (single model E)')
    print('took %.0fs' % (time.time() - t))
