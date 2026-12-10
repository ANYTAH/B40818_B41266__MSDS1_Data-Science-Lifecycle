"""Shared model classes so the notebooks, the pickles and the Streamlit app all use the same code."""
import re, numpy as np, pandas as pd, scipy.stats as st
import statsmodels.api as sm, statsmodels.formula.api as smf
from patsy import dmatrix

class StatGamma:
    """Gamma GLM (log link) on Exam_Score. P(fail) = P(score < cutoff) from the fitted Gamma distribution."""
    def __init__(self, formula, mu_att, mu_hrs, cutoff=65):
        self.formula, self.mu_att, self.mu_hrs, self.cutoff = formula, mu_att, mu_hrs, cutoff
    def _prep(self, X):
        d = X.copy(); d['Att_c'] = d.Attendance - self.mu_att; d['Hrs_c'] = d.Hours_Studied - self.mu_hrs; return d
    def fit(self, X, score):
        d = self._prep(X); y_ = np.asarray(score, dtype=float)
        rhs = self.formula.split('~', 1)[1]
        Xm = dmatrix(rhs, d, return_type='dataframe')
        res = sm.GLM(y_, Xm, family=sm.families.Gamma(sm.families.links.Log())).fit()
        self.params_, self.scale_ = res.params.copy(), float(res.scale)
        self.aic_, self.llf_ = res.aic, res.llf
        self.conf_int_ = res.conf_int(); self.pvalues_ = res.pvalues
        return self
    @staticmethod
    def _col(name, d):
        if ':' in name:
            out = np.ones(len(d))
            for part in name.split(':'): out = out * StatGamma._col(part, d)
            return out
        if name == 'Intercept': return np.ones(len(d))
        m = re.match(r'C\((\w+)\)\[T\.(.+)\]$', name)
        if m: return (d[m.group(1)].astype(str).values == m.group(2)).astype(float)
        return d[name].astype(float).values
    def predict_score(self, X):
        d = self._prep(X)
        eta = sum(self.params_[n] * self._col(n, d) for n in self.params_.index)
        return np.exp(eta)
    def predict_proba(self, X):
        mu = self.predict_score(X); p = st.gamma.cdf(self.cutoff, a=1/self.scale_, scale=mu*self.scale_)
        return np.c_[1-p, p]
    def score_interval(self, X, alpha=0.05):
        mu = self.predict_score(X); a = 1/self.scale_
        return st.gamma.ppf(alpha/2, a=a, scale=mu*self.scale_), st.gamma.ppf(1-alpha/2, a=a, scale=mu*self.scale_)
