from common import *

d = pd.read_csv("matched.csv")
assert len(d) == 1104 and (d.U <= 0.05).all() and (d.longU <= d.cap).all()
assert d.B.max() <= 112
d["fixed"] = [capital(b, 5, ARCHS.index(a), cfg) for b, a in zip(d.B, d.arch)]
d["gain"] = d.Cstat - d.costU
d["gap"] = d.Cstat - d.fixed
d["site_win"] = d.gain > 0
d["robust"] = d.gain > crf(cfg) * 100
d["cannot"] = d.gap < 0
d["K_break"] = 500 + d.gain / crf(cfg)
d.to_csv("economics.csv", index=False)
print(d.groupby("cap")[["site_win", "robust", "cannot"]].sum())
print(d.groupby(["cap", "policy"]).size())
print(d.groupby(["cap", "site"]).site_win.sum().groupby("cap").value_counts())
print(d.groupby("cap")[["K_break", "B", "Bstat", "cost", "costU"]].median())
six = d[d.site.isin(["Sito6", "Sito9", "Sito8", "SK200", "SK126", "SK33"])]
print(six.groupby("cap").site_win.sum())
print("per-site medians")
print(d.groupby(["cap", "site"]).margin.median().groupby("cap").median())
