import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from data import ROOT, load

df = load()
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
df.groupby("Month").Revenue.mean().sort_values().plot.bar(ax=ax[0], title="Purchase rate by month")
df.groupby("VisitorType").Revenue.mean().plot.bar(ax=ax[1], title="Purchase rate by visitor type")
df.groupby(df.PageValues > 0).Revenue.mean().plot.bar(ax=ax[2], title="Purchase rate: PageValues > 0")
plt.tight_layout()
plt.savefig(ROOT / "results" / "eda.png", dpi=120)
print("rows after dropping duplicates:", len(df), " purchase rate:", round(df.Revenue.mean(), 4))
print(df.groupby("Month").Revenue.agg(["size", "mean"]).round(3))
