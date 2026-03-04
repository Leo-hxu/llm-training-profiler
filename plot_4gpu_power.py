import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")   # 关键：无图形界面也能保存png
import matplotlib.pyplot as plt

csv_path = sys.argv[1]
title = sys.argv[2] if len(sys.argv) > 2 else "4-GPU Power Trace"
out_png = sys.argv[3] if len(sys.argv) > 3 else csv_path.replace(".csv", "_4GPU_power.png")

df = pd.read_csv(csv_path)
df.columns = [c.strip() for c in df.columns]

# 清洗数值字段（把 "24.61 W" / "0 %" / "123 MiB" 变成数字）
df["power.draw [W]"] = (
    df["power.draw [W]"].astype(str).str.replace(r"[^\d\.\-]+", "", regex=True)
)
df["power.draw [W]"] = pd.to_numeric(df["power.draw [W]"], errors="coerce")

df["timestamp"] = pd.to_datetime(df["timestamp"].astype(str).str.strip(), errors="coerce")
df = df.dropna(subset=["timestamp", "power.draw [W]"])

t0 = df["timestamp"].min()
df["t_sec"] = (df["timestamp"] - t0).dt.total_seconds()

fig, axes = plt.subplots(2, 2, figsize=(14, 5), sharex=True, sharey=True)
axes = axes.flatten()

for gpu in range(4):
    ax = axes[gpu]
    d = df[df["index"] == gpu].sort_values("t_sec")
    ax.plot(d["t_sec"], d["power.draw [W]"])
    ax.set_title(f"GPU {gpu}")
    ax.grid(True, linestyle=":", alpha=0.8)

fig.suptitle(title, fontsize=16, fontweight="bold")
fig.supxlabel("Time (s)")
fig.supylabel("Power (W)")
plt.tight_layout(rect=[0.03, 0.05, 0.99, 0.92])
plt.savefig(out_png, dpi=200)
print("Saved:", out_png)
