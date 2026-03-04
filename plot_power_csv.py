import sys, pandas as pd
import matplotlib.pyplot as plt

csv_path = sys.argv[1]
title = sys.argv[2] if len(sys.argv) > 2 else csv_path

df = pd.read_csv(csv_path)
# Ensure numeric
for c in ["timestamp","gpu","power_w","util_gpu","util_mem","mem_used_mb","mem_total_mb","temp_c"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=["timestamp","gpu","power_w"])

# Align time to start at 0
t0 = df["timestamp"].min()
df["t"] = df["timestamp"] - t0

out_png = csv_path.replace(".csv", ".png")

plt.figure()
for gpu_id in sorted(df["gpu"].unique()):
    sub = df[df["gpu"] == gpu_id].sort_values("t")
    plt.plot(sub["t"], sub["power_w"], label=f"GPU {int(gpu_id)}")
plt.xlabel("Time (s)")
plt.ylabel("Power (W)")
plt.title(title)
plt.legend()
plt.tight_layout()
plt.savefig(out_png, dpi=200)
print(out_png)
