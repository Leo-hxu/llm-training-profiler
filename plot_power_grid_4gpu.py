import os, sys
import pandas as pd
import matplotlib.pyplot as plt

def main(csv_path: str):
    df = pd.read_csv(csv_path)

    # coerce numeric
    for c in ["timestamp","gpu","power_w"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["timestamp","gpu","power_w"])

    # time align to start at 0
    t0 = df["timestamp"].min()
    df["t"] = df["timestamp"] - t0

    gpus = sorted(df["gpu"].unique())
    n = len(gpus)

    # make 2x2 grid if up to 4 gpus, else auto grid
    if n <= 4:
        nrows, ncols = 2, 2
    else:
        ncols = 2
        nrows = (n + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 6), sharex=True, sharey=True)
    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    # plot per gpu
    for i, gpu in enumerate(gpus):
        ax = axes[i]
        sub = df[df["gpu"] == gpu].sort_values("t")
        ax.plot(sub["t"], sub["power_w"])  # default matplotlib color = blue
        ax.set_title(f"GPU {int(gpu)}", fontsize=10)
        ax.grid(True, alpha=0.3)

    # hide extra axes
    for j in range(len(gpus), len(axes)):
        axes[j].axis("off")

    # labels
    fig.supylabel("Power (W)")
    fig.supxlabel("Time (s)")

    # title from filename
    base = os.path.basename(csv_path).replace("_power.csv", "").replace(".csv", "")
    fig.suptitle(base, fontsize=12)

    fig.tight_layout(rect=[0, 0.03, 1, 0.93])

    out_png = csv_path.replace(".csv", "_grid.png")
    fig.savefig(out_png, dpi=200)
    print(out_png)

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python plot_power_grid_4gpu.py <power.csv>")
        sys.exit(1)
    main(sys.argv[1])
