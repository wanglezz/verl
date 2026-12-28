"""Training curves for the multi-turn tool-agent score-centering ablation.

Source: /mnt/aie-rl/users/fangchengjie/runs/sc_toolchain_500/v2_sync_fp8_<arm>_s42/train.log
Setup: ToolChain-Math, Qwen3-8B, 500 steps, sync on-policy, batch 32,
       max_response_length=1536, tool_agent (max_assistant_turns=8, 14 turns),
       FP8_BLOCK rollout vs BF16 trainer, seed 42.
"""
import collections
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = "/mnt/aie-rl/users/fangchengjie/runs/sc_toolchain_500"
OUT = "/root/sc_training_figures"

LINE = re.compile(r"step:(\d+) - (.*)$")
KV = re.compile(
    r"([A-Za-z0-9_./@\-]+):(np\.float64\([^)]*\)|np\.int64\([^)]*\)|-?[0-9][0-9.eE+-]*|nan|inf|-inf)"
)

ARMS = [
    # key, label, color
    ("byp_reinforce_pg", "Bypass PG, no correction", "#d62728"),
    ("dec_ppo_clip_tis", "Decoupled PPO-clip + token-TIS", "#7f7f7f"),
    ("byp_reinforce_tis", "Bypass PG + token-TIS", "#1f77b4"),
    ("byp_reinforce_sc", "Bypass PG + score centering", "#ff7f0e"),
]

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 9,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.5,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04,
    }
)


def _v(s):
    if s.startswith(("np.float64(", "np.int64(")):
        s = s[s.index("(") + 1 : -1]
    try:
        return float(s)
    except ValueError:
        return None


def load(path):
    steps = collections.defaultdict(dict)
    with open(path, errors="replace") as f:
        for line in f:
            m = LINE.search(line)
            if not m:
                continue
            st = int(m.group(1))
            for k, v in KV.findall(m.group(2)):
                x = _v(v)
                if x is not None:
                    steps[st][k] = x
    return steps


def series(data, keys):
    keys = (keys,) if isinstance(keys, str) else keys
    out = []
    for s in sorted(data):
        for k in keys:
            if k in data[s]:
                out.append((s, data[s][k]))
                break
    return out


DATA = {arm: load(f"{ROOT}/v2_sync_fp8_{arm}_s42/train.log") for arm, _, _ in ARMS}


def _below_legend(fig, handles, labels, ncol=4):
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.02),
        ncol=ncol,
        frameon=False,
        columnspacing=1.2,
        handlelength=1.6,
    )


# 1. Validation accuracy
def plot_single(fname, keys, ylabel, title):
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    for arm, label, color in ARMS:
        pts = series(DATA[arm], keys)
        ax.plot([s for s, _ in pts], [v for _, v in pts], label=label, color=color)
    ax.set_xlim(0, 500)
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    handles, labels = ax.get_legend_handles_labels()
    _below_legend(fig, handles, labels, ncol=2)
    fig.savefig(f"{OUT}/{fname}")
    plt.close(fig)


plot_single(
    "val_accuracy.png",
    "val-core/toolchain_math/acc/mean@1",
    "Validation accuracy",
    "Validation accuracy (ToolChain-Math, 256 val samples)",
)

# 2. Sampler-trainer mismatch (k3 KL)
plot_single(
    "k3_kl.png",
    ("actor/rollout_corr/k3_kl", "rollout_corr/k3_kl"),
    "k3 KL (sampler vs trainer)",
    "Sampler-trainer log-prob mismatch (FP8 rollout vs BF16 trainer)",
)

# 3. Response length, clip ratio, turns
fig, axes = plt.subplots(1, 3, figsize=(10.2, 2.9))
panels = [
    (("response_length/mean",), "Response length (tokens)", "Response length"),
    (("response_length/clip_ratio",), "Clip ratio", "Truncation"),
    (("training/num_turns/mean",), "Turns per trajectory", "Turns"),
]
for ax, (keys, ylabel, title) in zip(axes, panels):
    for arm, label, color in ARMS:
        pts = series(DATA[arm], keys)
        ax.plot([s for s, _ in pts], [v for _, v in pts], label=label, color=color)
    ax.set_xlim(0, 500)
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
handles, labels = axes[0].get_legend_handles_labels()
_below_legend(fig, handles, labels, ncol=2)
fig.subplots_adjust(wspace=0.3)
fig.savefig(f"{OUT}/collapse_dynamics.png")
plt.close(fig)

# 4. SC mechanism (only the bypass + SC arm reports these metrics)
fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.0))
sc_key = "byp_reinforce_sc"
sc_label = "Bypass PG + score centering"
sc_color = "#ff7f0e"
for ax, (key, ylabel, title) in zip(
    axes,
    [
        ("actor/sc_correction", "sc_correction", "Centering correction"),
        ("actor/sc_train_head_mass", "Trainer head mass", "Top-128 head mass"),
    ],
):
    pts = series(DATA[sc_key], key)
    ax.plot([s for s, _ in pts], [v for _, v in pts], color=sc_color)
    ax.set_xlim(0, 500)
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
fig.suptitle(sc_label, fontsize=9.5, y=1.02)
fig.subplots_adjust(wspace=0.32, top=0.86)
fig.savefig(f"{OUT}/sc_mechanism.png")
plt.close(fig)

print("wrote figures to", OUT)
