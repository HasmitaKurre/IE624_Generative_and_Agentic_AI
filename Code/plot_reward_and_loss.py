import pandas as pd
import matplotlib.pyplot as plt

path = "/home/cccp/23d0385/vlmrm/results/cartpole/"

files = {
    "Episode CLIP reward": path + "ep_clip_rew_mean.csv",
    "Episode ground-truth reward": path + "ep_gt_rew_mean.csv",
    #"Training loss": path + "train_loss.csv",
    "Training actor loss": path + "actor_loss.csv",
    "Training critic loss": path + "critic_loss.csv",
}

SMOOTH = 0.9   # 0 = raw values; TensorBoard's default smoothing is 0.6

def load(csv_file, smooth=SMOOTH):
    df = pd.read_csv(csv_file)
    df["Smoothed"] = df["Value"].ewm(alpha=1 - smooth).mean() if smooth > 0 else df["Value"]
    return df

# Figure 1: three panels
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, (title, csv_file) in zip(axes, files.items()):     # csv_file, not path
    df = load(csv_file)
    ax.plot(df["Step"], df["Value"], alpha=0.25, color="tab:blue")   # raw
    ax.plot(df["Step"], df["Smoothed"], color="tab:blue")            # smoothed
    ax.set_title(title)
    ax.set_xlabel("Training steps")
    ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(path + "training_curves.png", dpi=200)
plt.close(fig)

# Figure 2: CLIP reward vs ground-truth reward on twin axes
clip = load(path + "ep_clip_rew_mean.csv")
gt = load(path + "ep_gt_rew_mean.csv")

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(clip["Step"], clip["Smoothed"], color="tab:blue")
ax1.set_ylabel("CLIP reward", color="tab:blue")
ax1.set_xlabel("Training steps")
ax2 = ax1.twinx()
ax2.plot(gt["Step"], gt["Smoothed"], color="tab:orange")
ax2.set_ylabel("Ground-truth reward", color="tab:orange")
plt.tight_layout()
plt.savefig(path + "clip_vs_gt.png", dpi=200)
plt.close(fig)

print("saved:", path + "training_curves.png", "and", path + "clip_vs_gt.png")


# ============================================================
# Figure 1: All 4 plots (2 Rewards + 2 Losses)
# ============================================================

fig, axes = plt.subplots(1, 4, figsize=(20, 4))

for ax, (title, csv_file) in zip(axes, files.items()):
    df = load(csv_file)

    ax.plot(
        df["Step"], df["Value"],
        alpha=0.25, color="tab:blue",
        label="Raw"
    )

    ax.plot(
        df["Step"], df["Smoothed"],
        color="tab:blue",
        label="Smoothed"
    )

    ax.set_title(title)
    ax.set_xlabel("Training steps")
    ax.grid(alpha=0.3)
    ax.legend()

plt.tight_layout()
plt.savefig(path + "training_curves.png", dpi=200)
plt.show()
plt.close(fig)


# ============================================================
# Figure 3: Actor Loss vs Critic Loss
# ============================================================

actor = load(path + "actor_loss.csv")
critic = load(path + "critic_loss.csv")

fig, ax1 = plt.subplots(figsize=(7, 4))

ax1.plot(
    actor["Step"], actor["Smoothed"],
    color="tab:red",
    label="Actor Loss"
)

ax1.set_ylabel("Actor loss", color="tab:red")
ax1.set_xlabel("Training steps")

ax2 = ax1.twinx()

ax2.plot(
    critic["Step"], critic["Smoothed"],
    color="tab:purple",
    label="Critic Loss"
)

ax2.set_ylabel("Critic loss", color="tab:purple")

plt.tight_layout()
plt.savefig(path + "actor_vs_critic_loss.png", dpi=200)
plt.show()
plt.close(fig)


print(
    "Saved:",
    path + "training_curves.png",
    path + "actor_vs_critic_loss.png"
)
