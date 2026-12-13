import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt


# ---------------------------------------------------------
# 1. U-Net Architecture with Monte Carlo Dropout
# ---------------------------------------------------------
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_p=0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout_p),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class MCDropoutUNet(nn.Module):
    """Compact 2D U-Net supporting Monte Carlo Dropout at inference time."""

    def __init__(self, in_channels=2, out_channels=1, dropout_p=0.25):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 16, dropout_p)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(16, 32, dropout_p)
        self.pool2 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(32, 64, dropout_p)

        self.up2 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(64, 32, dropout_p)
        self.up1 = nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(32, 16, dropout_p)

        self.out_conv = nn.Conv2d(16, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        b = self.bottleneck(self.pool2(e2))

        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return torch.sigmoid(self.out_conv(d1))


# ---------------------------------------------------------
# 2. Synthetic BraTS-Style Multimodal MRI Volume & Training
# ---------------------------------------------------------
@st.cache_resource
def generate_multimodal_dataset_and_train(num_samples=220, img_size=128):
    """
    Creates standardized 2D multimodal slices (T1c + FLAIR) and trains
    the U-Net on 200 samples, keeping 20 slices as a held-out volume test set.
    """
    rng = np.random.default_rng(42)
    torch.manual_seed(42)

    X = np.zeros((num_samples, 2, img_size, img_size), dtype=np.float32)
    Y = np.zeros((num_samples, 1, img_size, img_size), dtype=np.float32)

    yy, xx = np.ogrid[:img_size, :img_size]
    center = img_size // 2
    brain_mask = ((xx - center) / (img_size * 0.42)) ** 2 + (
        (yy - center) / (img_size * 0.46)
    ) ** 2 <= 1.0

    for i in range(num_samples):
        # Simulate axial brain structure across slice depth
        slice_scale = 0.75 + 0.25 * np.sin((i % 20) / 20.0 * np.pi)
        t1 = np.zeros((img_size, img_size), dtype=np.float32)
        flair = np.zeros((img_size, img_size), dtype=np.float32)

        t1[brain_mask] = 0.45 * slice_scale
        flair[brain_mask] = 0.35 * slice_scale

        # Tumor core + peritumoral edema
        tx = int(center + rng.integers(-22, 23))
        ty = int(center + rng.integers(-22, 23))
        rx = int(rng.integers(10, 20) * slice_scale)
        ry = int(rng.integers(8, 17) * slice_scale)

        tumor_mask = (((xx - tx) / max(rx, 4)) ** 2 + ((yy - ty) / max(ry, 4)) ** 2 <= 1.0) & brain_mask
        edema_mask = (((xx - tx) / max(rx + 6, 6)) ** 2 + ((yy - ty) / max(ry + 6, 6)) ** 2 <= 1.0) & brain_mask

        t1[tumor_mask] = 0.88
        flair[edema_mask] = 0.72
        flair[tumor_mask] = 0.95

        # Add realistic MRI Rician/Gaussian noise & normalize [0, 1]
        t1 = np.clip(t1 + rng.normal(0, 0.05, size=t1.shape), 0, 1)
        flair = np.clip(flair + rng.normal(0, 0.06, size=flair.shape), 0, 1)

        X[i, 0] = (t1 - t1.mean()) / (t1.std() + 1e-6)
        X[i, 1] = (flair - flair.mean()) / (flair.std() + 1e-6)
        Y[i, 0] = tumor_mask.astype(np.float32)

    # Train on 200 slices; hold out 20 slices as a test MRI volume
    X_train, Y_train = torch.tensor(X[:200]), torch.tensor(Y[:200])
    X_test, Y_test = torch.tensor(X[200:]), torch.tensor(Y[200:])

    model = MCDropoutUNet(in_channels=2, out_channels=1, dropout_p=0.25)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    criterion = nn.BCELoss()

    model.train()
    for _ in range(12):
        perm = torch.randperm(X_train.size(0))
        for start in range(0, X_train.size(0), 32):
            idx = perm[start : start + 32]
            optimizer.zero_grad()
            preds = model(X_train[idx])
            loss = criterion(preds, Y_train[idx])
            loss.backward()
            optimizer.step()

    return model, X_test, Y_test


def compute_dice(pred_bin, gt_bin):
    intersection = np.logical_and(pred_bin == 1, gt_bin == 1).sum()
    denom = (pred_bin == 1).sum() + (gt_bin == 1).sum()
    return (2.0 * intersection) / max(denom, 1)


def mc_dropout_predict(model, slice_tensor, num_passes=15):
    """Runs multiple stochastic forward passes with dropout active."""
    model.train()  # Keep dropout layers enabled for MC sampling
    preds = []
    with torch.no_grad():
        for _ in range(num_passes):
            preds.append(model(slice_tensor).squeeze().cpu().numpy())
    preds = np.stack(preds, axis=0)
    mean_prob = preds.mean(axis=0)
    epistemic_uncertainty = preds.var(axis=0)  # Predictive variance across passes
    return mean_prob, epistemic_uncertainty


# ---------------------------------------------------------
# 3. Streamlit Interactive Dashboard UI
# ---------------------------------------------------------
st.set_page_config(page_title="Medical Segmentation & Uncertainty Dashboard", layout="wide")
st.title("Multimodal Medical Image Segmentation with Uncertainty Visualization")
st.markdown(
    "Interactive 2D U-Net segmentation on standardized **BraTS-style multimodal MRI slices (T1c + FLAIR)** "
    "with **Monte Carlo Dropout** epistemic uncertainty mapping."
)

with st.spinner("Loading standardized 2D MRI volume and U-Net model (trained on 200 slices)..."):
    model, X_test, Y_test = generate_multimodal_dataset_and_train()

# Sidebar Controls
st.sidebar.header("Clinical Inspection Controls")
slice_idx = st.sidebar.slider("Select MRI Slice Index (Held-Out Volume)", 0, X_test.shape[0] - 1, 8)
mc_passes = st.sidebar.slider("Monte Carlo Forward Passes", 10, 30, 15, step=5)
uncertainty_thresh = st.sidebar.slider(
    "Epistemic Uncertainty Threshold (Flag Low Confidence)", 0.005, 0.080, 0.025, step=0.005, format="%.3f"
)

# Run Inference on Selected Slice
sample_tensor = X_test[slice_idx : slice_idx + 1]
gt_mask = Y_test[slice_idx, 0].numpy().astype(np.uint8)
mean_prob, uncertainty_map = mc_dropout_predict(model, sample_tensor, num_passes=mc_passes)

pred_mask = (mean_prob >= 0.5).astype(np.uint8)
low_confidence_mask = (uncertainty_map >= uncertainty_thresh).astype(np.uint8)
dice_score = compute_dice(pred_mask, gt_mask)

# Top Summary Metrics
col_m1, col_m2, col_m3 = st.columns(3)
col_m1.metric("Held-Out Slice Dice Coefficient", f"{dice_score:.4f}")
col_m2.metric("MC Forward Passes", f"{mc_passes}")
col_m3.metric("Flagged Uncertain Pixels", f"{int(low_confidence_mask.sum())} px")

# 5-Panel Clinical Visualization
fig, axes = plt.subplots(1, 5, figsize=(18, 4))

axes[0].imshow(X_test[slice_idx, 0].numpy(), cmap="gray")
axes[0].set_title("Input Modality 1 (T1c)")
axes[0].axis("off")

axes[1].imshow(X_test[slice_idx, 1].numpy(), cmap="gray")
axes[1].set_title("Input Modality 2 (FLAIR)")
axes[1].axis("off")

axes[2].imshow(gt_mask, cmap="gray")
axes[2].set_title("Ground Truth Mask")
axes[2].axis("off")

axes[3].imshow(pred_mask, cmap="gray")
axes[3].set_title(f"Predicted Mask\n(Dice: {dice_score:.3f})")
axes[3].axis("off")

im = axes[4].imshow(uncertainty_map, cmap="inferno")
axes[4].contour(low_confidence_mask, colors="cyan", linewidths=1.0)
axes[4].set_title("Epistemic Uncertainty\n(Cyan = Above Threshold)")
axes[4].axis("off")
fig.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

plt.tight_layout()
st.pyplot(fig)
