# medical-segmentation-uncertainty-dashboard
Interactive Streamlit dashboard for 2D U-Net multimodal MRI segmentation with Monte Carlo Dropout epistemic uncertainty heatmaps and Dice evaluation
# Multimodal Medical Image Segmentation Dashboard with Uncertainty Visualization

An interactive clinical decision-support dashboard combining **2D U-Net multimodal MRI segmentation** with **Monte Carlo Dropout epistemic uncertainty visualization**, built for **Applied Signal & Image Processing**.

## Implementation Highlights
- **Multimodal Volume Preprocessing:** Extracts standardized 2D axial slices (`T1c` and `FLAIR` modalities) with z-score intensity normalization.
- **U-Net with Monte Carlo Dropout:** Trains a 2D U-Net on 200 standardized slices and evaluates **Dice coefficient** on held-out test slices.
- **Epistemic Uncertainty Quantification:** Runs ≥10 stochastic forward passes (`mc_passes`) with dropout enabled at inference to compute pixel-wise predictive variance.
- **Interactive Streamlit Dashboard:** Displays input modalities, ground truth mask, predicted segmentation mask, and an epistemic uncertainty heatmap with interactive **slice navigation** and **uncertainty threshold** controls.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
