# Hybrid DINOv2 + MedSigLIP Dual-View Fusion for BI-RADS Classification

Thesis project. Extends the token-based dual-view fusion model of Pirsoltan et al.
(arXiv 2607.06309, *Token-Based Dual-view Fusion*) on **VinDr-Mammo**, 5-class BI-RADS,
using CC + MLO views of one breast.

## What is new in this work
1. **M1** - the paper's MedSigLIP framework with: aspect-preserving 588x364 input
   (interpolated position embeddings), light augmentation, tuned learning rates.
2. **b0** - a fine-tuned DINOv2 ViT-S/14 dual-view model (742x448, CLAHE).
3. **Hybrid (headline)** - a DINOv2-guided fusion token: DINOv2 patch tokens query the
   MedSigLIP tokens (identity value projection); the final prediction is the average of
   token-M1 and b0.

## Results (official VinDr-Mammo test set, 2,000 breasts)

| Model | Macro-F1 | Macro-AUC |
|---|---|---|
| Paper (reported) | 0.504 | 0.809 |
| Reproduction (our run) | 0.457 | 0.760 |
| M1 (modified framework) | 0.494 | 0.803 |
| b0 (DINOv2) | 0.534 | 0.823 |
| **Hybrid (ours)**, mean of 3 seeds | **0.536 ± 0.006** | **0.833 ± 0.004** |
| Hybrid, 3-seed ensemble | 0.535 | 0.851 |

M1 and b0 rows are 3-seed means. Seeds 42, 1337 and 2025; the test set was evaluated once. Paired bootstrap: the hybrid is
significantly better than the reproduction (+0.08 F1, +0.07 AUC).

## Repository layout
```
thesis_final.ipynb   the full Kaggle notebook: data setup, reproduction, M1, b0,
                     hybrid, extra seeds, test evaluation (with outputs)
app/                 Streamlit demo app (runs locally on CPU, Windows scripts included)
```

## Running the demo app
See [`app/README.md`](app/README.md). Model weights and the Hugging Face token are **not**
in this repository. MedSigLIP (`google/medsiglip-448`) is a gated model: accept its terms on
Hugging Face and use your own token.

## Data
VinDr-Mammo is available from PhysioNet under its own licence. No images are included
here, and none should be added.

## Disclaimer
Research prototype for a thesis. Not a medical device and not for clinical use.

## Acknowledgements
Pirsoltan et al. for the token-fusion framework and Stage 1 prompts
(github.com/PartAI-Projects/CrossViewTokenFusion); Google for MedSigLIP; Meta for DINOv2;
the VinDr-Mammo authors for the dataset.
