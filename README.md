# AgriSense Phase 2B: A Field-Robust Plant-Disease Network Built From Scratch

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/AgriSense/blob/main/AgriSense_Phase2B_FromScratch.ipynb)
![PyTorch](https://img.shields.io/badge/PyTorch-from%20scratch-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

**AgriNet** is a compact (1.5M parameter) residual network, trained from random initialisation with no ImageNet weights, designed to narrow the gap between lab images and real field photos in plant-disease classification.

## The problem

Models fine-tuned from pretrained backbones reach about 97% accuracy on **PlantVillage** (leaves photographed on plain backgrounds) but only **22 to 31%** on **PlantDoc** (real field photos). The model learns the background and lighting of the lab, not just the disease. This project builds a small network from scratch and tests, one idea at a time, which techniques help close that gap.

## What is in AgriNet

| Component | Purpose |
|---|---|
| Depthwise-separable residual blocks | Keeps the network small (1.5M params, 173 MMACs) |
| ECA channel + spatial attention | Focus on lesions rather than surroundings |
| Multi-scale context (dilations 1, 2, 3) and 3-level feature fusion | See small spots and whole-leaf symptoms together |
| Crop head with soft gating | Stops cross-crop errors such as tomato blight predicted as potato blight |
| Background-swap augmentation | Leaf pasted on generated field backgrounds, with shadows, blur and noise (runs on the GPU) |
| MixStyle | Mixes feature statistics in early layers to generalise across domains |
| Background-invariance loss | Same leaf on two backgrounds must give the same prediction |

Training uses AdamW, cosine learning rate, label smoothing, EMA weights and mixed precision. Model selection uses PlantVillage validation loss only, so PlantDoc plays no part in any decision for runs A0 to A7.

## Results

Each row adds one idea to the previous one (the "ablation ladder"). **Zero-shot** means PlantDoc images were never seen in training. **Holdout** is the 70% of PlantDoc never used by any run, so it is the only column comparable across all runs.

| Run | What was added | Params (M) | PlantVillage test % | PlantDoc % (zero-shot) | Holdout % (95% CI) | Crop acc % |
|---|---|---|---|---|---|---|
| A0 | Plain depthwise CNN | 1.18 | 99.5 | 19.0 | 17.5 (15.2 to 19.9) | 65.5 |
| A1 | + residual connections | 1.24 | 99.2 | 17.8 | 17.6 (15.4 to 20.2) | 60.3 |
| A2 | + attention | 1.24 | 99.0 | 15.8 | 15.3 (13.1 to 17.7) | 59.4 |
| A3 | + multi-scale and fusion | 1.52 | 99.3 | 15.9 | 15.4 (13.1 to 17.7) | 60.9 |
| A4 | + crop head | 1.52 | 99.6 | 15.3 | 14.9 (12.6 to 17.2) | 53.8 |
| A5 | + background-swap augmentation | 1.52 | 99.0 | 21.3 | 20.2 (17.6 to 22.6) | 69.2 |
| A6 | + MixStyle | 1.52 | 99.0 | 22.3 | 21.8 (19.1 to 24.4) | 65.5 |
| **A7** | + background-invariance loss (full model) | 1.52 | 98.7 | 21.0 | 20.9 (18.4 to 23.7) | 68.8 |
| **B** | A7 + 30% of PlantDoc in training (few-shot) | 1.52 | 98.5 | n/a | **42.4 (39.3 to 45.6)** | 81.1 |

![Ablation ladder and validation loss](results/ablation_plots.png)

### What the results show

- **Background-swap augmentation was the one clear win** (+5.3 points on holdout). MixStyle added a smaller gain (+1.6). The invariance loss did not help on its own (-0.9, within the confidence interval).
- **Architecture changes alone (A1 to A4) did not help on field images.** Attention and the crop head scored slightly lower than the plain network. Differences of a point or two overlap within the confidence intervals.
- **From-scratch zero-shot accuracy (about 21%) is below the pretrained Phase 2 models (22 to 31%)**, but with roughly 10 to 20 times fewer parameters and 128 px input.
- **A little real field data helps far more than any architectural trick.** Adding 30% of PlantDoc roughly doubles holdout accuracy (20.9% to 42.4%) and lifts crop accuracy to 81%.
- PlantVillage accuracy stays near 99% for every run, which shows that it is not a useful measure of field performance.

### Where the model looks (Grad-CAM)

The plain network (A0, middle row) often attends to image borders and backgrounds. The full model (A7, bottom row) concentrates more on the leaf and lesions.

![Grad-CAM, A0 vs A7](results/gradcam.png)

### Error analysis

On PlantDoc, A7 over-predicts *Corn - Cercospora leaf spot* and *Tomato - Late blight*, as the confusion matrix shows. Macro F1 is 0.17. Full per-class numbers are in [`results/classification_report_A7.txt`](results/classification_report_A7.txt).

![Confusion matrix, A7 on PlantDoc](results/confusion_A7.png)

## Limitations

- PlantVillage test accuracy is optimistic because the dataset contains near-duplicate leaves.
- PlantDoc is small and noisy, and some classes have very few images (spider mites has 2).
- Each run uses a single seed, so small differences between runs are not reliable.
- The backgrounds are synthetic, not real field photos.

## Repository layout

```
AgriSense/
├── AgriSense_Phase2B_FromScratch.ipynb   # full pipeline: data, model, training, ablation, Grad-CAM, export
├── requirements.txt
├── results/                              # figures and tables shown above
│   ├── ablation_table.csv
│   ├── ablation_plots.png
│   ├── gradcam.png
│   ├── confusion_A7.png
│   └── classification_report_A7.txt
├── LICENSE
└── README.md
```

## How to run

**On Google Colab (recommended):**

1. Click the **Open in Colab** badge above.
2. Choose *Runtime, Change runtime type, T4 GPU*.
3. Set `QUICK_TEST = True` in the configuration cell for a few-minute pipeline check, then set it back to `False`.
4. Choose *Runtime, Run all* and allow the Google Drive permission. Results are saved to `MyDrive/AgriSense_scratch_runs`.
5. If Colab disconnects, reconnect and run all again. Finished runs are skipped and the interrupted run resumes from its last epoch.

Datasets are downloaded automatically: PlantVillage through `kagglehub` (`abdallahalidev/plantvillage-dataset`) and PlantDoc from [pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset). You need a Kaggle account set up for `kagglehub`.

**Locally:**

```bash
pip install -r requirements.txt
```

You need a CUDA GPU, and you must change the Drive and `/content` paths in the notebook.

## Trained weights

The trained weights are not included in this repository because of their size. Re-run the notebook to reproduce them: the final model is exported to `final_model/` in your Drive folder (section 14).

## Datasets and credits

- **PlantVillage**: Hughes and Salathé, 2015, *An open access repository of images on plant health to enable the development of mobile disease diagnostics*.
- **PlantDoc**: Singh et al., 2020, *PlantDoc: A Dataset for Visual Plant Disease Detection*.

## License

MIT. See [LICENSE](LICENSE).

## Next steps

Confidence calibration with a "not sure" threshold, real field photos in the background bank, multiple seeds for the key runs (A0 and A7), and a FastAPI service wrapper (Phase 3).
