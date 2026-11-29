# PeakRestore-VAE

**Improving peak preservation in smart-meter gap reconstruction using a peak-aware variational autoencoder**

## Research question

Does a peak-weighted reconstruction loss improve recovery of artificially masked, high electricity-consumption readings compared with the same denoising VAE trained with ordinary reconstruction loss?

## Dataset

UCI Individual Household Electric Power Consumption, dataset 235. The notebook downloads the official archive and extracts `household_power_consumption.txt` automatically. Source: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

## Execution (Google Colab)

1. Upload the full `PeakRestore_VAE` project folder to Google Drive, or upload the ZIP and unzip it into Colab's `/content` directory.
2. Open `notebooks/PeakRestore_VAE_Phase3.ipynb` in Colab, select **Runtime → Change runtime type → T4 GPU** if available.
3. Run all cells in order. The notebook locates the project whether it is beside the notebook or in `/content/PeakRestore_VAE`.
4. The notebook downloads the public dataset, trains the VAE comparison, evaluates fixed test scenarios, and writes results to `results/`.
5. For the demo, open a terminal in the project directory and run `python app.py`. Install dependencies with `pip install -r requirements.txt` first.

No live model scores are claimed in this repository until the notebook has been executed. Use the saved `results/metrics.csv`, `results/ablation.csv`, and `results/plots/` for the report's measured results.

## Method

- Input: 60 minutes of global active power with an observed-value mask.
- Split: chronological 70% train, 15% validation, 15% test; split precedes nonoverlapping window construction.
- Fit normalization on valid training readings only. Exclude naturally missing readings from supervision.
- Simulate missingness with random 10%/20% or contiguous 5/10/20-minute gaps.
- Baseline and candidate models share the same fully connected denoising VAE and optimization settings.
- Reconstruction loss is computed **only on artificially masked, originally valid positions**; the proposed loss weights positions with power above training-derived P90/P95 threshold by `1 + alpha`.
- KL regularization uses the same `beta=0.001` for all runs; deterministic encoder means are used for evaluation.
- Evaluate masked MAE, RMSE, high-load MAE, masked-local-peak recovery within 20%, mean peak bias, and latency.
- Choose an improved model on the **validation set**; hold-out test data are evaluated only after model choice.

## Reproducibility and tradeoffs

- The notebook uses seed 2026, stores preprocessing statistics, split boundaries, hyperparameter settings, histories, and all results.
- Windows with fewer than 50 originally valid readings are excluded.
- The notebook limits training/validation window counts for Colab feasibility, and stores these caps in the configuration.
- Short peaks that cannot be inferred from neighboring measurements may remain unrecoverable. The weighting scheme is an adaptation of established weighted reconstruction objectives, not a new VAE architecture.
- Checkpoints are gitignored because binary model sizes vary; include them separately for a deployed demo, or host them using Git LFS.

## Project structure

- `notebooks/PeakRestore_VAE_Phase3.ipynb`: full reproducible experiment
- `src/peakrestore.py`: dataset preparation, masking, VAE, loss, evaluation
- `app.py`: side-by-side Gradio demo (requires saved results)
- `results/`: generated quantitative metrics, plots, trained checkpoints, and demo windows

## Reference

Kingma, D. P. & Welling, M. (2013). *Auto-Encoding Variational Bayes*. https://arxiv.org/abs/1312.6114


## Completed experiment and final report

The saved `results/` folder in this submission contains the real CPU-trained models, evaluation metrics, ablation comparison, training history, six example reconstructions and the demo windows. The full analysis is in `reports/PeakRestore_VAE_Final_Report.docx`.

**Key outcome:** The peak-weighted VAE improves high-load reconstruction and peak recovery over the standard VAE in all five test scenarios. It increases overall masked-reading MAE. Linear interpolation is better than both VAEs on this benchmark; this limitation is reported rather than omitted.

See `COLAB_DEMO.md` for a simple Gradio launch procedure.
