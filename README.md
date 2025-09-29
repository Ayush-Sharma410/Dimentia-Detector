# Demantia: Multimodal Dementia Detection (Text + Audio)

## Setup

1. Create a Python 3.10+ environment and install dependencies:

```bash
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

2. Place your data:
- Text CSV at `data/CHAT_full_clean_output.csv` with columns: `clean_text,label,filename`
- Audio NPZ at `data/untitled3_Audio_extracted_features.npz` containing arrays: `features, filenames, labels`

3. Configure parameters in `configs/config.yaml` (paths, dims, training, folds).

## Usage

- Prepare leakage-safe text embeddings (per-fold fine-tuned DeBERTa):
```bash
python scripts/prepare_embeddings.py
```

- Run 5-fold cross-validation training of the AttentionFusionBiLSTM:
```bash
python scripts/train_cv.py
```

Outputs (plots and metrics) are saved to `outputs/`.

## Notes
- Requires GPU for reasonable speed. Update `audio_dim` and `audio_timesteps` in `configs/config.yaml` to match your NPZ features.
- The fusion model fixes the text LSTM input shape by adding a sequence dimension.
- If `data/CHAT_full_clean_output.csv` or the audio NPZ are missing, the scripts auto-generate a small synthetic demo dataset so you can still run end-to-end.

