# MLOps Assignment 2 - Submission

## Student Details
- Name: Mughendar
- Roll Number: G25AIT2064
- Course: PGD AI Program, IIT Jodhpur

## Project Description
This project implements an end-to-end MLOps workflow for multi-class genre classification of Goodreads review text. The workflow includes data preparation from public UCSD Goodreads sources, DistilBERT fine-tuning, experiment tracking in Weights & Biases, evaluation with saved reports/artifacts, and deployment of the trained model to the Hugging Face Hub.

## Repository Structure
- `data.py`: Data loading, sampling, split, tokenization
- `train.py`: Model training + W&B logging
- `eval.py`: Evaluation + metrics export
- `utils.py`: Label maps and shared metrics helpers
- `push_to_hugging.py`: Push trained model/tokenizer to Hugging Face Hub
- `eval_report.json`: Final evaluation/classification report

## Training Platform
- Kaggle Notebook (GPU enabled)
- Public Kaggle notebook link: `<ADD_KAGGLE_NOTEBOOK_LINK>`

## Setup and Run Steps
1. Install dependencies:
```bash
pip install -r requirement.txt
```
2. Train model:
```bash
python train.py
```
3. Evaluate model:
```bash
python eval.py
```
4. Push model to Hugging Face:
```bash
# PowerShell
$env:HF_TOKEN="<your_hf_token>"
python push_to_hugging.py
```

## Results
| Metric | Score |
|---|---|
| Accuracy | 0.5969 |
| F1 Score (Weighted) | 0.5995 |
| Eval Loss | 2.4444 |

## Required Submission Links
- GitHub Repository (Public): `<ADD_GITHUB_REPO_LINK>`
- Kaggle Notebook (Public): `<ADD_KAGGLE_NOTEBOOK_LINK>`
- Hugging Face Model (Public): `https://huggingface.co/Mughendarrr/distilbert-goodreads-genre-classifier`
- W&B Project Dashboard (Public): `https://wandb.ai/g25ait2064-prom-iit-rajasthan/mlops-assignment2`
- W&B Run (Reference): `https://wandb.ai/g25ait2064-prom-iit-rajasthan/mlops-assignment2/runs/410iwbwp`

## Notes
- Ensure W&B project visibility is set to public.
- Ensure Hugging Face model repository is public.
- Include these same links in the final PDF report (GitHub, Kaggle, HF, W&B).
