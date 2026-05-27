# Final Report - MLOps Assignment 2

## Student Information
- Name: Mughendar
- Roll Number: G25AIT2064
- Program: PGD AI, IIT Jodhpur

## 1. Objective
The objective of this assignment is to implement a complete MLOps workflow for text classification using a pre-trained Transformer model. The workflow covers dataset preparation, model fine-tuning, experiment tracking, evaluation, and public deployment. The training and execution flow is run in a Kaggle GPU environment, metrics and run details are tracked in Weights & Biases (W&B), and the trained model is pushed to Hugging Face Hub for reproducible public access.

## 2. Project Workflow
- `data.py`: Downloads Goodreads review data by genre, samples class-balanced subsets, applies train/test split, and tokenizes text using DistilBERT tokenizer.
- `train.py`: Loads `distilbert-base-cased`, sets label count for 8 classes, configures Hugging Face `Trainer`, and trains with W&B logging enabled.
- `eval.py`: Loads best checkpoint, evaluates on test data, logs final metrics, generates classification report, and saves `eval_report.json`.
- `utils.py`: Stores `id2label`/`label2id` mappings and metric function for Accuracy and weighted F1.

## 3. Model Choice (100-150 words)
`distilbert-base-cased` was selected because it is a practical tradeoff between performance and compute efficiency for assignment-scale fine-tuning. Compared to full BERT, DistilBERT is smaller and faster, which reduces training time and GPU memory usage in Kaggle while still maintaining strong language understanding for text classification tasks. Since the Goodreads review dataset contains rich natural language and genre-specific patterns, a Transformer encoder is better suited than traditional bag-of-words methods. The cased version preserves capitalization signals that can help in contextual understanding. This model also has strong ecosystem support in Hugging Face, making integration with tokenizer, trainer, checkpointing, and Hub deployment straightforward. For an MLOps-focused assignment, this choice supports both acceptable accuracy and reproducible, manageable training runs.

## 4. Training Setup
- Platform: Kaggle Notebook
- Hardware: GPU (`cuda`)
- Internet: enabled (required for dataset/model downloads and Hub push)
- Main packages: `transformers`, `torch`, `scikit-learn`, `wandb`, `huggingface_hub`, `requests`
- Key arguments:
  - `num_train_epochs=3`
  - `per_device_train_batch_size=16`
  - `per_device_eval_batch_size=32`
  - `warmup_steps=100`
  - `weight_decay=0.01`
  - `logging_steps=50`
  - `eval_strategy="epoch"`
  - `save_strategy="epoch"`
  - `load_best_model_at_end=True`
  - `report_to="wandb"`

## 5. Experiment Tracking in Weights & Biases
- Project: `mlops-assignment2`
- W&B dashboard: `https://wandb.ai/g25ait2064-prom-iit-rajasthan/mlops-assignment2`
- Run link: `https://wandb.ai/g25ait2064-prom-iit-rajasthan/mlops-assignment2/runs/410iwbwp`
- Logged metrics include training loss, evaluation loss, accuracy, and weighted F1.
- Reproducibility is supported through tracked hyperparameters, run configs, and checkpointed outputs.
- Add screenshot(s) of the W&B dashboard in the final PDF.

## 6. Evaluation Results
Final test-set metrics:
- Accuracy: `0.5969`
- Weighted F1: `0.5995`
- Eval Loss: `2.4444`

Brief interpretation:
- The model learns meaningful genre patterns and achieves moderate multi-class performance.
- Weighted F1 near accuracy indicates relatively consistent prediction quality across classes, though class-wise variation still exists.
- Results are acceptable for assignment objective, where pipeline execution and reproducibility are prioritized over maximizing absolute accuracy.

## 7. Model Deployment to Hugging Face Hub
- Deployment script logs in with `HF_TOKEN`, loads the best checkpoint from `./results`, and pushes both model weights and tokenizer.
- Hugging Face model repository:
  - `https://huggingface.co/Mughendarrr/distilbert-goodreads-genre-classifier`
- The HF model URL is also logged in W&B run summary (`huggingface_model`).
- Add a screenshot of the HF model page in the final PDF.

## 8. Challenges and Learnings
- Faced import/path issues in Kaggle (`data.py` missing in working directory); resolved by correcting file placement.
- Encountered Hugging Face `403` namespace error due to mismatched `REPO_ID`; fixed by updating owner namespace to `Mughendarrr`.
- Token handling required careful setup and validation.
- Main learning: most failures in MLOps pipelines are operational (paths, credentials, environment mismatch), so robust run steps and verification are critical.

## 9. Required Submission Links
- GitHub Repository (Public): `<ADD_GITHUB_REPO_LINK>`
- Kaggle Notebook (Public): `<ADD_KAGGLE_NOTEBOOK_LINK>`
- Hugging Face Model (Public): `https://huggingface.co/Mughendarrr/distilbert-goodreads-genre-classifier`
- W&B Project Dashboard (Public): `https://wandb.ai/g25ait2064-prom-iit-rajasthan/mlops-assignment2`

## 10. Declaration
This assignment was completed individually.
