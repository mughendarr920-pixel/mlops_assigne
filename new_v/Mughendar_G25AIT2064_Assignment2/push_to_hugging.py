from transformers import DistilBertForSequenceClassification, DistilBertTokenizerFast
from huggingface_hub import login, create_repo
import os

REPO_ID = "mughendar/distilbert-goodreads-genre-classifier"
OUTPUT_DIR = "./results"


def get_best_checkpoint(output_dir):
    if not os.path.exists(output_dir):
        raise FileNotFoundError(f"Results folder '{output_dir}' not found.")

    checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-")]
    if not checkpoints:
        return output_dir

    latest_checkpoint = max(checkpoints, key=lambda x: int(x.split("-")[-1]))
    return os.path.join(output_dir, latest_checkpoint)


def main():
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HF_TOKEN environment variable is not set.")

    print("Logging into Hugging Face...")
    login(token=hf_token)

    create_repo(REPO_ID, private=False, exist_ok=True)
    print(f"Repository ready: {REPO_ID}")

    model_path = get_best_checkpoint(OUTPUT_DIR)
    print(f"Loading model from {model_path}...")
    model = DistilBertForSequenceClassification.from_pretrained(
        model_path,
        local_files_only=True
    )
    tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-cased")

    print(f"Pushing model to {REPO_ID}...")
    model.push_to_hub(REPO_ID)
    tokenizer.push_to_hub(REPO_ID)

    print("SUCCESS! Model pushed successfully!")
    print(f"Link: https://huggingface.co/{REPO_ID}")


if __name__ == "__main__":
    main()
