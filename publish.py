"""Upload the model to the Hugging Face Hub: python publish.py

Sign in first with `hf auth login`. No token is ever written in this code.
A free account cannot host a Gradio Space any more, so the Space is not created
here; see the README for the fallback (a screen recording of the app).
"""

from pathlib import Path

from huggingface_hub import HfApi

USER = "ORCUNERCAN"
MODEL_REPO = f"{USER}/lakeshore-ticket-sorter"
SPACE_REPO = f"{USER}/lakeshore-ticket-sorter-demo"


def publish_model(api: HfApi, folder: Path = Path("model")) -> None:
    """The weights, the tokenizer and the model card (model/README.md)."""
    api.create_repo(MODEL_REPO, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=MODEL_REPO, repo_type="model")
    print("Model:", f"https://huggingface.co/{MODEL_REPO}")


def publish_space(api: HfApi, folder: Path = Path("space")) -> None:
    """The Space files. Needs an account that is allowed to host Gradio Spaces."""
    api.create_repo(SPACE_REPO, repo_type="space", space_sdk="gradio", exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=SPACE_REPO, repo_type="space")
    print("Space:", f"https://huggingface.co/spaces/{SPACE_REPO}")


if __name__ == "__main__":
    publish_model(HfApi())
