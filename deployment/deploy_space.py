"""Assemble the Space folder and push it to Hugging Face Spaces.

    huggingface-cli login          # or: export HF_TOKEN=hf_...
    python deployment/deploy_space.py <hf-username>/urduspeech-intelligence
"""
import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

root = Path(__file__).resolve().parents[1]
repo_id = sys.argv[1]
with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    for sub in ["app", "src", "models", ".streamlit", "data/samples", "reports/results", "deployment"]:
        shutil.copytree(root / sub, d / sub, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copy(root / "deployment" / "Dockerfile", d / "Dockerfile")
    shutil.copy(root / "deployment" / "requirements-space.txt", d / "requirements.txt")
    shutil.copy(root / "deployment" / "SPACE_README.md", d / "README.md")
    # the Space does not need the large per-clip prediction tables
    for f in (d / "reports" / "results").glob("exp5_errors.csv"):
        f.unlink()
    api = HfApi()
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)
    api.upload_folder(folder_path=str(d), repo_id=repo_id, repo_type="space",
                      commit_message="Deploy UrduSpeech Intelligence")
print(f"Deployed: https://huggingface.co/spaces/{repo_id}")
