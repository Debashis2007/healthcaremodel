"""
Script to upload the fine-tuned healthcare model to Hugging Face Hub.
"""

import os
from dotenv import load_dotenv
from huggingface_hub import HfApi, login
from pathlib import Path

def upload_model():
    """Upload the fine-tuned model to Hugging Face Hub."""
    
    # Load environment variables
    load_dotenv()
    
    token = os.getenv("HUGGINGFACE_TOKEN")
    repo_id = os.getenv("HUGGINGFACE_REPO")
    
    if not token:
        raise ValueError("HUGGINGFACE_TOKEN not found in .env file")
    if not repo_id:
        raise ValueError("HUGGINGFACE_REPO not found in .env file")
    
    # Login to Hugging Face
    print("Logging in to Hugging Face...")
    login(token=token)
    
    # Initialize API
    api = HfApi()
    
    # Model directory
    model_dir = Path("cpu_healthcare_output")
    
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")
    
    print(f"\nUploading model from {model_dir} to {repo_id}...")
    print("="*60)
    
    # Upload all files in the model directory
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=repo_id,
        repo_type="model",
        ignore_patterns=["checkpoint-*", "runs/*", "*.log"],  # Exclude checkpoints and logs
    )
    
    print("="*60)
    print(f"✅ Model successfully uploaded to: https://huggingface.co/{repo_id}")
    print("\nYou can now access your model at:")
    print(f"  https://huggingface.co/{repo_id}")
    print("\nTo use the model:")
    print(f"  from peft import PeftModel")
    print(f"  from transformers import AutoModelForCausalLM")
    print(f"  ")
    print(f"  base_model = AutoModelForCausalLM.from_pretrained('gpt2')")
    print(f"  model = PeftModel.from_pretrained(base_model, '{repo_id}')")

if __name__ == "__main__":
    try:
        upload_model()
    except Exception as e:
        print(f"❌ Error uploading model: {e}")
        import traceback
        traceback.print_exc()

