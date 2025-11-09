"""
CPU-friendly fine-tuning script for healthcare models.
Uses a smaller model that can run on CPU without CUDA.
"""

import os
import sys
from fine_tune_qlora import HealthcareModelFineTuner

def main():
    """Main function to fine-tune a smaller model on CPU."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Fine-tune a smaller healthcare model on CPU (no GPU required)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script uses a smaller model that can run on CPU without CUDA.
For GPU training with larger models, use fine_tune_mistral.py instead.

Examples:
  # Basic usage
  python fine_tune_cpu.py --dataset_path data/sample_healthcare.jsonl
  
  # With custom parameters
  python fine_tune_cpu.py --dataset_path data/healthcare.jsonl --num_epochs 5
        """
    )
    
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Path to training dataset (JSON/JSONL/CSV)")
    parser.add_argument("--text_column", type=str, default="text",
                       help="Name of the text column in the dataset")
    parser.add_argument("--output_dir", type=str, default="./cpu_healthcare_output",
                       help="Output directory for the fine-tuned model")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=1,
                       help="Training batch size (use 1 for CPU)")
    parser.add_argument("--learning_rate", type=float, default=5e-5,
                       help="Learning rate (lower for CPU training)")
    parser.add_argument("--max_length", type=int, default=256,
                       help="Maximum sequence length (shorter for CPU)")
    
    args = parser.parse_args()
    
    # Use a smaller model that works on CPU
    # Options: gpt2, distilgpt2, microsoft/DialoGPT-small
    model_name = "gpt2"  # Small model that works well on CPU
    
    print("="*60)
    print("CPU-Friendly Healthcare Model Fine-tuning")
    print("="*60)
    print(f"Model: {model_name} (small model for CPU training)")
    print(f"Dataset: {args.dataset_path}")
    print(f"Output: {args.output_dir}")
    print(f"Epochs: {args.num_epochs}")
    print(f"Batch Size: {args.batch_size} (CPU-friendly)")
    print("="*60)
    print()
    print("Note: This uses a smaller model suitable for CPU training.")
    print("For better results with larger models, use GPU with fine_tune_mistral.py")
    print()
    
    # Initialize fine-tuner
    fine_tuner = HealthcareModelFineTuner(
        model_name=model_name,
        output_dir=args.output_dir,
        max_length=args.max_length,
        lora_r=8,  # Smaller LoRA rank for CPU
        lora_alpha=16,
        target_modules=None,  # Auto-detect
    )
    
    # Load dataset
    print(f"\nLoading dataset from: {args.dataset_path}")
    if args.dataset_path.startswith("hf://") or ("/" in args.dataset_path and not os.path.exists(args.dataset_path)):
        dataset_name = args.dataset_path.replace("hf://", "")
        dataset = fine_tuner.load_dataset_from_huggingface(dataset_name)
    else:
        if not os.path.exists(args.dataset_path):
            print(f"Error: Dataset file not found: {args.dataset_path}")
            print("\nTip: Create a sample dataset using:")
            print("  python create_sample_dataset.py")
            sys.exit(1)
        dataset = fine_tuner.load_dataset_from_file(args.dataset_path, args.text_column)
    
    print(f"Dataset loaded: {len(dataset)} samples")
    print()
    
    # Fine-tune with CPU-friendly settings
    fine_tuner.fine_tune(
        dataset=dataset,
        text_column=args.text_column,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=8,  # Higher for CPU
        learning_rate=args.learning_rate,
    )
    
    print("\n" + "="*60)
    print("Fine-tuning completed successfully!")
    print(f"Model saved to: {args.output_dir}")
    print("\nTo use the fine-tuned model, run:")
    print(f"  python inference.py --lora_model {args.output_dir} --base_model {model_name} --prompt 'Your prompt here'")
    print("="*60)

if __name__ == "__main__":
    main()

