"""
Simplified QLoRA Fine-tuning Script for Mistral Healthcare Model
This is a streamlined version specifically for Mistral-7B model.
"""

import os
import sys
from fine_tune_qlora import HealthcareModelFineTuner

def main():
    """Main function to fine-tune Mistral model with QLoRA."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Fine-tune Mistral-7B for healthcare using QLoRA",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with sample dataset
  python fine_tune_mistral.py --dataset_path data/sample_healthcare.jsonl
  
  # With custom parameters
  python fine_tune_mistral.py --dataset_path data/healthcare.jsonl --num_epochs 5 --batch_size 8
  
  # Using Hugging Face dataset
  python fine_tune_mistral.py --dataset_path hf://medical-datasets/healthcare-qa
        """
    )
    
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Path to training dataset (JSON/JSONL/CSV) or Hugging Face dataset (use 'hf://dataset_name')")
    parser.add_argument("--text_column", type=str, default="text",
                       help="Name of the text column in the dataset (default: 'text')")
    parser.add_argument("--output_dir", type=str, default="./mistral_healthcare_output",
                       help="Output directory for the fine-tuned model (default: './mistral_healthcare_output')")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs (default: 3)")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Training batch size (default: 4)")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate (default: 2e-4)")
    parser.add_argument("--max_length", type=int, default=512,
                       help="Maximum sequence length (default: 512)")
    parser.add_argument("--lora_r", type=int, default=16,
                       help="LoRA rank (default: 16)")
    parser.add_argument("--lora_alpha", type=int, default=32,
                       help="LoRA alpha (default: 32)")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4,
                       help="Gradient accumulation steps (default: 4)")
    
    args = parser.parse_args()
    
    # Mistral model configuration
    model_name = "mistralai/Mistral-7B-v0.1"
    
    print("="*60)
    print("Mistral-7B Healthcare Fine-tuning with QLoRA")
    print("="*60)
    print(f"Model: {model_name}")
    print(f"Dataset: {args.dataset_path}")
    print(f"Output: {args.output_dir}")
    print(f"Epochs: {args.num_epochs}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Learning Rate: {args.learning_rate}")
    print("="*60)
    print()
    
    # Initialize fine-tuner with Mistral-specific settings
    fine_tuner = HealthcareModelFineTuner(
        model_name=model_name,
        output_dir=args.output_dir,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    
    # Load dataset
    print(f"\nLoading dataset from: {args.dataset_path}")
    if args.dataset_path.startswith("hf://") or ("/" in args.dataset_path and not os.path.exists(args.dataset_path)):
        # Assume it's a Hugging Face dataset
        dataset_name = args.dataset_path.replace("hf://", "")
        dataset = fine_tuner.load_dataset_from_huggingface(dataset_name)
    else:
        # Load from file
        if not os.path.exists(args.dataset_path):
            print(f"Error: Dataset file not found: {args.dataset_path}")
            print("\nTip: Create a sample dataset using:")
            print("  python create_sample_dataset.py")
            sys.exit(1)
        dataset = fine_tuner.load_dataset_from_file(args.dataset_path, args.text_column)
    
    print(f"Dataset loaded: {len(dataset)} samples")
    print()
    
    # Fine-tune
    fine_tuner.fine_tune(
        dataset=dataset,
        text_column=args.text_column,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
    )
    
    print("\n" + "="*60)
    print("Fine-tuning completed successfully!")
    print(f"Model saved to: {args.output_dir}")
    print("\nTo use the fine-tuned model, run:")
    print(f"  python inference.py --lora_model {args.output_dir} --prompt 'Your prompt here'")
    print("="*60)


if __name__ == "__main__":
    main()

