"""
QLoRA Fine-tuning Script for Healthcare LLM Models
This script fine-tunes a language model using QLoRA (Quantized Low-Rank Adaptation)
for healthcare-related tasks.
"""

import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType
)
from datasets import load_dataset, Dataset
import json
from typing import Optional, Dict, Any


class HealthcareModelFineTuner:
    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-v0.1",
        output_dir: str = "./healthcare_model_output",
        max_length: int = 512,
        lora_r: int = 16,
        lora_alpha: int = 32,
        lora_dropout: float = 0.1,
        target_modules: Optional[list] = None,
    ):
        """
        Initialize the fine-tuner with QLoRA configuration.
        
        Args:
            model_name: Hugging Face model identifier
            output_dir: Directory to save the fine-tuned model
            max_length: Maximum sequence length
            lora_r: LoRA rank
            lora_alpha: LoRA alpha parameter
            lora_dropout: LoRA dropout rate
            target_modules: Modules to apply LoRA to (auto-detected if None)
        """
        self.model_name = model_name
        self.output_dir = output_dir
        self.max_length = max_length
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.target_modules = target_modules
        
        # Setup device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_cuda = torch.cuda.is_available()
        print(f"Using device: {self.device}")
        
        if not self.use_cuda:
            print("⚠️  WARNING: CUDA not available. Running on CPU.")
            print("   For better performance, use a GPU-enabled system or a smaller model.")
            print("   Consider using a smaller model like 'microsoft/DialoGPT-small' for CPU training.")
        
        # Load tokenizer
        print(f"Loading tokenizer from {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        
        # Configure quantization (only if CUDA is available)
        if self.use_cuda:
            try:
                self.bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                use_quantization = True
            except Exception as e:
                print(f"⚠️  Warning: Could not initialize 4-bit quantization: {e}")
                print("   Falling back to full precision model.")
                use_quantization = False
                self.bnb_config = None
        else:
            print("   Skipping quantization (requires CUDA). Using full precision model.")
            use_quantization = False
            self.bnb_config = None
        
        # Load model
        print(f"Loading model from {model_name}...")
        if use_quantization:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                quantization_config=self.bnb_config,
                device_map="auto",
                trust_remote_code=True,
            )
            # Prepare model for training
            self.model = prepare_model_for_kbit_training(self.model)
        else:
            # Load without quantization (for CPU or if quantization fails)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                device_map="auto",
                trust_remote_code=True,
                dtype=torch.float32 if not self.use_cuda else torch.float16,
            )
        
        # Auto-detect target modules if not provided
        if self.target_modules is None:
            self.target_modules = self._auto_detect_target_modules()
        
        # Configure LoRA
        self.lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=self.target_modules,
            lora_dropout=self.lora_dropout,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        
        # Apply LoRA
        print("Applying LoRA configuration...")
        self.model = get_peft_model(self.model, self.lora_config)
        
        # Print trainable parameters
        self.model.print_trainable_parameters()
    
    def _auto_detect_target_modules(self) -> list:
        """Auto-detect target modules for LoRA based on model architecture."""
        # Common patterns for different model architectures
        model_lower = self.model_name.lower()
        
        if "mistral" in model_lower or "llama" in model_lower:
            return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        elif "gpt" in model_lower:
            return ["c_attn", "c_proj", "c_fc"]
        elif "bert" in model_lower:
            return ["query", "key", "value", "dense"]
        else:
            # Default: try to find attention layers
            return ["q_proj", "v_proj"]
    
    def load_dataset_from_file(self, file_path: str, text_column: str = "text") -> Dataset:
        """
        Load dataset from a JSON, JSONL, or CSV file.
        
        Args:
            file_path: Path to the dataset file
            text_column: Name of the column containing text data
            
        Returns:
            Hugging Face Dataset object
        """
        print(f"Loading dataset from {file_path}...")
        
        if file_path.endswith('.jsonl'):
            dataset = load_dataset('json', data_files=file_path, split='train')
        elif file_path.endswith('.json'):
            with open(file_path, 'r') as f:
                data = json.load(f)
            if isinstance(data, list):
                dataset = Dataset.from_list(data)
            else:
                dataset = Dataset.from_dict(data)
        elif file_path.endswith('.csv'):
            dataset = load_dataset('csv', data_files=file_path, split='train')
        else:
            raise ValueError(f"Unsupported file format: {file_path}")
        
        return dataset
    
    def load_dataset_from_huggingface(self, dataset_name: str, split: str = "train") -> Dataset:
        """
        Load dataset from Hugging Face Hub.
        
        Args:
            dataset_name: Hugging Face dataset identifier
            split: Dataset split to load
            
        Returns:
            Hugging Face Dataset object
        """
        print(f"Loading dataset from Hugging Face: {dataset_name}...")
        dataset = load_dataset(dataset_name, split=split)
        return dataset
    
    def preprocess_function(self, examples: Dict[str, Any], text_column: str = "text") -> Dict[str, Any]:
        """
        Preprocess the dataset for training.
        
        Args:
            examples: Batch of examples from the dataset
            text_column: Name of the column containing text data
            
        Returns:
            Tokenized examples
        """
        # Handle both single string and list of strings
        texts = examples[text_column] if isinstance(examples[text_column], list) else [examples[text_column]]
        
        # Tokenize
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        # For causal LM, labels are the same as input_ids
        tokenized["labels"] = tokenized["input_ids"].clone()
        
        return tokenized
    
    def fine_tune(
        self,
        dataset: Dataset,
        text_column: str = "text",
        num_epochs: int = 3,
        batch_size: int = 4,
        gradient_accumulation_steps: int = 4,
        learning_rate: float = 2e-4,
        warmup_steps: int = 100,
        save_steps: int = 500,
        logging_steps: int = 50,
        eval_dataset: Optional[Dataset] = None,
    ):
        """
        Fine-tune the model using QLoRA.
        
        Args:
            dataset: Training dataset
            text_column: Name of the column containing text data
            num_epochs: Number of training epochs
            batch_size: Training batch size
            gradient_accumulation_steps: Gradient accumulation steps
            learning_rate: Learning rate
            warmup_steps: Number of warmup steps
            save_steps: Steps between model saves
            logging_steps: Steps between logging
            eval_dataset: Optional evaluation dataset
        """
        print("Preprocessing dataset...")
        tokenized_dataset = dataset.map(
            lambda x: self.preprocess_function(x, text_column),
            batched=True,
            remove_columns=dataset.column_names,
        )
        
        # Training arguments
        # Use CPU-friendly settings when CUDA is not available
        training_args_dict = {
            "output_dir": self.output_dir,
            "num_train_epochs": num_epochs,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": gradient_accumulation_steps,
            "learning_rate": learning_rate,
            "warmup_steps": warmup_steps,
            "logging_steps": logging_steps,
            "save_steps": save_steps,
            "save_total_limit": 3,
            "report_to": "tensorboard",
            "run_name": f"{self.model_name.split('/')[-1]}_healthcare_qlora",
        }
        
        # Add evaluation settings if eval dataset provided
        if eval_dataset is not None:
            training_args_dict["eval_strategy"] = "steps"
            training_args_dict["eval_steps"] = save_steps
            training_args_dict["load_best_model_at_end"] = True
        else:
            training_args_dict["eval_strategy"] = "no"
        
        # Use GPU optimizations only if CUDA is available
        if self.use_cuda:
            training_args_dict["fp16"] = True
            training_args_dict["optim"] = "paged_adamw_8bit"
        else:
            training_args_dict["fp16"] = False
            training_args_dict["optim"] = "adamw_torch"  # CPU-compatible optimizer
        
        training_args = TrainingArguments(**training_args_dict)
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,  # Causal LM, not masked LM
        )
        
        # Prepare eval dataset if provided
        eval_tokenized = None
        if eval_dataset is not None:
            eval_tokenized = eval_dataset.map(
                lambda x: self.preprocess_function(x, text_column),
                batched=True,
                remove_columns=eval_dataset.column_names,
            )
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=tokenized_dataset,
            eval_dataset=eval_tokenized,
            data_collator=data_collator,
        )
        
        # Train
        print("Starting training...")
        trainer.train()
        
        # Save final model
        print(f"Saving model to {self.output_dir}...")
        trainer.save_model()
        self.tokenizer.save_pretrained(self.output_dir)
        
        print("Fine-tuning completed!")
    
    def save_model(self, path: Optional[str] = None):
        """Save the fine-tuned model."""
        save_path = path or self.output_dir
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        print(f"Model saved to {save_path}")


def main():
    """Main function to run fine-tuning."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune a healthcare LLM using QLoRA")
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-v0.1",
                       help="Hugging Face model name")
    parser.add_argument("--dataset_path", type=str, required=True,
                       help="Path to training dataset file (JSON, JSONL, or CSV)")
    parser.add_argument("--text_column", type=str, default="text",
                       help="Name of the text column in the dataset")
    parser.add_argument("--output_dir", type=str, default="./healthcare_model_output",
                       help="Output directory for the fine-tuned model")
    parser.add_argument("--num_epochs", type=int, default=3,
                       help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4,
                       help="Training batch size")
    parser.add_argument("--learning_rate", type=float, default=2e-4,
                       help="Learning rate")
    parser.add_argument("--max_length", type=int, default=512,
                       help="Maximum sequence length")
    parser.add_argument("--lora_r", type=int, default=16,
                       help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32,
                       help="LoRA alpha")
    
    args = parser.parse_args()
    
    # Initialize fine-tuner
    fine_tuner = HealthcareModelFineTuner(
        model_name=args.model_name,
        output_dir=args.output_dir,
        max_length=args.max_length,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
    )
    
    # Load dataset
    if args.dataset_path.startswith("hf://") or "/" in args.dataset_path and not os.path.exists(args.dataset_path):
        # Assume it's a Hugging Face dataset
        dataset_name = args.dataset_path.replace("hf://", "")
        dataset = fine_tuner.load_dataset_from_huggingface(dataset_name)
    else:
        # Load from file
        dataset = fine_tuner.load_dataset_from_file(args.dataset_path, args.text_column)
    
    # Fine-tune
    fine_tuner.fine_tune(
        dataset=dataset,
        text_column=args.text_column,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )


if __name__ == "__main__":
    main()

