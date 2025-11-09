"""
Inference script for using the fine-tuned healthcare model.
This script loads the fine-tuned QLoRA model and generates predictions.
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
import argparse


def load_model(
    base_model_name: str,
    lora_model_path: str,
    use_4bit: bool = True
):
    """
    Load the base model and fine-tuned LoRA weights.
    
    Args:
        base_model_name: Name of the base model
        lora_model_path: Path to the fine-tuned LoRA model
        use_4bit: Whether to use 4-bit quantization
    
    Returns:
        model, tokenizer
    """
    print(f"Loading base model: {base_model_name}...")
    
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            device_map="auto",
            trust_remote_code=True,
        )
    
    print(f"Loading LoRA weights from {lora_model_path}...")
    model = PeftModel.from_pretrained(base_model, lora_model_path)
    
    # Merge LoRA weights for faster inference (optional)
    # model = model.merge_and_unload()
    
    tokenizer = AutoTokenizer.from_pretrained(lora_model_path)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    return model, tokenizer


def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_length: int = 256,
    temperature: float = 0.7,
    top_p: float = 0.9,
    top_k: int = 50,
    do_sample: bool = True
):
    """
    Generate text using the fine-tuned model.
    
    Args:
        model: The fine-tuned model
        tokenizer: The tokenizer
        prompt: Input prompt
        max_length: Maximum generation length
        temperature: Sampling temperature
        top_p: Nucleus sampling parameter
        top_k: Top-k sampling parameter
        do_sample: Whether to use sampling
    
    Returns:
        Generated text
    """
    # Tokenize input
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=max_length,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            do_sample=do_sample,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    # Decode output
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    
    # Remove the input prompt from output (if it's included)
    if generated_text.startswith(prompt):
        generated_text = generated_text[len(prompt):].strip()
    
    return generated_text


def interactive_mode(model, tokenizer):
    """Run interactive inference mode."""
    print("\n" + "="*50)
    print("Interactive Healthcare Model Inference")
    print("Type 'quit' or 'exit' to stop")
    print("="*50 + "\n")
    
    while True:
        try:
            prompt = input("Enter your prompt: ").strip()
            
            if prompt.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not prompt:
                continue
            
            print("\nGenerating response...")
            response = generate_text(model, tokenizer, prompt)
            print(f"\nResponse: {response}\n")
            print("-"*50 + "\n")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")


def main():
    parser = argparse.ArgumentParser(description="Run inference with fine-tuned healthcare model")
    parser.add_argument("--base_model", type=str, default="mistralai/Mistral-7B-v0.1",
                       help="Base model name")
    parser.add_argument("--lora_model", type=str, required=True,
                       help="Path to fine-tuned LoRA model")
    parser.add_argument("--prompt", type=str, default=None,
                       help="Input prompt (if not provided, runs in interactive mode)")
    parser.add_argument("--max_length", type=int, default=256,
                       help="Maximum generation length")
    parser.add_argument("--temperature", type=float, default=0.7,
                       help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9,
                       help="Nucleus sampling parameter")
    parser.add_argument("--top_k", type=int, default=50,
                       help="Top-k sampling parameter")
    parser.add_argument("--no_4bit", action="store_true",
                       help="Disable 4-bit quantization")
    
    args = parser.parse_args()
    
    # Load model
    model, tokenizer = load_model(
        args.base_model,
        args.lora_model,
        use_4bit=not args.no_4bit
    )
    
    # Run inference
    if args.prompt:
        print(f"Prompt: {args.prompt}\n")
        response = generate_text(
            model,
            tokenizer,
            args.prompt,
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        print(f"Response: {response}")
    else:
        interactive_mode(model, tokenizer)


if __name__ == "__main__":
    main()

