# Healthcare LLM Fine-tuning with QLoRA

This project provides a complete setup for fine-tuning healthcare-related language models using QLoRA (Quantized Low-Rank Adaptation). QLoRA enables efficient fine-tuning of large language models by using 4-bit quantization and low-rank adapters, significantly reducing memory requirements.

## Features

- **QLoRA Fine-tuning**: Efficient fine-tuning with 4-bit quantization
- **Multiple Model Support**: Works with Mistral, Llama, GPT, and BERT-based models
- **Flexible Dataset Loading**: Supports JSON, JSONL, CSV files and Hugging Face datasets
- **Auto-detection**: Automatically detects target modules for LoRA based on model architecture
- **Memory Efficient**: Requires much less GPU memory than full fine-tuning

## Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd healthcaremodel
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start with Mistral Model

The project is configured to use **Mistral-7B** by default, which is excellent for healthcare fine-tuning.

📖 **For detailed information about what data you can train on, see [DATA_GUIDE.md](DATA_GUIDE.md)**

### 1. Prepare Your Dataset

Your dataset should be in one of these formats:

**JSONL format** (recommended):
```jsonl
{"text": "Patient presents with chest pain and shortness of breath. Diagnosis: Acute myocardial infarction."}
{"text": "Medical history: Diabetes type 2, hypertension. Current medications: Metformin, Lisinopril."}
{"text": "Lab results: Hemoglobin 12.5 g/dL, White blood cell count 7.2 x 10^9/L."}
```

**JSON format**:
```json
[
  {"text": "Patient presents with chest pain..."},
  {"text": "Medical history: Diabetes type 2..."}
]
```

**CSV format**:
```csv
text
"Patient presents with chest pain..."
"Medical history: Diabetes type 2..."
```

### 2. Run Fine-tuning

**Easy way (Mistral-specific script):**
```bash
python fine_tune_mistral.py --dataset_path "./data/healthcare_dataset.jsonl"
```

**Full control (general script):**
```bash
python fine_tune_qlora.py \
    --model_name "mistralai/Mistral-7B-v0.1" \
    --dataset_path "./data/healthcare_dataset.jsonl" \
    --text_column "text" \
    --output_dir "./healthcare_model_output" \
    --num_epochs 3 \
    --batch_size 4 \
    --learning_rate 2e-4
```

### 3. Using Hugging Face Datasets

You can also use datasets from Hugging Face Hub:
```bash
python fine_tune_qlora.py \
    --model_name "mistralai/Mistral-7B-v0.1" \
    --dataset_path "hf://medical-datasets/healthcare-qa" \
    --output_dir "./healthcare_model_output"
```

## Recommended Healthcare Models

Here are some healthcare-related models you can fine-tune:

1. **Mistral-7B** (General purpose, great for QLoRA):
   - Model: `mistralai/Mistral-7B-v0.1`
   - Good for: General healthcare Q&A, medical text generation

2. **BioGPT** (Biomedical text generation):
   - Model: `microsoft/BioGPT-Large`
   - Good for: Biomedical literature, research papers

3. **BioBERT** (Biomedical BERT):
   - Model: `dmis-lab/biobert-base-cased-v1.2`
   - Good for: Named entity recognition, classification tasks

4. **ClinicalBERT** (Clinical notes):
   - Model: `emilyalsentzer/Bio_ClinicalBERT`
   - Good for: Clinical note analysis, medical records

5. **Llama 2** (Requires access):
   - Model: `meta-llama/Llama-2-7b-hf`
   - Good for: General purpose healthcare applications

## Configuration Options

### Model Parameters

- `--model_name`: Hugging Face model identifier
- `--max_length`: Maximum sequence length (default: 512)

### LoRA Parameters

- `--lora_r`: LoRA rank (default: 16, higher = more parameters)
- `--lora_alpha`: LoRA alpha scaling factor (default: 32)

### Training Parameters

- `--num_epochs`: Number of training epochs (default: 3)
- `--batch_size`: Training batch size (default: 4)
- `--learning_rate`: Learning rate (default: 2e-4)
- `--gradient_accumulation_steps`: Gradient accumulation (default: 4)

## Example: Creating Sample Datasets

**Quick way - Generate sample data:**
```bash
python create_sample_dataset.py
```

**Create multiple example datasets:**
```bash
python data_examples.py
```

**Manual creation - Create a sample dataset file `data/sample_healthcare.jsonl`:**

```python
import json

data = [
    {"text": "Patient presents with acute chest pain radiating to left arm. ECG shows ST elevation. Diagnosis: STEMI."},
    {"text": "Medical history: Type 2 diabetes, hypertension. Medications: Metformin 500mg BID, Lisinopril 10mg daily."},
    {"text": "Lab results: Hemoglobin 14.2 g/dL, WBC 8.5, Platelets 250k. All within normal limits."},
    {"text": "Physical examination: Blood pressure 120/80, heart rate 72 bpm, respiratory rate 16, temperature 98.6°F."},
    {"text": "Treatment plan: Start statin therapy, lifestyle modifications, follow-up in 3 months."}
]

with open("data/sample_healthcare.jsonl", "w") as f:
    for item in data:
        f.write(json.dumps(item) + "\n")
```

## Memory Requirements

QLoRA significantly reduces memory requirements:
- **Full fine-tuning**: ~40-80GB GPU memory for 7B models
- **QLoRA**: ~8-16GB GPU memory for 7B models

Recommended GPU:
- Minimum: NVIDIA GPU with 8GB VRAM (RTX 3060, RTX 3070)
- Recommended: NVIDIA GPU with 16GB+ VRAM (RTX 3090, RTX 4090, A100)

## Using the Fine-tuned Model

After fine-tuning, you can load and use your model:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Load base model
base_model = AutoModelForCausalLM.from_pretrained(
    "mistralai/Mistral-7B-v0.1",
    device_map="auto"
)

# Load fine-tuned LoRA weights
model = PeftModel.from_pretrained(base_model, "./healthcare_model_output")
tokenizer = AutoTokenizer.from_pretrained("./healthcare_model_output")

# Generate text
prompt = "Patient presents with:"
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_length=200, temperature=0.7)
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
```

## Troubleshooting

### Out of Memory Errors
- Reduce `batch_size` (try 1 or 2)
- Increase `gradient_accumulation_steps`
- Reduce `max_length`
- Use a smaller model

### Slow Training
- Increase `batch_size` if you have more GPU memory
- Reduce `gradient_accumulation_steps`
- Use `fp16` training (already enabled)

### Model Not Loading
- Check if you have access to the model (some models require approval)
- Verify your internet connection for downloading models
- Check Hugging Face authentication: `huggingface-cli login`

## Resources

- [QLoRA Paper](https://arxiv.org/abs/2305.14314)
- [PEFT Documentation](https://huggingface.co/docs/peft)
- [Transformers Documentation](https://huggingface.co/docs/transformers)

## License

This project is provided as-is for educational and research purposes. Please check the licenses of the models you use.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

