# Qwen QLoRA Training

Recommended local model for the RTX 3060 12GB:

```text
unsloth/Qwen2.5-7B-Instruct-bnb-4bit
```

Create the Windows CUDA environment:

```powershell
.\scripts\setup_qwen_cuda.ps1
```

Prepare the Q&A dataset:

```powershell
.\.venv-qwen-cuda\Scripts\python.exe training\prepare_qwen_dataset.py --input "merged_cleaned_dataset_Q&A.jsonl"
```

Download the model:

```powershell
.\.venv-qwen-cuda\Scripts\python.exe training\download_model.py
```

Smoke-test loading:

```powershell
.\.venv-qwen-cuda\Scripts\python.exe training\smoke_qwen.py
```

Run a one-step training smoke test:

```powershell
.\.venv-qwen-cuda\Scripts\python.exe training\train_qwen_qlora.py --dataset-path training\data\qwen_sft\train.jsonl --model-id models\qwen2.5-7b-instruct-bnb-4bit --max-steps 1
```

Smoke-test the saved LoRA adapter:

```powershell
.\.venv-qwen-cuda\Scripts\python.exe training\smoke_lora.py --adapter outputs\qwen_smoke_lora_2
```

For the real run, remove `--max-steps 1`. Keep the books in RAG and train only on Q&A pairs.

## Merge The Adapter

Download the full-precision base model:

```powershell
.\.venv-qwen-cuda\Scripts\python.exe training\download_model.py --model-id Qwen/Qwen2.5-7B-Instruct --local-dir models\qwen2.5-7b-instruct
```

Merge the LoRA adapter into a standalone fp16 model:

```powershell
.\.venv-qwen-cuda\Scripts\python.exe training\merge_lora.py --base-model models\qwen2.5-7b-instruct --adapter outputs\qwen2_5_7b_psychology_lora --output-dir outputs\qwen2_5_7b_psychology_merged_16bit
```

Smoke-test the merged standalone model by loading it in 4-bit:

```powershell
.\.venv-qwen-cuda\Scripts\python.exe training\smoke_merged.py --model outputs\qwen2_5_7b_psychology_merged_16bit --load-in-4bit
```
