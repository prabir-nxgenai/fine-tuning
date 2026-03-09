#!/usr/bin/env python3
# fine_tune_llm.py
"""
Fine-tunes a local DeepSeek-R1 Distill Llama 8B model using Unsloth + LoRA (PEFT)
on a medical reasoning SFT dataset stored locally in Hugging Face format.


Typical install:
  pip install unsloth trl transformers datasets torch

Run:
  python fine_tune_llm.py

Assumptions:
  - You have a CUDA-capable GPU visible to PyTorch.
  - The model exists locally at: ./local-DeepSeek-R1-Distill-Llama-8B
  - The dataset exists locally at: ./medical-o1-reasoning-SFT/hf_format
"""

# =============================================================================
# Imports
# =============================================================================

# Unsloth provides accelerated loading, fine-tuning utilities, and optimized kernels.
from unsloth import FastLanguageModel

# torch is required for moving tensors to GPU, and for training under the hood.
import torch

# os is used for filesystem-related operations.
import os

# Hugging Face datasets provides efficient dataset loading and preprocessing.
from datasets import load_from_disk

# TRL (Transformer Reinforcement Learning library) includes SFTTrainer for supervised fine-tuning.
from trl import SFTTrainer

# Transformers training arguments define hyperparameters and trainer behavior.
from transformers import TrainingArguments

# Unsloth helper to choose bf16 vs fp16 based on GPU capability.
from unsloth import is_bfloat16_supported


# =============================================================================
# 0) Optional sanity check: confirm CUDA is actually available
# =============================================================================
# If CUDA is not available, Unsloth will fail (and training is not possible).
# This is one of the first checks to run when debugging GPU issues.

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is not available to PyTorch. "
        "Fix your PyTorch + CUDA install before running fine-tuning."
    )

print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0))


# =============================================================================
# 1) Model + Tokenizer Loading (Base Model)
# =============================================================================

# max_seq_length controls maximum context length used for training/inference.
# Unsloth supports RoPE scaling internally, which helps with longer contexts.
max_seq_length = 2048

# dtype=None lets Unsloth auto-select the best dtype.
# - float16 is typical for older GPUs
# - bfloat16 is preferred on Ampere+ for stability
dtype = None

# load_in_4bit=True enables 4-bit quantized loading (QLoRA-style).
# This reduces VRAM usage drastically and is commonly used for PEFT.
load_in_4bit = True

# Load the model and tokenizer from a local directory.
# IMPORTANT: This path must contain the HF model files (config, tokenizer, weights).
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./local-DeepSeek-R1-Distill-Llama-8B",
    max_seq_length=max_seq_length,
    dtype=dtype,
    load_in_4bit=load_in_4bit,
)


# =============================================================================
# 2) Prompt Templates (Inference vs Training)
# =============================================================================

# prompt_style is used for inference *without* a known chain-of-thought.
# We keep the <think> tag open, letting the model generate reasoning.
prompt_style = """Below is an instruction that describes a task, paired with an input that provides further context. 
Write a response that appropriately completes the request. 
Before answering, think carefully about the question and create a step-by-step chain of thoughts to ensure a logical and accurate response.

### Instruction:
You are a medical expert with advanced knowledge in clinical reasoning, diagnostics, and treatment planning. 
Please answer the following medical question. 

### Question:
{}

### Response:
<think>{}"""

# train_prompt_style is used for supervised fine-tuning.
# It includes the dataset-provided chain-of-thought (Complex_CoT) inside <think>...</think>,
# and then appends the final "Response" (answer).
train_prompt_style = """Below is an instruction that describes a task, paired with an input that provides further context. 
Write a response that appropriately completes the request. 
Before answering, think carefully about the question and create a step-by-step chain of thoughts to ensure a logical and accurate response.

### Instruction:
You are a medical expert with advanced knowledge in clinical reasoning, diagnostics, and treatment planning. 
Please answer the following medical question. 

### Question:
{}

### Response:
<think>
{}
</think>
{}"""


# =============================================================================
# 3) Pre-Training Inference Sanity Check
# =============================================================================
# This block verifies that:
#   - the model loads correctly
#   - the tokenizer works
#   - the GPU inference path works
#   - generation produces coherent output BEFORE training
#
# This is a practical debugging step: if inference fails here, training will fail later.

question = (
    "A 69-year-old man is experiencing burning pain, tingling, numbness, itching, "
    "and pins-and-needles sensations over the outer right thigh after 15-20 minutes "
    "of standing. The symptoms go away after sitting down. The man has diabetes, "
    "but controlled. What could be the possible cause(s) of his symptoms?"
)

# Put model into inference-optimized mode (Unsloth speeds this up).
FastLanguageModel.for_inference(model)

# Tokenize prompt and move tensors to GPU.
# NOTE: .to('cuda') requires CUDA to be available.
inputs = tokenizer([prompt_style.format(question, "")], return_tensors="pt").to("cuda")

# Generate model output.
outputs = model.generate(
    input_ids=inputs.input_ids,
    attention_mask=inputs.attention_mask,
    max_new_tokens=1200,
    use_cache=True,  # caching speeds autoregressive generation
)

# Decode back to text.
response = tokenizer.batch_decode(outputs)
print("\n================ PRE-TRAIN INFERENCE ================\n")
print(response[0].split("### Response:")[1])


# =============================================================================
# 4) Dataset Formatting Function (Question + CoT + Answer -> "text")
# =============================================================================

# EOS token is appended so training knows when the sample ends.
# Without EOS, the model may learn to "run on" into the next sample.
EOS_TOKEN = tokenizer.eos_token

def formatting_prompts_func(examples):
    """
    Converts dataset columns into a single 'text' field used for SFT training.

    Input dataset columns (typical):
      - examples["Question"]     : medical question text
      - examples["Complex_CoT"]  : chain-of-thought / step-by-step reasoning
      - examples["Response"]     : final answer

    Output:
      - {"text": [ ... ]}  where each item is:
            train_prompt_style.format(question, cot, answer) + EOS_TOKEN

    Why batched=True matters:
      - examples becomes a dict of lists instead of single values
      - faster processing
    """
    inputs = examples["Question"]
    cots   = examples["Complex_CoT"]
    outputs = examples["Response"]

    texts = []
    for q, cot, ans in zip(inputs, cots, outputs):
        # Create a fully formed training sample:
        #   instruction + question + <think>cot</think> + final answer + EOS
        text = train_prompt_style.format(q, cot, ans) + EOS_TOKEN
        texts.append(text)

    return {"text": texts}


# =============================================================================
# 5) Load Dataset From Disk and Subsample for Training
# =============================================================================
# IMPORTANT:
# - load_from_disk() returns either:
#     Dataset         (single split)
#   or
#     DatasetDict     (multiple splits like {"train":..., "test":...})
#
# Your earlier error showed you often have a DatasetDict.
# So this code handles both cases safely.

dataset_path = "./medical-o1-reasoning-SFT/hf_format"

dataset_on_disk = load_from_disk(dataset_path, "en")

# Handle DatasetDict vs Dataset.
if hasattr(dataset_on_disk, "keys"):
    # DatasetDict case (common): choose the train split explicitly.
    print("Detected DatasetDict splits:", list(dataset_on_disk.keys()))
    base_train = dataset_on_disk["train"]
else:
    # Dataset case: the object is already a Dataset.
    base_train = dataset_on_disk

# Shuffle before selecting so we get a random subset (better than always first rows).
base_train = base_train.shuffle(seed=42)

# Select up to N rows (safe even if dataset has fewer than 16000).
N = min(16000, len(base_train))
train_dataset = base_train.select(range(N))

print("\nRows in raw training subset:", len(train_dataset))

# Map formatting function to create "text" field (the trainer reads dataset_text_field="text").
dataset = train_dataset.map(
    formatting_prompts_func,
    batched=True,
)

print("Rows after formatting:", len(dataset))
print("\nFirst formatted sample:\n")
print(dataset["text"][0])


# =============================================================================
# 6) Attach LoRA Adapters (PEFT) to the Base Model
# =============================================================================
# This is the "parameter-efficient fine-tuning" step.
# Instead of updating all model weights, we inject small trainable matrices
# into key transformer modules (q/k/v projections, MLP layers, etc.).
#
# Benefits:
# - Much lower memory usage
# - Faster training
# - Less risk of overwriting base model knowledge
# - Easy to share adapters

model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # LoRA rank: higher = more capacity, more memory/compute
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,      # scaling factor; often set equal to r
    lora_dropout=0,     # dropout for LoRA layers; 0 is common for SFT
    bias="none",        # do not train biases (saves params)
    use_gradient_checkpointing="unsloth",  # reduces memory for long contexts
    random_state=3407,  # reproducibility
    use_rslora=False,   # Rank-stabilized LoRA; leave False unless you need it
    loftq_config=None,  # optional quant-aware LoRA setup
)


# =============================================================================
# 7) Training Setup (Quick Test Run)
# =============================================================================
# This section defines hyperparameters for training. Your current setup is
# deliberately small (max_steps=10) to validate the pipeline.
#
# For real training, use num_train_epochs + warmup_ratio.

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=max_seq_length,
    dataset_num_proc=4,  # parallel preprocessing workers
    args=TrainingArguments(
        per_device_train_batch_size=2,      # micro-batch size per step
        gradient_accumulation_steps=4,      # effective batch = 2*4 = 8
        warmup_steps=5,                     # ramp up LR for stability
        max_steps=10,                       # quick test run (very short)
        learning_rate=2e-4,                 # LoRA LR often in 1e-4..2e-4
        fp16=not is_bfloat16_supported(),   # fp16 if bf16 not supported
        bf16=is_bfloat16_supported(),       # prefer bf16 on modern GPUs
        logging_steps=10,                   # print logs every 10 steps
        optim="adamw_8bit",                 # memory-efficient optimizer
        weight_decay=0.01,                  # regularization
        lr_scheduler_type="linear",         # simple stable schedule
        seed=3407,                          # reproducibility
        output_dir="outputs",               # checkpoints/logs
        report_to="none",                   # avoid wandb unless you want it
    ),
)

# #DGX Spark specific - For PRODUCTION TRAINING, use num_train_epochs + warmup_ratio instead of max_steps.

# from trl import SFTTrainer
# from transformers import TrainingArguments
# from unsloth import is_bfloat16_supported

# trainer = SFTTrainer(
#     model=model,
#     tokenizer=tokenizer,
#     train_dataset=dataset,
#     dataset_text_field="text",
#     max_seq_length=max_seq_length,
#     dataset_num_proc=4,
#     args=TrainingArguments(
#         per_device_train_batch_size=4,
#         gradient_accumulation_steps=8,
#         num_train_epochs=1,
#         warmup_ratio=0.03,
#         learning_rate=1e-4,
#         fp16=not is_bfloat16_supported(),
#         bf16=is_bfloat16_supported(),
#         logging_steps=25,
#         optim="adamw_8bit",
#         weight_decay=0.01,
#         lr_scheduler_type="cosine",
#         seed=3407,
#         output_dir="outputs",
#         save_steps=500,
#         save_total_limit=2,
#         report_to="none",
#     ),
# )



# Train the LoRA adapters (base model weights remain frozen).
trainer_stats = trainer.train()


# =============================================================================
# 8) Post-Training Inference Check
# =============================================================================
# Re-run the same question to see whether the model behavior improved.

FastLanguageModel.for_inference(model)
inputs = tokenizer([prompt_style.format(question, "")], return_tensors="pt").to("cuda")

outputs = model.generate(
    input_ids=inputs.input_ids,
    attention_mask=inputs.attention_mask,
    max_new_tokens=1200,
    use_cache=True,
)

response = tokenizer.batch_decode(outputs)
print("\n================ POST-TRAIN INFERENCE ================\n")
print(response[0].split("### Response:")[1])


# =============================================================================
# 9) Save the Fine-Tuned Model
# =============================================================================
# Two common save options:
#   1) Save LoRA adapters only (small, best for distribution)
#   2) Save merged model (base + LoRA merged into 16-bit weights)

new_model_local = "DeepSeek-R1-Medical-FT-8b-16bts"

# Save PEFT adapter form (directory contains adapter config/weights).
model.save_pretrained(new_model_local)
tokenizer.save_pretrained(new_model_local)

# Save a merged 16-bit model (larger, convenient for deployment without PEFT).
model.save_pretrained_merged(
    new_model_local,
    tokenizer,
    save_method="merged_16bit",
)

print(f"\nSaved fine-tuned model to: {new_model_local}\n")

