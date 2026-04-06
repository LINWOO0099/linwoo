"""
Fine-Tuning Script for Custom LLM Assistant - CPU Version

This script fine-tunes a model on your custom dataset using CPU.
Slower than GPU but works without CUDA.

Usage:
    python train_cpu.py --data_path data/sample_data.jsonl --output_dir models/my_model

Requirements:
    - transformers, peft, accelerate, datasets, trl installed
"""

import os
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)
from trl import SFTTrainer
from datasets import load_dataset


def get_model_config(model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"):
    """Get model configuration based on model name."""
    configs = {
        "llama-3-8b": "meta-llama/Meta-Llama-3-8B-Instruct",  # Requires HF login
        "mistral-7b": "mistralai/Mistral-7B-Instruct-v0.3",  # No login required
        "phi-3-mini": "microsoft/Phi-3-mini-4k-instruct",  # No login required, good for CPU
        "tinyllama": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",  # Small model, good for CPU testing
    }
    return configs.get(model_name, model_name)


def load_and_prepare_dataset(data_path: str, tokenizer, max_seq_length: int = 2048):
    """Load dataset and format for training."""
    dataset = load_dataset("json", data_files=data_path, split="train")

    def formatting_prompts_func(examples):
        texts = []
        for messages_list in examples["messages"]:
            try:
                text = tokenizer.apply_chat_template(
                    messages_list,
                    tokenize=False,
                    add_generation_prompt=False
                )
            except Exception:
                text = ""
                for msg in messages_list:
                    role = msg["role"]
                    content = msg["content"]
                    if role == "system":
                        text += f"<|system|>\n{content}</s>\n"
                    elif role == "user":
                        text += f"<|user|>\n{content}</s>\n"
                    elif role == "assistant":
                        text += f"<|assistant|>\n{content}</s>\n"
            texts.append(text)
        return {"text": texts}

    dataset = dataset.map(
        formatting_prompts_func,
        batched=True,
        remove_columns=dataset.column_names if "text" not in dataset.column_names else [],
    )

    return dataset


def train(
    data_path: str,
    output_dir: str = "models/custom_model",
    model_name: str = "phi-3-mini",
    max_seq_length: int = 1024,
    r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    max_steps: int = 100,
    learning_rate: float = 2e-4,
    warmup_steps: int = 10,
    logging_steps: int = 10,
    save_steps: int = 50,
    resume_from_checkpoint: Optional[str] = None,
):
    """
    Fine-tune a language model using Hugging Face Transformers and LoRA (CPU version).
    """

    print("=" * 60)
    print("Starting Fine-Tuning (CPU Mode)")
    print("=" * 60)
    print(f"Model: {model_name}")
    print(f"Dataset: {data_path}")
    print(f"Output: {output_dir}")
    print(f"Device: CPU")
    print("=" * 60)

    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # 1. Load Model and Tokenizer
    print("\n[1/5] Loading model...")
    model_name_resolved = get_model_config(model_name)

    tokenizer = AutoTokenizer.from_pretrained(model_name_resolved)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Load model without quantization for CPU
    model = AutoModelForCausalLM.from_pretrained(
        model_name_resolved,
        torch_dtype=torch.float32,  # Use float32 for CPU
        device_map=None,  # Don't use device_map for CPU
    )

    # 2. Prepare PEFT (Parameter-Efficient Fine-Tuning)
    print("\n[2/5] Setting up LoRA adapters...")

    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]

    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
        inference_mode=False,
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    # 3. Load Dataset
    print("\n[3/5] Loading and preparing dataset...")
    dataset = load_and_prepare_dataset(data_path, tokenizer, max_seq_length)
    print(f"Dataset size: {len(dataset)} examples")

    # 4. Train
    print("\n[4/5] Starting training...")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"run_{timestamp}"

    training_args = TrainingArguments(
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_steps=max_steps,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        logging_steps=logging_steps,
        save_steps=save_steps,
        output_dir=output_dir,
        fp16=False,  # Disable mixed precision for CPU
        bf16=False,
        optim="adamw_hf",  # Use standard AdamW for CPU
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        run_name=run_name,
        report_to="none",
        remove_unused_columns=False,
    )

    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        args=training_args,
        data_collator=data_collator,
    )

    # Train the model
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # 5. Save Model
    print("\n[5/5] Saving model...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print("\n" + "=" * 60)
    print("Training Complete!")
    print(f"Model saved to: {output_dir}")
    print("=" * 60)

    return model, tokenizer


def main():
    parser = argparse.ArgumentParser(description='Fine-tune LLM using Hugging Face Transformers (CPU)')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to JSONL dataset file')
    parser.add_argument('--output_dir', type=str, default='models/custom_model',
                        help='Directory to save the trained model')
    parser.add_argument('--model_name', type=str, default='tinyllama',
                        choices=['tinyllama', 'phi-3-mini', 'mistral-7b'],
                        help='Base model to fine-tune')
    parser.add_argument('--max_seq_length', type=int, default=1024,
                        help='Maximum sequence length')
    parser.add_argument('--r', type=int, default=16,
                        help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=16,
                        help='LoRA alpha parameter')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Training batch size')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=8,
                        help='Gradient accumulation steps')
    parser.add_argument('--max_steps', type=int, default=100,
                        help='Maximum training steps')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                        help='Learning rate')

    args = parser.parse_args()

    train(
        data_path=args.data_path,
        output_dir=args.output_dir,
        model_name=args.model_name,
        max_seq_length=args.max_seq_length,
        r=args.r,
        lora_alpha=args.lora_alpha,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
    )


if __name__ == '__main__':
    main()
