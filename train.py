"""
Fine-Tuning Script for Custom LLM Assistant using Unsloth

This script fine-tunes a Llama-3-8B-Instruct model on your custom dataset.
Optimized for speed and memory efficiency using 4-bit quantization and LoRA.

Usage:
    python train.py --data_path data/sample_data.jsonl --output_dir models/my_custom_model

Requirements:
    - NVIDIA GPU with at least 8GB VRAM (16GB recommended)
    - CUDA 11.8 or higher
    - Unsloth library installed
"""

import os
import argparse
from pathlib import Path
from datetime import datetime
from typing import Optional

from unsloth import FastLanguageModel
from trl import SFTTrainer
from transformers import TrainingArguments
from datasets import load_dataset


def get_model_config(model_name: str = "unsloth/llama-3-8b-Instruct-bnb-4bit"):
    """Get model configuration based on model name."""
    configs = {
        "llama-3-8b": "unsloth/llama-3-8b-Instruct-bnb-4bit",
        "llama-3-70b": "unsloth/llama-3-70b-Instruct-bnb-4bit",
        "mistral-7b": "unsloth/mistral-7b-instruct-v0.3-bnb-4bit",
        "phi-3-mini": "unsloth/Phi-3-mini-4k-instruct-bnb-4bit",
    }
    return configs.get(model_name, model_name)


def load_and_prepare_dataset(data_path: str, validation_split: float = 0.1):
    """Load dataset and optionally split into train/val."""
    dataset = load_dataset("json", data_files=data_path, split="train")
    
    # Format dataset for instruction tuning
    def formatting_prompts_func(examples):
        texts = []
        for messages_list in examples["messages"]:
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
        remove_columns=dataset.column_names
    )
    
    return dataset


def train(
    data_path: str,
    output_dir: str = "models/custom_model",
    model_name: str = "llama-3-8b",
    max_seq_length: int = 2048,
    r: int = 16,
    lora_alpha: int = 16,
    lora_dropout: float = 0,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    max_steps: int = 600,
    learning_rate: float = 2e-4,
    warmup_steps: int = 100,
    logging_steps: int = 10,
    save_steps: int = 100,
    use_4bit: bool = True,
    resume_from_checkpoint: Optional[str] = None,
):
    """
    Fine-tune a language model using Unsloth and LoRA.
    
    Args:
        data_path: Path to JSONL dataset file
        output_dir: Directory to save the trained model
        model_name: Base model to fine-tune
        max_seq_length: Maximum sequence length
        r: LoRA rank
        lora_alpha: LoRA alpha parameter
        lora_dropout: LoRA dropout
        batch_size: Training batch size per device
        gradient_accumulation_steps: Gradient accumulation steps
        max_steps: Maximum training steps
        learning_rate: Learning rate
        warmup_steps: Warmup steps for learning rate scheduler
        logging_steps: Steps between logging
        save_steps: Steps between saving checkpoints
        use_4bit: Use 4-bit quantization for memory efficiency
        resume_from_checkpoint: Path to checkpoint to resume from
    """
    
    print(f"=" * 60)
    print(f"Starting Fine-Tuning")
    print(f"=" * 60)
    print(f"Model: {model_name}")
    print(f"Dataset: {data_path}")
    print(f"Output: {output_dir}")
    print(f"=" * 60)
    
    # Create output directory
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # 1. Load Model
    print("\n[1/5] Loading model...")
    model_name_resolved = get_model_config(model_name)
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name_resolved,
        max_seq_length=max_seq_length,
        load_in_4bit=use_4bit,
    )
    
    # 2. Prepare PEFT (Parameter-Efficient Fine-Tuning)
    print("\n[2/5] Setting up LoRA adapters...")
    target_modules = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj"
    ]
    
    model = FastLanguageModel.get_peft_model(
        model,
        r=r,
        target_modules=target_modules,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",  # Optimized gradient checkpointing
        random_state=42,
    )
    
    # 3. Load Dataset
    print("\n[3/5] Loading and preparing dataset...")
    dataset = load_and_prepare_dataset(data_path)
    print(f"Dataset size: {len(dataset)} examples")
    
    # 4. Train
    print("\n[4/5] Starting training...")
    
    # Create timestamped run directory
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
        fp16=not torch.cuda.is_bf16_supported(),
        bf16=torch.cuda.is_bf16_supported(),
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        seed=42,
        run_name=run_name,
        report_to="none",  # Set to "wandb" if using Weights & Biases
    )
    
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        args=training_args,
    )
    
    # Train the model
    trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    
    # 5. Save Model
    print("\n[5/5] Saving model...")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print(f"\n" + "=" * 60)
    print(f"Training Complete!")
    print(f"Model saved to: {output_dir}")
    print(f"=" * 60)
    
    return model, tokenizer


def inference(model_path: str, prompt: str, tokenizer_path: Optional[str] = None):
    """
    Run inference with a fine-tuned model.
    
    Args:
        model_path: Path to the fine-tuned model
        prompt: Input prompt
        tokenizer_path: Path to tokenizer (defaults to model_path)
    """
    if tokenizer_path is None:
        tokenizer_path = model_path
    
    print(f"Loading model from {model_path}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=2048,
    )
    
    FastLanguageModel.for_inference(model)
    
    # Format prompt
    messages = [
        {"role": "user", "content": prompt}
    ]
    
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    
    inputs = tokenizer(text, return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=512,
        temperature=0.7,
        top_p=0.9,
        do_sample=True,
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\nPrompt: {prompt}")
    print(f"\nResponse: {response}")
    
    return response


def main():
    parser = argparse.ArgumentParser(description='Fine-tune LLM using Unsloth')
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to JSONL dataset file')
    parser.add_argument('--output_dir', type=str, default='models/custom_model',
                        help='Directory to save the trained model')
    parser.add_argument('--model_name', type=str, default='llama-3-8b',
                        choices=['llama-3-8b', 'llama-3-70b', 'mistral-7b', 'phi-3-mini'],
                        help='Base model to fine-tune')
    parser.add_argument('--max_seq_length', type=int, default=2048,
                        help='Maximum sequence length')
    parser.add_argument('--r', type=int, default=16,
                        help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=16,
                        help='LoRA alpha parameter')
    parser.add_argument('--batch_size', type=int, default=2,
                        help='Training batch size')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4,
                        help='Gradient accumulation steps')
    parser.add_argument('--max_steps', type=int, default=600,
                        help='Maximum training steps')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                        help='Learning rate')
    parser.add_argument('--use_4bit', action='store_true', default=True,
                        help='Use 4-bit quantization')
    parser.add_argument('--no_4bit', action='store_false', dest='use_4bit',
                        help='Disable 4-bit quantization')
    parser.add_argument('--resume_from', type=str, default=None,
                        help='Resume training from checkpoint')
    parser.add_argument('--inference', action='store_true',
                        help='Run inference instead of training')
    parser.add_argument('--prompt', type=str, default=None,
                        help='Prompt for inference')
    
    args = parser.parse_args()
    
    if args.inference:
        if not args.prompt:
            args.prompt = input("Enter your prompt: ")
        inference(args.output_dir, args.prompt)
    else:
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
            use_4bit=args.use_4bit,
            resume_from_checkpoint=args.resume_from,
        )


# Import torch for CUDA check
import torch

if __name__ == '__main__':
    main()
