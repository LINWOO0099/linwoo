"""
Model Evaluation Script

Comprehensive evaluation for fine-tuned LLM models including:
- Perplexity calculation
- BLEU/ROUGE scores
- LLM-as-a-Judge evaluation
- Human evaluation template

Usage:
    python evaluate.py --model_path models/custom_model --test_data data/test.jsonl
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict
import statistics

# ML libraries
import torch
from tqdm import tqdm
from datasets import load_dataset

# Metrics
try:
    from evaluate import load as load_metric
    BLEU_AVAILABLE = True
except ImportError:
    BLEU_AVAILABLE = False
    print("Warning: 'evaluate' library not installed. BLEU/ROUGE scores unavailable.")
    print("Install with: pip install evaluate rouge_score")


@dataclass
class EvaluationResult:
    """Store evaluation metrics."""
    model_path: str
    test_samples: int
    perplexity: Optional[float] = None
    bleu_score: Optional[float] = None
    rouge_l_f1: Optional[float] = None
    llm_judge_score: Optional[float] = None
    llm_judge_reasoning: Optional[str] = None
    avg_response_length: Optional[float] = None
    evaluation_time: Optional[float] = None
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


class ModelEvaluator:
    """Evaluate fine-tuned language models."""
    
    def __init__(
        self,
        model_path: str,
        test_data_path: str,
        max_samples: Optional[int] = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        self.model_path = Path(model_path)
        self.test_data_path = test_data_path
        self.max_samples = max_samples
        self.device = device
        
        # Load model and tokenizer
        print(f"Loading model from {model_path}...")
        self._load_model()
        
        # Load test data
        print(f"Loading test data from {test_data_path}...")
        self.test_data = self._load_test_data()
        
        print(f"Evaluation setup complete. {len(self.test_data)} test samples.")
    
    def _load_model(self):
        """Load the model and tokenizer."""
        try:
            from unsloth import FastLanguageModel
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=str(self.model_path),
                max_seq_length=2048,
            )
            FastLanguageModel.for_inference(self.model)
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to transformers...")
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path),
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path))
            if self.device == "cuda":
                self.model.to(self.device)
    
    def _load_test_data(self) -> List[Dict]:
        """Load test dataset."""
        dataset = load_dataset("json", data_files=self.test_data_path, split="train")
        
        if self.max_samples:
            dataset = dataset.select(range(min(self.max_samples, len(dataset))))
        
        return list(dataset)
    
    def generate_response(self, prompt: str, max_tokens: int = 512) -> str:
        """Generate a response for a given prompt."""
        messages = [{"role": "user", "content": prompt}]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=0.7,
                top_p=0.9,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract only the assistant's response
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
        
        return response
    
    def calculate_perplexity(self) -> float:
        """Calculate perplexity on the test set."""
        print("Calculating perplexity...")
        self.model.eval()
        
        total_loss = 0
        num_batches = 0
        
        for sample in tqdm(self.test_data, desc="Perplexity"):
            messages = sample.get("messages", [])
            if len(messages) < 2:
                continue
            
            # Get the full conversation text
            text = self.tokenizer.apply_chat_template(messages, tokenize=False)
            
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / max(num_batches, 1)
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        return perplexity
    
    def calculate_bleu_rouge(self) -> Tuple[Optional[float], Optional[float]]:
        """Calculate BLEU and ROUGE-L scores."""
        if not BLEU_AVAILABLE:
            return None, None
        
        print("Calculating BLEU and ROUGE scores...")
        
        bleu_metric = load_metric("bleu")
        rouge_metric = load_metric("rouge")
        
        predictions = []
        references = []
        
        for sample in tqdm(self.test_data, desc="BLEU/ROUGE"):
            messages = sample.get("messages", [])
            if len(messages) < 2:
                continue
            
            # Find user message and assistant response
            user_msg = None
            assistant_msg = None
            
            for msg in messages:
                if msg["role"] == "user":
                    user_msg = msg["content"]
                elif msg["role"] == "assistant":
                    assistant_msg = msg["content"]
            
            if not user_msg or not assistant_msg:
                continue
            
            # Generate prediction
            prediction = self.generate_response(user_msg, max_tokens=512)
            
            predictions.append(prediction)
            references.append(assistant_msg)
        
        # Calculate BLEU
        bleu_results = bleu_metric.compute(predictions=predictions, references=[[r] for r in references])
        bleu_score = bleu_results.get("bleu", 0) * 100  # Convert to 0-100 scale
        
        # Calculate ROUGE-L
        rouge_results = rouge_metric.compute(predictions=predictions, references=references, rouge_type="rougeL")
        rouge_l_f1 = rouge_results.get("rougeL_fmeasure", 0) * 100  # Convert to 0-100 scale
        
        return bleu_score, rouge_l_f1
    
    def llm_as_judge(
        self,
        judge_model: str = "gpt-4",
        api_key: Optional[str] = None,
        num_samples: int = 10
    ) -> Tuple[float, str]:
        """
        Use a stronger LLM to judge the model's responses.
        
        Args:
            judge_model: Model to use as judge (gpt-4, claude-3, etc.)
            api_key: API key for the judge model
            num_samples: Number of samples to evaluate
        """
        print(f"Running LLM-as-a-Judge evaluation with {judge_model}...")
        
        import random
        samples = random.sample(self.test_data, min(num_samples, len(self.test_data)))
        
        scores = []
        reasonings = []
        
        for i, sample in enumerate(tqdm(samples, desc="LLM Judge")):
            messages = sample.get("messages", [])
            
            user_msg = None
            reference_answer = None
            
            for msg in messages:
                if msg["role"] == "user":
                    user_msg = msg["content"]
                elif msg["role"] == "assistant":
                    reference_answer = msg["content"]
            
            if not user_msg or not reference_answer:
                continue
            
            # Generate prediction
            prediction = self.generate_response(user_msg)
            
            # Create judge prompt
            judge_prompt = f"""You are evaluating an AI assistant's response.

Question: {user_msg}

Reference Answer: {reference_answer}

AI Assistant's Answer: {prediction}

Rate the AI Assistant's answer on a scale of 1-10 based on:
- Accuracy: Is the information correct?
- Completeness: Does it address all parts of the question?
- Clarity: Is it easy to understand?
- Helpfulness: Would this be useful to the user?

Provide a score (1-10) and brief reasoning.

Format:
Score: [1-10]
Reasoning: [1-2 sentences]"""

            # Call judge model (using OpenAI as example)
            try:
                import openai
                if api_key:
                    openai.api_key = api_key
                
                response = openai.ChatCompletion.create(
                    model=judge_model,
                    messages=[{"role": "user", "content": judge_prompt}],
                    max_tokens=200,
                    temperature=0
                )
                
                judge_response = response.choices[0].message.content
                
                # Parse score
                for line in judge_response.split("\n"):
                    if line.lower().startswith("score:"):
                        score_str = line.split(":")[1].strip()
                        score = int("".join(filter(str.isdigit, score_str)))
                        scores.append(min(10, max(1, score)))  # Clamp to 1-10
                        break
                
                reasonings.append(judge_response)
                
            except Exception as e:
                print(f"Error calling judge model: {e}")
                continue
        
        if scores:
            avg_score = statistics.mean(scores)
            avg_reasoning = "\n\n".join(reasonings[:3])  # Show first 3
            return avg_score * 10, avg_reasoning  # Scale to 0-100
        
        return 0, "No evaluations completed"
    
    def run_full_evaluation(
        self,
        run_perplexity: bool = True,
        run_bleu_rouge: bool = True,
        run_llm_judge: bool = False,
        llm_judge_api_key: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> EvaluationResult:
        """Run complete evaluation suite."""
        import time
        start_time = time.time()
        
        result = EvaluationResult(
            model_path=str(self.model_path),
            test_samples=len(self.test_data)
        )
        
        # Perplexity
        if run_perplexity:
            try:
                result.perplexity = self.calculate_perplexity()
                print(f"✓ Perplexity: {result.perplexity:.2f}")
            except Exception as e:
                print(f"✗ Perplexity calculation failed: {e}")
        
        # BLEU/ROUGE
        if run_bleu_rouge and BLEU_AVAILABLE:
            try:
                result.bleu_score, result.rouge_l_f1 = self.calculate_bleu_rouge()
                print(f"✓ BLEU: {result.bleu_score:.2f}, ROUGE-L: {result.rouge_l_f1:.2f}")
            except Exception as e:
                print(f"✗ BLEU/ROUGE calculation failed: {e}")
        
        # LLM-as-a-Judge
        if run_llm_judge:
            try:
                score, reasoning = self.llm_as_judge(api_key=llm_judge_api_key)
                result.llm_judge_score = score
                result.llm_judge_reasoning = reasoning
                print(f"✓ LLM Judge Score: {result.llm_judge_score:.2f}/100")
            except Exception as e:
                print(f"✗ LLM Judge evaluation failed: {e}")
        
        # Calculate average response length
        response_lengths = []
        for sample in self.test_data[:20]:  # Sample 20
            messages = sample.get("messages", [])
            for msg in messages:
                if msg["role"] == "assistant":
                    response_lengths.append(len(msg["content"]))
        
        if response_lengths:
            result.avg_response_length = statistics.mean(response_lengths)
        
        result.evaluation_time = time.time() - start_time
        
        # Save results
        if output_path:
            self._save_results(result, output_path)
        
        return result
    
    def _save_results(self, result: EvaluationResult, output_path: str):
        """Save evaluation results to JSON."""
        output_file = Path(output_path) / f"eval_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w') as f:
            json.dump(asdict(result), f, indent=2)
        
        print(f"Results saved to: {output_file}")
    
    def generate_human_eval_template(self, output_path: str, num_samples: int = 20):
        """Generate a CSV template for human evaluation."""
        import csv
        import random
        
        samples = random.sample(self.test_data, min(num_samples, len(self.test_data)))
        
        output_file = Path(output_path) / f"human_eval_template_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow([
                "ID", "Question", "Reference Answer", "Model Answer",
                "Accuracy (1-5)", "Completeness (1-5)", "Clarity (1-5)",
                "Overall (1-5)", "Comments"
            ])
            
            for i, sample in enumerate(samples, 1):
                messages = sample.get("messages", [])
                
                user_msg = ""
                ref_answer = ""
                
                for msg in messages:
                    if msg["role"] == "user":
                        user_msg = msg["content"]
                    elif msg["role"] == "assistant":
                        ref_answer = msg["content"]
                
                model_answer = self.generate_response(user_msg) if user_msg else ""
                
                writer.writerow([
                    i,
                    user_msg.replace("\n", " "),
                    ref_answer.replace("\n", " "),
                    model_answer.replace("\n", " "),
                    "", "", "", "", ""  # Empty columns for human ratings
                ])
        
        print(f"Human evaluation template saved to: {output_file}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate fine-tuned LLM models')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to the fine-tuned model')
    parser.add_argument('--test_data', type=str, required=True,
                        help='Path to test dataset (JSONL)')
    parser.add_argument('--max_samples', type=int, default=None,
                        help='Maximum number of samples to evaluate')
    parser.add_argument('--output_dir', type=str, default='./evaluations',
                        help='Directory to save evaluation results')
    parser.add_argument('--no_perplexity', action='store_true',
                        help='Skip perplexity calculation')
    parser.add_argument('--no_bleu_rouge', action='store_true',
                        help='Skip BLEU/ROUGE calculation')
    parser.add_argument('--llm_judge', action='store_true',
                        help='Enable LLM-as-a-Judge evaluation')
    parser.add_argument('--judge_api_key', type=str, default=None,
                        help='API key for LLM judge (OpenAI)')
    parser.add_argument('--judge_model', type=str, default='gpt-4',
                        help='Model to use as judge')
    parser.add_argument('--human_eval', action='store_true',
                        help='Generate human evaluation template')
    parser.add_argument('--human_eval_samples', type=int, default=20,
                        help='Number of samples for human eval template')
    
    args = parser.parse_args()
    
    # Initialize evaluator
    evaluator = ModelEvaluator(
        model_path=args.model_path,
        test_data_path=args.test_data,
        max_samples=args.max_samples
    )
    
    # Run evaluation
    results = evaluator.run_full_evaluation(
        run_perplexity=not args.no_perplexity,
        run_bleu_rouge=not args.no_bleu_rouge,
        run_llm_judge=args.llm_judge,
        llm_judge_api_key=args.judge_api_key,
        output_path=args.output_dir
    )
    
    # Generate human eval template
    if args.human_eval:
        evaluator.generate_human_eval_template(
            args.output_dir,
            num_samples=args.human_eval_samples
        )
    
    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Model: {results.model_path}")
    print(f"Test Samples: {results.test_samples}")
    print(f"Perplexity: {results.perplexity:.2f}" if results.perplexity else "Perplexity: N/A")
    print(f"BLEU Score: {results.bleu_score:.2f}" if results.bleu_score else "BLEU Score: N/A")
    print(f"ROUGE-L F1: {results.rouge_l_f1:.2f}" if results.rouge_l_f1 else "ROUGE-L F1: N/A")
    print(f"LLM Judge: {results.llm_judge_score:.2f}/100" if results.llm_judge_score else "LLM Judge: N/A")
    print(f"Time: {results.evaluation_time:.1f}s")
    print("=" * 60)


if __name__ == '__main__':
    main()
