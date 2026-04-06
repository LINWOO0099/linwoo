"""
Batch Inference Script

Process multiple prompts through your fine-tuned model efficiently.
Supports JSON, JSONL, CSV, and TXT input formats.

Usage:
    python batch_inference.py --model models/custom_model --input prompts.jsonl --output results.json
"""

import os
import json
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
import time

from tqdm import tqdm


@dataclass
class InferenceResult:
    """Store inference result for a single prompt."""
    id: str
    prompt: str
    response: str
    latency_ms: float
    tokens_generated: Optional[int] = None
    error: Optional[str] = None
    timestamp: str = ""
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


class BatchInference:
    """Run batch inference on multiple prompts."""
    
    def __init__(
        self,
        model_path: str,
        api_endpoint: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        batch_size: int = 1,
        use_gpu: bool = True
    ):
        """
        Initialize batch inference.
        
        Args:
            model_path: Path to fine-tuned model
            api_endpoint: Optional API endpoint (vLLM, etc.)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling
            batch_size: Batch size for inference
            use_gpu: Use GPU for inference
        """
        self.model_path = model_path
        self.api_endpoint = api_endpoint
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.batch_size = batch_size
        
        # Load model or set up API connection
        if api_endpoint:
            print(f"Connecting to API endpoint: {api_endpoint}")
            self.mode = "api"
            self.model = None
            self.tokenizer = None
        else:
            print(f"Loading model from: {model_path}")
            self.mode = "local"
            self._load_model(use_gpu)
    
    def _load_model(self, use_gpu: bool):
        """Load the model and tokenizer."""
        try:
            from unsloth import FastLanguageModel
            
            self.model, self.tokenizer = FastLanguageModel.from_pretrained(
                model_name=self.model_path,
                max_seq_length=2048,
            )
            FastLanguageModel.for_inference(self.model)
            
            import torch
            self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
            if self.device == "cuda":
                self.model.to(self.device)
            
            print(f"Model loaded successfully on {self.device}")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Falling back to transformers...")
            
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.float16 if use_gpu else torch.float32,
                device_map="auto" if use_gpu else None
            )
            
            self.device = "cuda" if use_gpu and torch.cuda.is_available() else "cpu"
            if use_gpu and self.device == "cuda":
                self.model.to(self.device)
    
    def generate(self, prompt: str, system_prompt: Optional[str] = None) -> str:
        """Generate response for a single prompt."""
        messages = [{"role": "user", "content": prompt}]
        
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
        
        if self.mode == "api":
            return self._generate_api(messages)
        else:
            return self._generate_local(messages)
    
    def _generate_api(self, messages: List[Dict]) -> str:
        """Generate using API endpoint."""
        import requests
        
        payload = {
            "prompt": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
            "stream": False
        }
        
        try:
            response = requests.post(
                f"{self.api_endpoint}/generate",
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            return response.json().get('text', 'No response')
        except Exception as e:
            raise Exception(f"API error: {e}")
    
    def _generate_local(self, messages: List[Dict]) -> str:
        """Generate using local model."""
        import torch
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract assistant response
        if "<|assistant|>" in response:
            response = response.split("<|assistant|>")[-1].strip()
        
        return response
    
    def load_prompts(self, input_path: str) -> List[Dict[str, Any]]:
        """Load prompts from file."""
        path = Path(input_path)
        suffix = path.suffix.lower()
        
        prompts = []
        
        if suffix == '.jsonl':
            with open(path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if line.strip():
                        data = json.loads(line)
                        prompts.append({
                            'id': data.get('id', str(i)),
                            'prompt': data.get('prompt', data.get('instruction', '')),
                            'system_prompt': data.get('system_prompt', None)
                        })
        
        elif suffix == '.json':
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                if isinstance(data, list):
                    for i, item in enumerate(data):
                        prompts.append({
                            'id': item.get('id', str(i)),
                            'prompt': item.get('prompt', item.get('instruction', '')),
                            'system_prompt': item.get('system_prompt', None)
                        })
                else:
                    # Single object with prompts array
                    for i, item in enumerate(data.get('prompts', [])):
                        prompts.append({
                            'id': item.get('id', str(i)),
                            'prompt': item.get('prompt', ''),
                            'system_prompt': item.get('system_prompt', None)
                        })
        
        elif suffix == '.csv':
            with open(path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for i, row in enumerate(reader):
                    prompts.append({
                        'id': row.get('id', str(i)),
                        'prompt': row.get('prompt', row.get('question', row.get('input', ''))),
                        'system_prompt': row.get('system_prompt', None)
                    })
        
        elif suffix == '.txt':
            with open(path, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f):
                    if line.strip():
                        prompts.append({
                            'id': str(i),
                            'prompt': line.strip(),
                            'system_prompt': None
                        })
        
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
        
        return prompts
    
    def run(
        self,
        prompts: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        save_interval: int = 10,
        max_workers: int = 1
    ) -> List[InferenceResult]:
        """
        Run batch inference.
        
        Args:
            prompts: List of prompt dictionaries
            output_path: Path to save results
            save_interval: Save results every N prompts
            max_workers: Number of parallel workers (for API mode)
            
        Returns:
            List of inference results
        """
        results = []
        start_time = time.time()
        
        print(f"Processing {len(prompts)} prompts...")
        
        if self.mode == "api" and max_workers > 1:
            # Parallel processing for API mode
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        self._process_single,
                        p['id'],
                        p['prompt'],
                        p.get('system_prompt')
                    ): p
                    for p in prompts
                }
                
                for future in tqdm(as_completed(futures), total=len(prompts)):
                    result = future.result()
                    results.append(result)
                    
                    if output_path and len(results) % save_interval == 0:
                        self._save_results(results, output_path)
        else:
            # Sequential processing
            for prompt_data in tqdm(prompts):
                result = self._process_single(
                    prompt_data['id'],
                    prompt_data['prompt'],
                    prompt_data.get('system_prompt')
                )
                results.append(result)
                
                if output_path and len(results) % save_interval == 0:
                    self._save_results(results, output_path)
        
        # Save final results
        if output_path:
            self._save_results(results, output_path)
        
        total_time = time.time() - start_time
        avg_latency = sum(r.latency_ms for r in results) / len(results) if results else 0
        
        print(f"\n{'='*60}")
        print(f"Batch Inference Complete")
        print(f"{'='*60}")
        print(f"Total prompts: {len(prompts)}")
        print(f"Total time: {total_time:.1f}s")
        print(f"Average latency: {avg_latency:.0f}ms")
        print(f"Throughput: {len(prompts)/total_time:.1f} prompts/sec")
        
        if output_path:
            print(f"Results saved to: {output_path}")
        
        return results
    
    def _process_single(self, id: str, prompt: str, system_prompt: Optional[str]) -> InferenceResult:
        """Process a single prompt."""
        start = time.time()
        
        try:
            response = self.generate(prompt, system_prompt)
            latency = (time.time() - start) * 1000
            
            # Estimate tokens
            if self.tokenizer:
                tokens = len(self.tokenizer.encode(response))
            else:
                tokens = len(response.split()) * 1.3  # Rough estimate
            
            return InferenceResult(
                id=id,
                prompt=prompt,
                response=response,
                latency_ms=latency,
                tokens_generated=int(tokens)
            )
            
        except Exception as e:
            latency = (time.time() - start) * 1000
            return InferenceResult(
                id=id,
                prompt=prompt,
                response="",
                latency_ms=latency,
                error=str(e)
            )
    
    def _save_results(self, results: List[InferenceResult], output_path: str):
        """Save results to file."""
        path = Path(output_path)
        suffix = path.suffix.lower()
        
        # Ensure directory exists
        path.parent.mkdir(parents=True, exist_ok=True)
        
        if suffix == '.jsonl':
            with open(path, 'w', encoding='utf-8') as f:
                for result in results:
                    f.write(json.dumps(asdict(result)) + '\n')
        
        elif suffix == '.json':
            with open(path, 'w', encoding='utf-8') as f:
                json.dump([asdict(r) for r in results], f, indent=2, ensure_ascii=False)
        
        elif suffix == '.csv':
            with open(path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=asdict(results[0]).keys())
                writer.writeheader()
                for result in results:
                    writer.writerow(asdict(result))
        
        else:
            # Default to JSONL
            with open(path.with_suffix('.jsonl'), 'w', encoding='utf-8') as f:
                for result in results:
                    f.write(json.dumps(asdict(result)) + '\n')


def main():
    parser = argparse.ArgumentParser(description='Batch Inference for LLMs')
    parser.add_argument('--model', '-m', type=str, required=True,
                        help='Path to fine-tuned model')
    parser.add_argument('--input', '-i', type=str, required=True,
                        help='Input file with prompts (JSONL, JSON, CSV, TXT)')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output file for results')
    parser.add_argument('--api_endpoint', type=str, default=None,
                        help='API endpoint (optional, uses local model if not set)')
    parser.add_argument('--max_tokens', type=int, default=512,
                        help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.7,
                        help='Sampling temperature')
    parser.add_argument('--top_p', type=float, default=0.9,
                        help='Top-p sampling')
    parser.add_argument('--batch_size', type=int, default=1,
                        help='Batch size')
    parser.add_argument('--workers', type=int, default=1,
                        help='Number of parallel workers (API mode only)')
    parser.add_argument('--save_interval', type=int, default=10,
                        help='Save results every N prompts')
    parser.add_argument('--system_prompt', type=str, default=None,
                        help='Default system prompt for all queries')
    
    args = parser.parse_args()
    
    # Initialize batch inference
    inference = BatchInference(
        model_path=args.model,
        api_endpoint=args.api_endpoint,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        batch_size=args.batch_size
    )
    
    # Load prompts
    prompts = inference.load_prompts(args.input)
    
    # Add default system prompt if provided
    if args.system_prompt:
        for p in prompts:
            if not p.get('system_prompt'):
                p['system_prompt'] = args.system_prompt
    
    # Run inference
    inference.run(
        prompts=prompts,
        output_path=args.output,
        save_interval=args.save_interval,
        max_workers=args.workers
    )


if __name__ == '__main__':
    main()
