"""
Model Comparison Tool

Compare outputs from multiple models or fine-tuned versions side-by-side.
Generates comparison reports with metrics and visualizations.

Usage:
    python compare_models.py --models model_v1 model_v2 --prompts test_prompts.jsonl
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, asdict, field
import statistics
import time

from tqdm import tqdm


@dataclass
class ModelOutput:
    """Store output from a single model."""
    model_id: str
    prompt: str
    response: str
    latency_ms: float
    tokens_generated: Optional[int] = None
    error: Optional[str] = None


@dataclass
class ComparisonResult:
    """Store comparison results for a single prompt."""
    prompt_id: str
    prompt: str
    outputs: List[ModelOutput] = field(default_factory=list)
    winner: Optional[str] = None
    scores: Dict[str, float] = field(default_factory=dict)
    notes: str = ""


@dataclass
class ComparisonReport:
    """Store full comparison report."""
    timestamp: str
    models_compared: List[str]
    total_prompts: int
    results: List[ComparisonResult] = field(default_factory=list)
    aggregate_stats: Dict[str, Any] = field(default_factory=dict)


class ModelComparator:
    """Compare multiple models on the same prompts."""
    
    def __init__(
        self,
        model_paths: List[str],
        model_names: Optional[List[str]] = None,
        api_endpoints: Optional[List[str]] = None,
        max_tokens: int = 512,
        temperature: float = 0.7
    ):
        """
        Initialize model comparator.
        
        Args:
            model_paths: List of paths to models
            model_names: Optional display names for models
            api_endpoints: Optional API endpoints for each model
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature
        """
        self.model_paths = model_paths
        self.model_names = model_names or [f"model_{i}" for i in range(len(model_paths))]
        self.api_endpoints = api_endpoints or [None] * len(model_paths)
        self.max_tokens = max_tokens
        self.temperature = temperature
        
        # Load all models
        self.models = []
        self.tokenizers = []
        
        print(f"Loading {len(model_paths)} models...")
        for i, (path, endpoint) in enumerate(zip(model_paths, self.api_endpoints)):
            if endpoint:
                print(f"  [{i+1}] {self.model_names[i]}: API @ {endpoint}")
                self.models.append(None)  # API mode
                self.tokenizers.append(None)
            else:
                print(f"  [{i+1}] {self.model_names[i]}: {path}")
                model, tokenizer = self._load_model(path)
                self.models.append(model)
                self.tokenizers.append(tokenizer)
        
        print("All models loaded.\n")
    
    def _load_model(self, model_path: str):
        """Load a single model."""
        try:
            from unsloth import FastLanguageModel
            import torch
            
            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=model_path,
                max_seq_length=2048,
            )
            FastLanguageModel.for_inference(model)
            
            if torch.cuda.is_available():
                model.to("cuda")
            
            return model, tokenizer
            
        except Exception as e:
            print(f"    Warning: Unsloth load failed, trying transformers...")
            
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            
            tokenizer = AutoTokenizer.from_pretrained(model_path)
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None
            )
            
            if torch.cuda.is_available():
                model.to("cuda")
            
            return model, tokenizer
    
    def generate(self, model_idx: int, prompt: str, system_prompt: Optional[str] = None) -> ModelOutput:
        """Generate response from a specific model."""
        import torch
        
        start_time = time.time()
        
        try:
            messages = [{"role": "user", "content": prompt}]
            if system_prompt:
                messages.insert(0, {"role": "system", "content": system_prompt})
            
            # API mode
            if self.api_endpoints[model_idx]:
                return self._generate_api(model_idx, messages, start_time)
            
            # Local mode
            model = self.models[model_idx]
            tokenizer = self.tokenizers[model_idx]
            
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )
            
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            response = tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            if "<|assistant|>" in response:
                response = response.split("<|assistant|>")[-1].strip()
            
            latency = (time.time() - start_time) * 1000
            tokens = len(tokenizer.encode(response))
            
            return ModelOutput(
                model_id=self.model_names[model_idx],
                prompt=prompt,
                response=response,
                latency_ms=latency,
                tokens_generated=tokens
            )
            
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return ModelOutput(
                model_id=self.model_names[model_idx],
                prompt=prompt,
                response="",
                latency_ms=latency,
                error=str(e)
            )
    
    def _generate_api(self, model_idx: int, messages: List[Dict], start_time: float) -> ModelOutput:
        """Generate using API endpoint."""
        import requests
        
        try:
            payload = {
                "prompt": messages,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "stream": False
            }
            
            response = requests.post(
                f"{self.api_endpoints[model_idx]}/generate",
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            
            result = response.json()
            text = result.get('text', 'No response')
            latency = (time.time() - start_time) * 1000
            
            return ModelOutput(
                model_id=self.model_names[model_idx],
                prompt=messages[-1]['content'],
                response=text,
                latency_ms=latency,
                tokens_generated=len(text.split()) * 1.3
            )
            
        except Exception as e:
            latency = (time.time() - start_time) * 1000
            return ModelOutput(
                model_id=self.model_names[model_idx],
                prompt=messages[-1]['content'],
                response="",
                latency_ms=latency,
                error=str(e)
            )
    
    def compare(
        self,
        prompts: List[Dict[str, Any]],
        output_path: Optional[str] = None,
        auto_score: bool = True
    ) -> ComparisonReport:
        """
        Compare all models on all prompts.
        
        Args:
            prompts: List of prompt dictionaries
            output_path: Path to save report
            auto_score: Enable automatic scoring based on response quality
            
        Returns:
            Comparison report
        """
        report = ComparisonReport(
            timestamp=datetime.now().isoformat(),
            models_compared=self.model_names.copy(),
            total_prompts=len(prompts)
        )
        
        print(f"Comparing {len(self.model_paths)} models on {len(prompts)} prompts...\n")
        
        for prompt_data in tqdm(prompts, desc="Comparing"):
            prompt_id = prompt_data.get('id', str(len(report.results)))
            prompt_text = prompt_data.get('prompt', prompt_data.get('instruction', ''))
            system_prompt = prompt_data.get('system_prompt')
            
            result = ComparisonResult(
                prompt_id=prompt_id,
                prompt=prompt_text
            )
            
            # Generate from all models
            for i in range(len(self.model_paths)):
                output = self.generate(i, prompt_text, system_prompt)
                result.outputs.append(output)
            
            # Auto-score if enabled
            if auto_score:
                result.scores = self._auto_score(result.outputs)
                if result.scores:
                    winner_id = max(result.scores, key=result.scores.get)
                    result.winner = winner_id
            
            report.results.append(result)
        
        # Calculate aggregate statistics
        report.aggregate_stats = self._calculate_stats(report)
        
        # Save report
        if output_path:
            self._save_report(report, output_path)
        
        # Print summary
        self._print_summary(report)
        
        return report
    
    def _auto_score(self, outputs: List[ModelOutput]) -> Dict[str, float]:
        """
        Automatically score outputs based on heuristics.
        
        Scoring criteria:
        - Response length (not too short, not too long)
        - No errors
        - Contains key information markers
        """
        scores = {}
        
        for output in outputs:
            if output.error:
                scores[output.model_id] = 0.0
                continue
            
            score = 50.0  # Base score
            
            # Length scoring (prefer 100-500 characters)
            length = len(output.response)
            if 100 <= length <= 500:
                score += 20
            elif 50 <= length <= 1000:
                score += 10
            
            # Sentence count scoring (prefer 2-10 sentences)
            sentences = output.response.count('.') + output.response.count('!') + output.response.count('?')
            if 2 <= sentences <= 10:
                score += 15
            
            # Code block bonus
            if '```' in output.response:
                score += 10
            
            # List bonus
            if output.response.count('\n-') >= 2 or output.response.count('\n*') >= 2:
                score += 5
            
            # Latency penalty (for very slow responses)
            if output.latency_ms > 5000:
                score -= 10
            
            scores[output.model_id] = min(100, max(0, score))
        
        return scores
    
    def _calculate_stats(self, report: ComparisonReport) -> Dict[str, Any]:
        """Calculate aggregate statistics."""
        stats = {
            'by_model': {},
            'winners': {},
            'avg_latency_by_model': {},
            'avg_tokens_by_model': {}
        }
        
        # Count winners
        for result in report.results:
            if result.winner:
                stats['winners'][result.winner] = stats['winners'].get(result.winner, 0) + 1
        
        # Calculate per-model stats
        for model_name in self.model_names:
            latencies = []
            tokens = []
            scores = []
            
            for result in report.results:
                for output in result.outputs:
                    if output.model_id == model_name:
                        if not output.error:
                            latencies.append(output.latency_ms)
                            if output.tokens_generated:
                                tokens.append(output.tokens_generated)
                        if model_name in result.scores:
                            scores.append(result.scores[model_name])
            
            stats['by_model'][model_name] = {
                'win_count': stats['winners'].get(model_name, 0),
                'win_rate': stats['winners'].get(model_name, 0) / len(report.results) * 100 if report.results else 0,
                'avg_score': statistics.mean(scores) if scores else 0,
            }
            
            if latencies:
                stats['avg_latency_by_model'][model_name] = statistics.mean(latencies)
            if tokens:
                stats['avg_tokens_by_model'][model_name] = statistics.mean(tokens)
        
        return stats
    
    def _save_report(self, report: ComparisonReport, output_path: str):
        """Save comparison report."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON
        json_path = path.with_suffix('.json') if path.suffix not in ['.json', '.jsonl'] else path
        
        report_dict = asdict(report)
        
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(report_dict, f, indent=2, ensure_ascii=False)
        
        # Save as markdown report
        md_path = path.with_suffix('.md') if path.suffix not in ['.json', '.jsonl', '.md'] else path
        self._save_markdown_report(report, md_path)
        
        print(f"\nReports saved to:")
        print(f"  - {json_path}")
        print(f"  - {md_path}")
    
    def _save_markdown_report(self, report: ComparisonReport, output_path: str):
        """Save markdown comparison report."""
        lines = [
            "# Model Comparison Report",
            "",
            f"**Generated:** {report.timestamp}",
            f"**Models Compared:** {', '.join(report.models_compared)}",
            f"**Total Prompts:** {report.total_prompts}",
            "",
            "## Summary",
            "",
            "### Win Rates",
            "",
        ]
        
        # Win rate table
        lines.append("| Model | Wins | Win Rate | Avg Score |")
        lines.append("|-------|------|----------|-----------|")
        
        for model_name in report.models_compared:
            model_stats = report.aggregate_stats['by_model'].get(model_name, {})
            win_count = model_stats.get('win_count', 0)
            win_rate = model_stats.get('win_rate', 0)
            avg_score = model_stats.get('avg_score', 0)
            lines.append(f"| {model_name} | {win_count} | {win_rate:.1f}% | {avg_score:.1f} |")
        
        lines.extend([
            "",
            "### Latency Comparison",
            "",
            "| Model | Avg Latency (ms) |",
            "|-------|------------------|"
        ])
        
        for model_name in report.models_compared:
            latency = report.aggregate_stats['avg_latency_by_model'].get(model_name, 0)
            lines.append(f"| {model_name} | {latency:.0f} |")
        
        lines.extend([
            "",
            "## Detailed Results",
            ""
        ])
        
        # Sample comparisons (first 10)
        for i, result in enumerate(report.results[:10], 1):
            lines.append(f"### Prompt {i}: {result.prompt_id}")
            lines.append("")
            lines.append(f"**Prompt:** {result.prompt[:200]}..." if len(result.prompt) > 200 else f"**Prompt:** {result.prompt}")
            lines.append("")
            
            for output in result.outputs:
                status = "🏆" if output.model_id == result.winner else ""
                lines.append(f"#### {status} {output.model_id}")
                lines.append("")
                if output.error:
                    lines.append(f"⚠️ Error: {output.error}")
                else:
                    lines.append(f"```")
                    lines.append(output.response[:500] + "..." if len(output.response) > 500 else output.response)
                    lines.append(f"```")
                lines.append(f"*Latency: {output.latency_ms:.0f}ms*")
                lines.append("")
            
            lines.append("---")
            lines.append("")
        
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(lines))
    
    def _print_summary(self, report: ComparisonReport):
        """Print summary to console."""
        print("\n" + "=" * 60)
        print("COMPARISON SUMMARY")
        print("=" * 60)
        
        print("\n🏆 Win Rates:")
        for model_name in report.models_compared:
            model_stats = report.aggregate_stats['by_model'].get(model_name, {})
            win_rate = model_stats.get('win_rate', 0)
            print(f"  {model_name}: {win_rate:.1f}%")
        
        print("\n⚡ Average Latency:")
        for model_name in report.models_compared:
            latency = report.aggregate_stats['avg_latency_by_model'].get(model_name, 0)
            print(f"  {model_name}: {latency:.0f}ms")
        
        print("\n📊 Average Auto-Score:")
        for model_name in report.models_compared:
            model_stats = report.aggregate_stats['by_model'].get(model_name, {})
            avg_score = model_stats.get('avg_score', 0)
            print(f"  {model_name}: {avg_score:.1f}/100")
        
        print("=" * 60)


def load_prompts(input_path: str) -> List[Dict[str, Any]]:
    """Load prompts from file."""
    path = Path(input_path)
    prompts = []
    
    if path.suffix == '.jsonl':
        with open(path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if line.strip():
                    data = json.loads(line)
                    prompts.append({
                        'id': data.get('id', str(i)),
                        'prompt': data.get('prompt', data.get('instruction', '')),
                        'system_prompt': data.get('system_prompt')
                    })
    
    elif path.suffix == '.json':
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                for i, item in enumerate(data):
                    prompts.append({
                        'id': item.get('id', str(i)),
                        'prompt': item.get('prompt', item.get('instruction', '')),
                        'system_prompt': item.get('system_prompt')
                    })
    
    elif path.suffix == '.csv':
        import csv
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                prompts.append({
                    'id': row.get('id', str(i)),
                    'prompt': row.get('prompt', row.get('question', '')),
                    'system_prompt': row.get('system_prompt')
                })
    
    else:
        with open(path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if line.strip():
                    prompts.append({
                        'id': str(i),
                        'prompt': line.strip()
                    })
    
    return prompts


def main():
    parser = argparse.ArgumentParser(description='Compare Multiple LLM Models')
    parser.add_argument('--models', '-m', type=str, nargs='+', required=True,
                        help='Paths to models to compare')
    parser.add_argument('--names', '-n', type=str, nargs='+', default=None,
                        help='Display names for models')
    parser.add_argument('--api_endpoints', '-a', type=str, nargs='+', default=None,
                        help='API endpoints for models (optional)')
    parser.add_argument('--prompts', '-p', type=str, required=True,
                        help='File with test prompts')
    parser.add_argument('--output', '-o', type=str, required=True,
                        help='Output path for comparison report')
    parser.add_argument('--max_tokens', type=int, default=512,
                        help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=0.7,
                        help='Sampling temperature')
    parser.add_argument('--no_auto_score', action='store_true',
                        help='Disable automatic scoring')
    
    args = parser.parse_args()
    
    # Load prompts
    prompts = load_prompts(args.prompts)
    print(f"Loaded {len(prompts)} prompts from {args.prompts}\n")
    
    # Initialize comparator
    comparator = ModelComparator(
        model_paths=args.models,
        model_names=args.names,
        api_endpoints=args.api_endpoints,
        max_tokens=args.max_tokens,
        temperature=args.temperature
    )
    
    # Run comparison
    comparator.compare(
        prompts=prompts,
        output_path=args.output,
        auto_score=not args.no_auto_score
    )


if __name__ == '__main__':
    main()
