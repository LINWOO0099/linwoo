# Custom LLM Assistant

A complete stack for building your own ChatGPT-like AI assistant using open-source technology. This project implements **Path 2: The Practical Approach** - fine-tuning existing models for your specific needs.

## 📋 Overview

| Component | Technology |
|-----------|------------|
| **Base Model** | Llama-3-8B, Mistral-7B, or Phi-3 Mini |
| **Fine-Tuning** | Unsloth (2x faster, 60% less memory) |
| **RAG Pipeline** | LangChain + ChromaDB |
| **Deployment** | vLLM / Ollama |
| **UI** | Streamlit |

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or navigate to the project directory
cd custom-llm-assistant

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Prepare Your Dataset

```bash
# Validate your dataset
python utils/prepare_dataset.py --action validate --input data/sample_data.jsonl

# View dataset statistics
python utils/prepare_dataset.py --action stats --input data/sample_data.jsonl

# Split into train/val (80/20)
python utils/prepare_dataset.py --action split --input data/sample_data.jsonl
```

### 3. Fine-Tune the Model

```bash
# Basic training (uses default settings)
python train.py --data_path data/sample_data.jsonl --output_dir models/my_model

# Advanced training with custom parameters
python train.py \
    --data_path data/my_custom_data.jsonl \
    --output_dir models/my_model \
    --model_name llama-3-8b \
    --max_steps 1000 \
    --learning_rate 1e-4 \
    --batch_size 4
```

### 4. Deploy the Model

```bash
# Using vLLM (recommended for production)
python -m vllm.entrypoints.api_server --model ./models/my_model --port 8000

# Using Ollama (simpler, for local development)
ollama serve
```

### 5. Launch the Chat Interface

```bash
# Start the Streamlit app
streamlit run app.py
```

The UI will open at `http://localhost:8501`

## 📁 Project Structure

```
custom-llm-assistant/
├── app.py                      # Streamlit chat interface
├── train.py                    # Fine-tuning script
├── evaluate.py                 # Model evaluation script
├── batch_inference.py          # Batch inference processor
├── compare_models.py           # Model comparison tool
├── requirements.txt            # Python dependencies
├── .env.example               # Environment configuration template
├── Dockerfile                 # Docker image for full stack
├── Dockerfile.ui              # Docker image for UI only
├── docker-compose.yml         # Docker orchestration
├── data/
│   └── sample_data.jsonl      # Sample training dataset
├── models/                    # Trained models (created after training)
├── docs/                      # Additional documentation
├── utils/
│   ├── prepare_dataset.py     # Dataset preparation utilities
│   ├── rag_pipeline.py        # Basic RAG implementation
│   └── rag_pipeline_advanced.py  # Advanced RAG with hybrid search
└── vectorstore/               # ChromaDB vectorstore (created when using RAG)
```

## 📚 Detailed Usage

### Dataset Format

The training data should be in JSONL format with the following structure:

```json
{"messages": [{"role": "system", "content": "You are a helpful assistant."}, {"role": "user", "content": "Hello!"}, {"role": "assistant", "content": "Hi there!"}]}
{"messages": [{"role": "user", "content": "What is Python?"}, {"role": "assistant", "content": "Python is a programming language..."}]}
```

### RAG Pipeline

Add your own documents for Retrieval-Augmented Generation:

```bash
# Ingest documents
python utils/rag_pipeline.py --action ingest --path ./docs

# Query with RAG
python utils/rag_pipeline.py --action query --query "What is the deployment process?"
```

### Advanced RAG Features

The advanced RAG pipeline includes hybrid search, query expansion, and re-ranking:

```bash
# Ingest with enhanced metadata
python utils/rag_pipeline_advanced.py --action ingest --path ./docs

# Query with hybrid search and re-ranking
python utils/rag_pipeline_advanced.py --action query \
    --query "How do I deploy the model?" \
    --top-k 5 \
    --no-rerank  # Disable re-ranking if needed
```

**Features:**
- **Hybrid Search**: Combines dense retrieval with MMR for diversity
- **Query Expansion**: Automatically generates query variants
- **Re-ranking**: Uses cross-encoder to re-rank results
- **Keyword Extraction**: Boosts important terms

### Model Evaluation

Evaluate your fine-tuned model before deploying:

```bash
# Full evaluation suite
python evaluate.py \
    --model_path models/custom_model \
    --test_data data/test.jsonl \
    --output_dir ./evaluations \
    --llm_judge  # Enable LLM-as-a-Judge (requires OpenAI API)

# Generate human evaluation template
python evaluate.py \
    --model_path models/custom_model \
    --test_data data/test.jsonl \
    --human_eval \
    --human_eval_samples 20
```

**Metrics:**
- Perplexity
- BLEU Score
- ROUGE-L F1
- LLM-as-a-Judge (optional)
- Human evaluation template (CSV)

### Batch Inference

Process multiple prompts efficiently:

```bash
# Batch inference with local model
python batch_inference.py \
    --model models/custom_model \
    --input prompts.jsonl \
    --output results.jsonl \
    --max_tokens 512 \
    --temperature 0.7

# Batch inference using API endpoint
python batch_inference.py \
    --model models/custom_model \
    --input prompts.json \
    --output results.json \
    --api_endpoint http://localhost:8000 \
    --workers 4  # Parallel workers
```

**Supported input formats:** JSONL, JSON, CSV, TXT

### Model Comparison

Compare multiple models side-by-side:

```bash
# Compare two fine-tuned models
python compare_models.py \
    --models models/model_v1 models/model_v2 \
    --names "Base Model" "Fine-tuned v2" \
    --prompts test_prompts.jsonl \
    --output comparison_report

# Compare local model with API endpoint
python compare_models.py \
    --models models/custom_model \
    --api_endpoints http://localhost:8000 \
    --names "Local" "API" \
    --prompts test.jsonl \
    --output comparison
```

**Output:** JSON report + Markdown report with win rates, latency comparison, and side-by-side outputs

### Configuration

Copy `.env.example` to `.env` and customize:

```bash
cp .env.example .env
```

Key settings:
- `BASE_MODEL`: Model to fine-tune
- `HF_TOKEN`: Hugging Face access token
- `INFERENCE_SERVER_URL`: Your model API endpoint
- `VECTORSTORE_PATH`: Path for RAG vector database

## 🐳 Docker Deployment

### Quick Start with Docker

```bash
# Build the image
docker build -t custom-llm .

# Run training
docker compose --profile train up training

# Run full stack (inference + UI)
docker compose --profile serve up
```

### Docker Compose Profiles

| Profile | Services | Description |
|---------|----------|-------------|
| `train` | training | One-time model fine-tuning |
| `serve` | inference, ui | Model server + Streamlit UI |
| `rag` | rag-ingest | Document ingestion for RAG |
| `full` | all | Complete stack |

### Manual Docker Commands

```bash
# Run inference server only
docker run --gpus all -p 8000:8000 -v ./models:/app/models \
    custom-llm python -m vllm.entrypoints.api_server \
    --model /app/models/custom_model --host 0.0.0.0 --port 8000

# Run UI only (connect to existing API)
docker run -p 8501:8501 -e INFERENCE_SERVER_URL=http://host.docker.internal:8000 \
    -f Dockerfile.ui .
```

## 💻 Hardware Requirements

| Model | Minimum VRAM | Recommended VRAM |
|-------|--------------|------------------|
| Phi-3 Mini | 4 GB | 8 GB |
| Llama-3-8B | 8 GB | 16 GB |
| Mistral-7B | 8 GB | 16 GB |
| Llama-3-70B | 80 GB | 120 GB+ |

**Note:** With 4-bit quantization (default), requirements are significantly reduced.

## 🛠️ Troubleshooting

### CUDA Out of Memory

- Reduce `--batch_size` to 1
- Enable 4-bit quantization: `--use_4bit`
- Reduce `--max_seq_length`

### Model Download Fails

- Ensure you have a valid Hugging Face token
- Check your internet connection
- Try: `huggingface-cli login`

### RAG Pipeline Errors

- Install additional dependencies: `pip install pypdf unstructured`
- Ensure documents are in supported formats (PDF, TXT, MD)

## 📈 Next Steps

1. **Improve Your Dataset**: Add more high-quality Q&A pairs specific to your use case
2. **Experiment with Models**: Try different base models for your task
3. **Add More Documents**: Populate the RAG vectorstore with your knowledge base
4. **Deploy to Cloud**: Use RunPod, Lambda Labs, or Hugging Face Spaces for hosting

## 📄 License

This project is provided as-is for educational purposes. Base models have their own licenses (check Meta's Llama 3 license, Mistral AI license, etc.).

## 🤝 Contributing

Feel free to submit issues and enhancement requests!

## 📞 Support

For questions and discussions, please open an issue on the repository.
