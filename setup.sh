#!/bin/bash
set -e

echo "=== Multiverse Mind Map — Setup ==="

# Check Ollama
if ! command -v ollama &> /dev/null; then
    echo "❌ Ollama not found. Install from https://ollama.com"
    exit 1
fi

echo "✅ Ollama found"

# Pull models
echo "📦 Pulling qwen3:8b (this may take a while)..."
ollama pull qwen3:8b

echo "📦 Pulling nomic-embed-text..."
ollama pull nomic-embed-text

# Python venv
echo "🐍 Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install deps
echo "📦 Installing Python dependencies..."
pip install -r requirements.txt

# Create ChromaDB dir
mkdir -p chroma_db

echo ""
echo "✅ Setup complete!"
echo ""
echo "Run the CLI:  python main.py"
echo "Run the UI:   python -m streamlit run app.py"
echo "Run evals:    python extraction/evals/run_evals.py --suite all --judge rubric"
echo "Validate:     python scripts/validate_corpus.py"
echo "Launch set:   python scripts/run_launch_set.py --dry-run"
echo "Build index:  python scripts/build_index.py"

chmod +x setup.sh   