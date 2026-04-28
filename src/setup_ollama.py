import subprocess
import sys
import os
from dotenv import load_dotenv

load_dotenv()

llm_model = os.getenv("OLLAMA_LLM_MODEL", "llama3.2")
embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")

models = [llm_model, embed_model]

# Check if ollama is installed first
try:
    subprocess.run(["ollama", "--version"], check=True, capture_output=True)
except FileNotFoundError:
    print("❌ Ollama is not installed or not in PATH.")
    print("👉 Download it from: https://ollama.com/download")
    sys.exit(1)

for model in models:
    print(f"Pulling {model}...")
    result = subprocess.run(["ollama", "pull", model])
    if result.returncode != 0:
        print(f"❌ Failed to pull {model}")
        sys.exit(1)
    print(f"✅ {model} pulled successfully!")

print("\n🚀 All models ready!")