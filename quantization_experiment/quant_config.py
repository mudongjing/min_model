from pathlib import Path

# 项目根目录
ROOT = Path(__file__).resolve().parent.parent

# 测试集
TEST_DATA = ROOT / "data" / "sft_extract" / "extract_company_test.jsonl"

# llama.cpp server
SERVER_BIN = ROOT.parent / "llama.cpp" / "build" / "bin" / "llama-server"

# 三个 GGUF 模型
MODELS = {
    "fp16": ROOT / "outputs" / "Qwen" / "qwen-rank32-f16.gguf",
    "q8_0": ROOT / "outputs" / "Qwen" / "qwen-rank32-q8_0.gguf",
    "q4_k_m": ROOT / "outputs" / "Qwen" / "qwen-rank32-q4_k_m.gguf",
}

# 推理配置
HOST = "127.0.0.1"
PORT = 8080
CONTEXT_SIZE = 4096
GPU_LAYERS = 99

MAX_TOKENS = 128
TEMPERATURE = 0.0
SEED = 42

# 评估字段
FIELDS = [
    "company",
    "year",
    "country",
    "location",
]

# 输出目录
RESULT_DIR = Path(__file__).resolve().parent / "results"
LOG_DIR = Path(__file__).resolve().parent / "logs"

# Server 启动等待时间
SERVER_TIMEOUT = 120
