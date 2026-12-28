import json
import re
import subprocess
import time

import requests

from .quant_config import (
    CONTEXT_SIZE,
    FIELDS,
    GPU_LAYERS,
    HOST,
    LOG_DIR,
    MAX_TOKENS,
    MODELS,
    PORT,
    RESULT_DIR,
    SEED,
    SERVER_BIN,
    SERVER_TIMEOUT,
    TEMPERATURE,
    TEST_DATA,
)

# 本地 llama-server 走 127.0.0.1，需绕过环境代理（http_proxy 会拦截 localhost）
session = requests.Session()
session.trust_env = False

# ==================================================
# 1. 数据读取
# ==================================================


def load_dataset(path):
    samples = []

    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue

            sample = json.loads(line)

            # output 是 JSON 字符串
            expected = json.loads(sample["output"])

            if not isinstance(expected, dict):
                raise ValueError(f"Invalid output at line {line_no}")

            samples.append(
                {
                    "instruction": sample["instruction"],
                    "input": sample["input"],
                    "expected": expected,
                }
            )

    return samples


def build_prompt(sample):
    return sample["instruction"].strip() + "\n\n" + sample["input"].strip()


# ==================================================
# 2. JSON 解析
# ==================================================


def parse_output(text):
    # 去除 Markdown 代码块标记
    text = (
        re.sub(
            r"```(?:json)?",
            "",
            text,
            flags=re.IGNORECASE,
        )
        .replace("```", "")
        .strip()
    )

    # 尝试从第一个 { 开始解析
    decoder = json.JSONDecoder()

    start = text.find("{")

    if start < 0:
        return None

    try:
        result, _ = decoder.raw_decode(text[start:])
        return result
    except json.JSONDecodeError:
        return None


def normalize(value):
    if not isinstance(value, str):
        return ""

    return value.strip()


def is_valid_schema(pred):
    return (
        isinstance(pred, dict)
        and set(pred.keys()) == set(FIELDS)
        and all(isinstance(pred[k], str) for k in FIELDS)
    )


# ==================================================
# 3. llama-server 管理
# ==================================================


def start_server(model_path, log_path):
    log_file = open(log_path, "w", encoding="utf-8")

    process = subprocess.Popen(
        [
            str(SERVER_BIN),
            "-m",
            str(model_path),
            "-c",
            str(CONTEXT_SIZE),
            "-ngl",
            str(GPU_LAYERS),
            "--host",
            HOST,
            "--port",
            str(PORT),
        ],
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )

    health_url = f"http://{HOST}:{PORT}/health"

    start_time = time.time()

    while time.time() - start_time < SERVER_TIMEOUT:
        if process.poll() is not None:
            log_file.close()
            raise RuntimeError(f"llama-server exited unexpectedly: {model_path}")

        try:
            response = session.get(
                health_url,
                timeout=2,
            )

            if response.status_code == 200:
                print(f"Server ready: {model_path}")
                return process, log_file

        except requests.RequestException:
            pass

        time.sleep(1)

    process.terminate()
    process.wait()
    log_file.close()

    raise TimeoutError("llama-server startup timeout")


def stop_server(process, log_file):
    process.terminate()

    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()

    log_file.close()


# ==================================================
# 4. 模型推理
# ==================================================


def generate(prompt):
    response = session.post(
        f"http://{HOST}:{PORT}/v1/chat/completions",
        json={
            "model": "local",
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                }
            ],
            "temperature": TEMPERATURE,
            "seed": SEED,
            "max_tokens": MAX_TOKENS,
            "stream": False,
        },
        timeout=300,
    )

    response.raise_for_status()

    return response.json()["choices"][0]["message"]["content"]


def evaluate_model(dataset, model_name):
    predictions = []

    output_path = RESULT_DIR / f"{model_name}_predictions.jsonl"

    with open(output_path, "w", encoding="utf-8") as f:
        for index, sample in enumerate(dataset):
            raw = generate(build_prompt(sample))
            pred = parse_output(raw)

            item = {
                "index": index,
                "input": sample["input"],
                "expected": sample["expected"],
                "prediction": pred,
                "raw": raw,
            }

            predictions.append(item)

            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()

            if (index + 1) % 10 == 0:
                print(f"{model_name}: {index + 1}/{len(dataset)}")

    return predictions


# ==================================================
# 5. 指标计算
# ==================================================


def calculate_metrics(predictions):
    total = len(predictions)

    valid_json = 0
    valid_schema = 0
    strict_exact = 0
    normalized_exact = 0
    correct_fields = 0

    for item in predictions:
        pred = item["prediction"]
        expected = item["expected"]

        if pred is None:
            continue

        valid_json += 1

        if not is_valid_schema(pred):
            continue

        valid_schema += 1

        strict_match = True
        normalized_match = True

        for field in FIELDS:
            actual = pred[field]
            target = expected[field]

            if actual == target:
                correct_fields += 1
            else:
                strict_match = False

            if normalize(actual) != normalize(target):
                normalized_match = False

        if strict_match:
            strict_exact += 1

        if normalized_match:
            normalized_exact += 1

    denominator = max(total, 1)

    return {
        "total": total,
        "json_valid_rate": valid_json / denominator,
        "schema_accuracy": valid_schema / denominator,
        "strict_exact_match": strict_exact / denominator,
        "normalized_exact_match": normalized_exact / denominator,
        "field_accuracy": correct_fields / (denominator * len(FIELDS)),
    }


# ==================================================
# 6. 模型间预测一致率
# ==================================================


def same_prediction(a, b):
    pa = a["prediction"]
    pb = b["prediction"]

    if not is_valid_schema(pa) or not is_valid_schema(pb):
        return pa is None and pb is None

    return all(normalize(pa[field]) == normalize(pb[field]) for field in FIELDS)


def calculate_agreement(reference, candidate):
    total = len(reference)

    same = sum(same_prediction(a, b) for a, b in zip(reference, candidate))

    return same / max(total, 1)


# ==================================================
# 7. 主流程
# ==================================================


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(TEST_DATA)

    print("Test samples:", len(dataset))

    all_predictions = {}
    all_metrics = {}

    for model_name, model_path in MODELS.items():
        print(f"\n===== Evaluating {model_name} =====")

        if not model_path.exists():
            raise FileNotFoundError(model_path)

        process, log_file = start_server(
            model_path,
            LOG_DIR / f"{model_name}.log",
        )

        try:
            predictions = evaluate_model(
                dataset,
                model_name,
            )
        finally:
            stop_server(process, log_file)

        all_predictions[model_name] = predictions
        all_metrics[model_name] = calculate_metrics(predictions)

    # 预测一致率：以 FP16 为参考
    for model_name in ("q8_0", "q4_k_m"):
        all_metrics[model_name]["agreement_with_fp16"] = calculate_agreement(
            all_predictions["fp16"],
            all_predictions[model_name],
        )

    all_metrics["fp16"]["agreement_with_fp16"] = 1.0

    # 保存指标
    with open(
        RESULT_DIR / "comparison.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            all_metrics,
            f,
            ensure_ascii=False,
            indent=2,
        )

    print("\n===== Final Results =====")

    for name, metrics in all_metrics.items():
        print(f"\n{name}")

        for key, value in metrics.items():
            if isinstance(value, float):
                print(f"{key}: {value:.4f}")
            else:
                print(f"{key}: {value}")

    print("\nResults saved:", RESULT_DIR)


if __name__ == "__main__":
    main()
