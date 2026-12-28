import pandas as pd

# 读取普通 JSON 文件
df = pd.read_json("data.json")

# 直接导出为 JSONL 格式
df.to_json("data.jsonl", orient="records", lines=True, force_ascii=False)
