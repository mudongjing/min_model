import json
import random
from pathlib import Path

from config import SFT_EXTRACT_TEST_PATH, SFT_EXTRACT_TRAIN_PATH, SFT_EXTRACT_VAL_PATH

random.seed(42)  # 固定随机种子，可复现

instruction = "从文本中提取公司名称、成立年份、国家和地点，只输出JSON。"

# 基础词库
company_list = [
    "宁德时代",
    "西门子",
    "索尼",
    "壳牌集团",
    "法拉利",
    "Shopify",
    "Nubank",
    "三星电子",
    "Atlassian",
    "Inditex",
    "ASML",
    "爱立信",
    "雀巢",
    "Opera",
    "Galp能源",
    "字节跳动",
    "丰田汽车",
    "Airbus",
    "保时捷",
    "软银集团",
    "联合利华",
    "辉瑞",
    "LVMH集团",
    "SAP",
    "三菱重工",
    "特斯拉",
    "阿迪达斯",
    "欧莱雅",
    "现代汽车",
    "汇川技术",
    "恒瑞医药",
    "台积电",
    "苏州银行",
    "杭州银行",
    "青岛啤酒",
    "北京汽车",
    "上海电气",
    "比亚迪",
    "腾讯",
    "阿里",
    "百度",
    "微软",
    "苹果",
    "英特尔",
    "AMD",
    "戴尔",
    "惠普",
    "佳能",
    "尼康",
]

country_city_map = {
    "法国": ["巴黎", "图卢兹", "伊夫林省圣但尼"],
    "德国": ["慕尼黑", "斯图加特", "黑措根奥拉赫", "瓦尔多夫"],
    "日本": ["东京", "水原", "爱知县丰田市", "大阪", "京都"],
    "英国": ["伦敦", "英格兰伦敦"],
    "意大利": ["马拉内罗"],
    "加拿大": ["渥太华", "安大略省多伦多"],
    "巴西": ["圣保罗", "圣保罗州圣保罗市"],
    "韩国": ["水原", "京畿道华城"],
    "澳大利亚": ["悉尼", "新南威尔士州悉尼"],
    "西班牙": ["拉科鲁尼亚", "加泰罗尼亚巴塞罗那"],
    "荷兰": ["维尔德霍芬", "北布拉班特省埃因霍温"],
    "瑞典": ["斯德哥尔摩"],
    "瑞士": ["沃韦", "沃州洛桑"],
    "挪威": ["奥斯陆"],
    "葡萄牙": ["里斯本", "波尔图"],
    "中国": ["宁德", "北京", "厦门", "广州", "苏州", "杭州", "青岛"],
    "美国": ["纽约", "加利福尼亚州弗里蒙特市", "德克萨斯州奥斯汀"],
    "奥地利": ["维也纳"],
    "智利": ["圣地亚哥"],
    "希腊": ["雅典"],
    "土耳其": ["安卡拉"],
    "波兰": ["华沙"],
    "匈牙利": ["布达佩斯"],
    "捷克": ["布拉格"],
    "芬兰": ["赫尔辛基"],
    "罗马尼亚": ["布加勒斯特"],
    "保加利亚": ["索非亚"],
}
country_list = list(country_city_map.keys())

year_list = [str(y) for y in range(1900, 2026)]

# 句式模板：(模板字符串, 标记是否否定, 字段填充规则)
# 标记："normal" / "neg_loc" / "neg_year" / "neg_company" / "vague"
template_pool = [
    # normal：正向，正常抽取
    ("{company}成立于{year}，总部位于{country}{city_suffix}.", "normal"),
    ("{company}的总部在{city}，隶属于{country}.", "normal"),
    ("{company}于{year}在{city}创立。", "normal"),
    ("{company}诞生于{country}.", "normal"),
    ("这家企业总部位于{country}，成立于{year}.", "vague"),
    ("该厂商创立于{year}，主体在{country}.", "vague"),
    ("一家制造企业成立于{year}，总部设在{country}.", "vague"),
    ("有一家新材料公司，{year}年在{country}{city_suffix}落地。", "vague"),
    ("该航运机构于{year}在{city}注册。", "vague"),
    ("研发中心落户{country}.", "vague"),
    ("设计工作室坐落在{city}.", "vague_only_city"),
    ("{company}成立于{year}.", "normal_no_loc"),
    ("{company}是知名企业。", "normal_no_info"),
    # 否定地点：提到地点，但否定，location=""
    ("{company}的工厂不在{city}.", "neg_loc"),
    ("{company}注册地并非{city}.", "neg_loc"),
    ("这家公司的总部不是{city}.", "neg_loc_vague"),
    ("该机构并不设立在{city}.", "neg_loc_vague"),
    ("这家车企不在{city}，也不在{other_city}.", "neg_loc_vague"),
    ("这家能源企业总部在{country}，并不是{city}.", "neg_loc_partial"),
    # 否定年份：不是该年份，year=""
    ("{company}并不是{year}年成立的。", "neg_year"),
    ("这家企业不是{year}年创立的。", "neg_year_vague"),
    # 曾经在，现在不在 → location 空
    ("{company}早年在{city}，后来整体搬迁。", "neg_loc_hist"),
    ("该品牌以前的总部在{city}.", "neg_loc_hist_vague"),
]


def pick_city(country):
    cities = country_city_map[country]
    return random.choice(cities)


def gen_one_sample():
    tpl_str, mode = random.choice(template_pool)
    comp = random.choice(company_list)
    cntry = random.choice(country_list)
    city = pick_city(cntry)
    other_cntry = random.choice(country_list)
    other_city = pick_city(other_cntry)
    yr = random.choice(year_list)

    city_suffix = f" {city}" if random.random() > 0.4 else ""

    text = tpl_str.format(
        company=comp,
        year=yr,
        country=cntry,
        city=city,
        city_suffix=city_suffix,
        other_city=other_city,
    )

    out_comp = ""
    out_year = ""
    out_country = ""
    out_loc = ""

    if mode == "normal":
        out_comp = comp
        if "{year}" in tpl_str:
            out_year = yr
        if "{country}" in tpl_str:
            out_country = cntry
        if "{city}" in tpl_str or "{city_suffix}" in tpl_str:
            out_loc = city

    elif mode == "vague":
        out_comp = ""
        if "{year}" in tpl_str:
            out_year = yr
        if "{country}" in tpl_str:
            out_country = cntry
        if "{city_suffix}" in tpl_str and city_suffix:
            out_loc = city

    elif mode == "vague_only_city":
        out_comp = ""
        out_loc = city

    elif mode == "normal_no_loc":
        out_comp = comp
        out_year = yr

    elif mode == "normal_no_info":
        out_comp = comp

    elif mode == "neg_loc":
        out_comp = comp

    elif mode == "neg_loc_vague":
        pass

    elif mode == "neg_loc_partial":
        out_comp = ""
        out_country = cntry

    elif mode == "neg_year":
        out_comp = comp

    elif mode == "neg_year_vague":
        pass

    elif mode == "neg_loc_hist":
        out_comp = comp

    elif mode == "neg_loc_hist_vague":
        pass

    return {
        "instruction": instruction,
        "input": text,
        "output": json.dumps(
            {
                "company": out_comp,
                "year": out_year,
                "country": out_country,
                "location": out_loc,
            },
            ensure_ascii=False,
        ),
    }


# 生成总量
N_TRAIN = 2000
N_VAL = 500
N_TEST = 200

all_samples = []
for _ in range(N_TRAIN + N_VAL + N_TEST):
    all_samples.append(gen_one_sample())

train = all_samples[:N_TRAIN]
val = all_samples[N_TRAIN : N_TRAIN + N_VAL]
test = all_samples[N_TRAIN + N_VAL :]


def save_jsonl(items, path):
    with Path(path).open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


save_jsonl(train, SFT_EXTRACT_TRAIN_PATH)
save_jsonl(val, SFT_EXTRACT_VAL_PATH)
save_jsonl(test, SFT_EXTRACT_TEST_PATH)

print(f"train: {len(train)}")
print(f"val: {len(val)}")
print(f"test: {len(test)}")
