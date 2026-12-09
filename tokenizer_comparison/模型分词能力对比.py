import csv
import json
import random
from pathlib import Path
import os
from transformers import AutoTokenizer

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
# ==================== 配置 ====================

DEBERTA_PATH = "/data1/yunpeiwen/code/pretrain/microsoft/deberta-v3-base"
COPPERBERT_PATH = "/data1/yunpeiwen/code/pretrain/copper_para_cu_model_12w_5.5w/checkpoint-41000"

OUTPUT_DIR = Path("/data1/yunpeiwen/code/pretrain/tokenizer_comparison")
SEED = 42

# 使用你训练、推理时实际使用的 tokenizer 设置。
# 此处采用慢分词器，适用于不依赖 word_ids() 的独立实体分词。
USE_FAST = True


# ==================== 生成材料实体：100 个 ====================

def generate_material_entities(rng):
    systems = [
        ("Cr",), ("Zr",), ("Ag",), ("Ni",), ("Zn",),
        ("Sn",), ("Ti",), ("Fe",), ("Co",), ("Al",),
        ("Cr", "Zr"), ("Cr", "Ag"), ("Cr", "Sn"),
        ("Cr", "Zn"), ("Cr", "Fe"), ("Ni", "Si"),
        ("Ni", "Sn"), ("Fe", "P"), ("Co", "Si"),
        ("Al", "Ni"), ("Cr", "Sn", "Zn"),
        ("Ni", "Si", "Mg"), ("Ni", "Co", "Si"),
        ("Fe", "P", "Mg"), ("Ni", "Co", "Si", "Cr"),
    ]

    ranges = {
        "Cr": (0.10, 1.50),
        "Zr": (0.02, 0.30),
        "Ag": (0.05, 2.00),
        "Ni": (0.50, 8.00),
        "Zn": (0.10, 8.00),
        "Sn": (0.05, 5.00),
        "Ti": (0.10, 4.00),
        "Fe": (0.10, 5.00),
        "Co": (0.10, 2.00),
        "Al": (0.10, 8.00),
        "Si": (0.10, 2.00),
        "P": (0.01, 0.20),
        "Mg": (0.01, 0.30),
    }

    def generate_content(element):
        import math

        low, high = ranges[element]

        # 仅保留该元素范围内能生成正数的精度。
        valid_options = []

        for decimals, weight in [(0, 35), (1, 10), (2, 50), (3, 5)]:
            scale = 10 ** decimals
            minimum = max(1, math.ceil(low * scale - 1e-9))
            maximum = math.floor(high * scale + 1e-9)

            if minimum <= maximum:
                valid_options.append(
                    (decimals, weight, minimum, maximum)
                )

        option = rng.choices(
            valid_options,
            weights=[item[1] for item in valid_options],
            k=1,
        )[0]

        decimals, _, minimum, maximum = option
        integer = rng.randint(minimum, maximum)

        if decimals == 0:
            return str(integer)

        # 去掉无意义的末尾零，如 0.50 → 0.5。
        return f"{integer / (10 ** decimals):.{decimals}f}".rstrip("0").rstrip(".")

    records = []
    used = set()

    for elements in systems:
        generated = 0

        while generated < 4:
            entity = "Cu-" + "-".join(
                f"{generate_content(element)}{element}"
                for element in elements
            )

            if entity in used:
                continue

            used.add(entity)
            generated += 1

            records.append({
                "category": "material",
                "subtype": "Cu-" + "-".join(elements),
                "form": "composition",
                "entity": entity,
            })

    rng.shuffle(records)
    return records


# ==================== 生成工艺表达：100 个 ====================

def generate_process_entities(rng):
    # 每行依次为：
    # 名词形式、动词原形、过去式/过去分词、现在分词、第三人称单数。
    # 这些形式用于覆盖词形变化，不等于五种不同“时态”。
    process_forms = [
        (
            "solution treatment",
            "solution treat",
            "solution treated",
            "solution treating",
            "solution treats",
        ),
        (
            "aging treatment",
            "age",
            "aged",
            "aging",
            "ages",
        ),
        (
            "annealing treatment",
            "anneal",
            "annealed",
            "annealing",
            "anneals",
        ),
        (
            "homogenization treatment",
            "homogenize",
            "homogenized",
            "homogenizing",
            "homogenizes",
        ),
        (
            "quenching treatment",
            "quench",
            "quenched",
            "quenching",
            "quenches",
        ),
        (
            "cold rolling",
            "cold roll",
            "cold rolled",
            "cold-rolling",
            "cold rolls",
        ),
        (
            "hot rolling",
            "hot roll",
            "hot rolled",
            "hot-rolling",
            "hot rolls",
        ),
        (
            "cold drawing",
            "cold draw",
            "cold drawn",
            "cold-drawing",
            "cold draws",
        ),
        (
            "wire drawing",
            "draw wire",
            "drew wire",
            "drawing wire",
            "draws wire",
        ),
        (
            "hot extrusion",
            "hot extrude",
            "hot extruded",
            "hot extruding",
            "hot extrudes",
        ),
        (
            "cold extrusion",
            "cold extrude",
            "cold extruded",
            "cold extruding",
            "cold extrudes",
        ),
        (
            "hot forging",
            "hot forge",
            "hot forged",
            "hot-forging",
            "hot forges",
        ),
        (
            "hot compression",
            "hot compress",
            "hot compressed",
            "hot compressing",
            "hot compresses",
        ),
        (
            "sintering treatment",
            "sinter",
            "sintered",
            "sintering",
            "sinters",
        ),
        (
            "electrodeposition",
            "electrodeposit",
            "electrodeposited",
            "electrodepositing",
            "electrodeposits",
        ),
        (
            "electroplating treatment",
            "electroplate",
            "electroplated",
            "electroplating",
            "electroplates",
        ),
        (
            "recrystallization treatment",
            "recrystallize",
            "recrystallized",
            "recrystallizing",
            "recrystallizes",
        ),
        (
            "stress-relief treatment",
            "stress relieve",
            "stress relieved",
            "stress relieving",
            "stress relieves",
        ),
        (
            "pre-aging treatment",
            "pre-age",
            "pre-aged",
            "pre-aging",
            "pre-ages",
        ),
        (
            "overaging treatment",
            "overage",
            "overaged",
            "overaging",
            "overages",
        ),
    ]

    form_names = [
        "noun",
        "base_verb",
        "past_or_participle",
        "ing_form",
        "third_person_singular",
    ]

    records = []

    for forms in process_forms:
        for form_name, entity in zip(form_names, forms):
            records.append({
                "category": "process",
                "subtype": forms[0],
                "form": form_name,
                "entity": entity,
            })

    rng.shuffle(records)
    return records


# ==================== 生成数值＋单位：100 个 ====================

def generate_value_entities(rng):
    # 每种单位生成 5 个，共 20 × 5 = 100 个。
    # 不同单位的实体长度不同，汇总结果需结合各单位结果解释。
    unit_specs = [
        ("temperature", "°C", 20, 1050, 0),
        ("temperature", "K", 293, 1323, 0),
        ("time", "h", 0.1, 24, 2),
        ("time", "min", 1, 180, 0),
        ("time", "s", 1, 600, 0),
        ("strength", "MPa", 100, 1200, 1),
        ("modulus", "GPa", 60, 160, 1),
        ("hardness", "HV", 50, 350, 1),
        ("conductivity", "%IACS", 15, 102, 1),
        ("conductivity", "MS/m", 8, 60, 2),
        ("resistivity", "μΩ·cm", 1.7, 12, 2),
        ("grain_size", "μm", 0.1, 100, 2),
        ("precipitate_size", "nm", 1, 200, 1),
        ("thickness", "mm", 0.05, 10, 3),
        ("elongation_or_reduction", "%", 1, 95, 1),
        ("composition", "wt.%", 0.01, 8, 3),
        ("composition", "at.%", 0.01, 8, 3),
        ("strain_rate", "s⁻¹", 0.0001, 1, 5),
        ("dislocation_density", "m⁻²", 1e12, 1e15, -1),
        ("activation_energy", "kJ/mol", 30, 250, 1),
    ]

    records = []

    for subtype, unit, low, high, decimals in unit_specs:
        used = set()

        while len(used) < 5:
            value = rng.uniform(low, high)

            if decimals == -1:
                number = f"{value:.2e}"
            elif decimals == 0:
                number = str(round(value))
            else:
                number = f"{value:.{decimals}f}".rstrip("0").rstrip(".")

            entity = f"{number} {unit}"

            if entity in used:
                continue

            used.add(entity)

            records.append({
                "category": "value_unit",
                "subtype": subtype,
                "form": unit,
                "entity": entity,
            })

    rng.shuffle(records)
    return records
# ==================== 纯数值生成 ====================

def generate_number_entities(rng):
    specs = [
        # 类型、数量、小数位数、放大为整数后的最小值和最大值
        ("integer", 40, 0, 1, 1500),
        ("one_decimal", 20, 1, 1, 15000),
        ("two_decimals", 35, 2, 1, 100000),
        ("three_decimals", 5, 3, 1, 10000),
    ]

    records = []
    used = set()

    for subtype, count, decimals, low, high in specs:
        generated = 0

        while generated < count:
            integer = rng.randint(low, high)

            if decimals > 0 and integer % 10 == 0:
                continue

            if decimals == 0:
                entity = str(integer)
            else:
                scale = 10 ** decimals
                entity = (
                    f"{integer // scale}."
                    f"{integer % scale:0{decimals}d}"
                )

            if entity in used:
                continue

            used.add(entity)
            generated += 1

            records.append({
                "category": "number",
                "subtype": subtype,
                "form": "number_only",
                "entity": entity,
            })

    rng.shuffle(records)
    return records

# ==================== 分词与统计 ====================

def tokenize_entity(tokenizer, text):
    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False,
        truncation=False,
    )

    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    unk_count = (
        token_ids.count(tokenizer.unk_token_id)
        if tokenizer.unk_token_id is not None
        else 0
    )

    return {
        "tokens": tokens,
        "ids": token_ids,
        "token_count": len(token_ids),
        "unk_count": unk_count,
        "has_unk": int(unk_count > 0),
        "single_token": int(len(token_ids) == 1 and unk_count == 0),
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    rng = random.Random(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    records = (
        generate_material_entities(rng)
        + generate_process_entities(rng)
        + generate_value_entities(rng)
    )

    categories = ["material", "process", "value_unit", "number"]

    records = (
        generate_material_entities(rng)
        + generate_process_entities(rng)
        + generate_value_entities(rng)
        + generate_number_entities(rng)
    )

    for category in categories:
        group = [r for r in records if r["category"] == category]
        assert len(group) == 100, (category, len(group))
        assert len({r["entity"] for r in group}) == 100

    tokenizers = {
        "DeBERTa": AutoTokenizer.from_pretrained(
            DEBERTA_PATH,
            use_fast=USE_FAST,
            local_files_only=True,
        ),
        "CopperBERT": AutoTokenizer.from_pretrained(
            COPPERBERT_PATH,
            use_fast=USE_FAST,
            local_files_only=True,
        ),
    }

    write_csv(OUTPUT_DIR / "entities_400.csv", records)

    results = []
    raw_stats = []

    for index, record in enumerate(records, start=1):
        row = {"id": index, **record}

        print(f"\n[{index:03d}] {record['entity']}")

        for model_name, tokenizer in tokenizers.items():
            result = tokenize_entity(tokenizer, record["entity"])

            # JSON 字符串保留实际子词标记，如 ▁，避免拼接造成歧义。
            row[f"{model_name}_tokens"] = json.dumps(
                result["tokens"], ensure_ascii=False
            )
            row[f"{model_name}_token_ids"] = json.dumps(result["ids"])
            row[f"{model_name}_token_count"] = result["token_count"]
            row[f"{model_name}_unk_count"] = result["unk_count"]

            raw_stats.append({
                "model": model_name,
                "category": record["category"],
                **result,
            })

            print(f"  {model_name}: {result['tokens']}")

        results.append(row)

    write_csv(OUTPUT_DIR / "tokenization_comparison.csv", results)

    summaries = []

    for category in categories + ["all"]:
        for model_name in tokenizers:
            group = [
                r for r in raw_stats
                if r["model"] == model_name
                and (category == "all" or r["category"] == category)
            ]

            n = len(group)

            summaries.append({
                "category": category,
                "model": model_name,
                "entity_count": n,
                "mean_tokens_per_entity": round(
                    sum(r["token_count"] for r in group) / n, 4
                ),
                "single_token_entity_percent": round(
                    100 * sum(r["single_token"] for r in group) / n, 2
                ),
                "entities_with_UNK_percent": round(
                    100 * sum(r["has_unk"] for r in group) / n, 2
                ),
                "total_UNK_tokens": sum(r["unk_count"] for r in group),
            })

    write_csv(OUTPUT_DIR / "tokenization_summary.csv", summaries)

    print("\n================ 汇总 ================")
    for row in summaries:
        print(
            f"{row['category']:12s} "
            f"{row['model']:12s} "
            f"平均 token 数={row['mean_tokens_per_entity']:.4f}  "
            f"单 token 实体={row['single_token_entity_percent']:.2f}%  "
            f"含 UNK 实体={row['entities_with_UNK_percent']:.2f}%"
        )

    print(f"\n结果保存至：{OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()