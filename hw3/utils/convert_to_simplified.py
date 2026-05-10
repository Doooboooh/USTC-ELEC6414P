import json
from pathlib import Path

from opencc import OpenCC


SOURCE_DIRS = [
    Path("data/chinese-poetry/全唐诗"),
    Path("data/chinese-poetry/宋词"),
]
TARGET_ROOT = Path("data/simple")


def convert_value(value, converter):
    if isinstance(value, str):
        return converter.convert(value)
    if isinstance(value, list):
        return [convert_value(item, converter) for item in value]
    if isinstance(value, dict):
        return {key: convert_value(item, converter) for key, item in value.items()}
    return value


def convert_json_file(src_path, dst_path, converter):
    data = json.loads(src_path.read_text(encoding="utf-8"))
    converted = convert_value(data, converter)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(
        json.dumps(converted, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main():
    converter = OpenCC("t2s")
    converted_count = 0

    for source_dir in SOURCE_DIRS:
        if not source_dir.exists():
            print(f"跳过不存在的目录: {source_dir}")
            continue

        target_dir = TARGET_ROOT / source_dir.name
        for src_path in source_dir.rglob("*.json"):
            relative_path = src_path.relative_to(source_dir)
            dst_path = target_dir / relative_path
            convert_json_file(src_path, dst_path, converter)
            converted_count += 1
            print(f"已转换: {src_path} -> {dst_path}")

    print(f"转换完成，共处理 {converted_count} 个 JSON 文件。")


if __name__ == "__main__":
    main()
