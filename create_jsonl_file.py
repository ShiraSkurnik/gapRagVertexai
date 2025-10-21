import json

# נתיב קובץ המקור JSON
input_file = "files/ordata.json"
# נתיב קובץ היעד JSONL
output_file = "files/ordata.jsonl"

# קורא את הקובץ JSON
with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

# יוצר את קובץ JSONL
with open(output_file, "w", encoding="utf-8") as f:
    for item in data:
        json_line = json.dumps(item, ensure_ascii=False)
        f.write(json_line + "\n")

print(f"נוצר בהצלחה: {output_file}")
