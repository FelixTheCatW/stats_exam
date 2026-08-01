import json
from pathlib import Path

import pandas as pd

# только ручной запуск 
def json_to_parquet(
    input_data_path: str = "d:\\Downloads\\mfp-diaries.tsv\\mfp-diaries.tsv",
    output_parquet_path: str = "c:\\dev\\infomath-study\\data\\diaries.parquet",
) -> None:
    """
    Читает TSV-файл с колонками user_id, date, meals, total, goal
    (total и goal — JSON-строки) и сохраняет в Parquet.

    Параметры:
        input_tsv_path (str): путь к TSV-файлу.
        output_parquet_path (str): путь для сохранения Parquet.
    """
    df_raw = pd.read_csv(input_data_path, sep="\t", header=None, encoding="utf-8")
    print(f"Количество колонок: {df_raw.shape[1]}")
    print(f"Первая строка (первые 3 колонки): {df_raw.iloc[0][:3].tolist()}")
    print(
        f"Четвёртая колонка (JSON): {df_raw.iloc[0][3][:200]}..."
    )  # обрезаем для краткости

    rows = []
    for idx, row in df_raw.iterrows():
        try:
            user_id = int(row[0])
            date = pd.to_datetime(row[1])
            data = json.loads(row[3])
            total = data["total"]
            goal = data["goal"]

            # Преобразуем списки в словари
            total_dict = {item["name"]: item["value"] for item in total}
            goal_dict = {item["name"]: item["value"] for item in goal}

            base = {
                "user_id": user_id,
                "date": date,
            }
            nutrients = ["Calories", "Carbs", "Fat", "Protein", "Sodium", "Sugar"]
            for nut in nutrients:
                # Используем .get() с значением по умолчанию 0
                base[f"total_{nut.lower()}"] = total_dict.get(nut, 0)
                base[f"goal_{nut.lower()}"] = goal_dict.get(nut, 0)

            rows.append(base)
        except Exception as e:
            print(f"Ошибка в строке {idx}: {e}")
            print(f"Содержимое строки: {row.tolist()}")
            continue

    df = pd.DataFrame(rows)
    df["weekday"] = df["date"].dt.weekday  # 0=пн, 6=вс

    # Сохраняем Parquet
    Path(output_parquet_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(output_parquet_path, index=False)
    print(f"✅ Parquet сохранён: {output_parquet_path}")
    print(f"Всего записей: {len(df)}")
