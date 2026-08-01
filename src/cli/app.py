#!/usr/bin/env python3
import sys
from pathlib import Path

# Добавляем путь к папке tests/ для импорта модулей анализа
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "tests"))

# Импортируем функции анализа из тестов
# Импортируем загрузчик данных
from src.core.data_loader import load_mfp
from src.modules.bayes import bayes
from src.modules.bootstrap import bootstrap
from src.modules.correlation import correlation
from src.modules.hypothesis import hypothesis
from src.modules.matrix import matrix
from src.modules.prob import prob
from src.modules.regression import regression
from src.modules.visualization import hist

# Словарь доступных модулей: ключ -> (функция, описание)
MODULES = {
    "stats": (None, "Описательная статистика (уже выполняется при загрузке)"),
    "histograms": (hist, "Гистограммы распределения нутриентов"),
    "probability": (
        prob,
        "Вероятности, условные вероятности, таблица сопряжённости",
    ),
    "bayes": (bayes, "Байесовское обновление и наивный скоринг"),
    "bootstrap": (bootstrap, "Доверительные интервалы и bootstrap"),
    "correlation": (correlation, "Корреляция и scatter plots"),
    "regression": (regression, "Линейная регрессия 1D (калории ~ белки)"),
    "hypothesis": (hypothesis, "A/B-тест (будни vs выходные)"),
    "vectors": (matrix, "Векторы, матрицы, косинусное сходство"),
}

# Модули, которые можно запустить все сразу
ALL_MODULES = [
    "histograms",
    "probability",
    "bayes",
    "bootstrap",
    "correlation",
    "regression",
    "hypothesis",
    "vectors",
]


def print_menu():
    """Печатает меню с доступными модулями."""
    print("\n" + "=" * 60)
    print("ДОСТУПНЫЕ МОДУЛИ АНАЛИЗА")
    print("=" * 60)
    for key, (_, desc) in MODULES.items():
        if key == "stats":
            continue  # stats не запускается отдельно
        print(f"  {key:12} – {desc}")
    print("\n  all          – запустить все модули")
    print("  exit         – выход")
    print("=" * 60)


def run_all(df):
    """Запускает все модули анализа по порядку."""
    print("\n🚀 Запуск всех модулей...")
    for key in ALL_MODULES:
        func, desc = MODULES[key]
        if func is None:
            continue
        print(f"\n▶️  Запуск: {key} ({desc})")
        try:
            func(df)
        except Exception as e:
            print(f"❌ Ошибка при выполнении {key}: {e}")
    print("\n✅ Все модули выполнены.")


def main():
    # Загружаем данные один раз
    print("📂 Загрузка данных...")
    try:
        df = load_mfp()
        print(f"✅ Данные загружены: {len(df)} записей")
    except FileNotFoundError:
        print(
            "❌ Файл data/diaries.parquet не найден. Сначала выполните конвертацию TSV → Parquet."
        )
        sys.exit(1)
    except Exception as e:
        print(f"❌ Ошибка загрузки данных: {e}")
        sys.exit(1)

    # Основной цикл
    while True:
        print_menu()
        choice = input("\nВведите название модуля (или all/exit): ").strip().lower()

        if choice == "exit":
            print("👋 Выход.")
            break
        elif choice == "all":
            run_all(df)
        elif choice in MODULES:
            func, desc = MODULES[choice]
            if func is None:
                print(f"⚠️  Модуль '{choice}' не реализован.")
            else:
                print(f"\n▶️  Запуск: {choice} ({desc})")
                try:
                    func(df)
                    print(f"✅ {choice} выполнен. Результаты в reports/")
                except Exception as e:
                    print(f"❌ Ошибка: {e}")
        else:
            print(
                f"⚠️  Неизвестный модуль: '{choice}'. Доступные: {', '.join(MODULES.keys())}, all, exit"
            )


if __name__ == "__main__":
    main()
