import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor

# Загружаем данные
url = "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv"
df = pd.read_csv(url)

# Убираем пустые строки
df = df.dropna()

# Убираем текстовый столбец
df = df.drop("ocean_proximity", axis=1)

# Разделяем данные
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

# Обучаем модель
model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# Сохраняем модель
joblib.dump(model, "model.pkl")

print("✅ Модель обучена и сохранена")