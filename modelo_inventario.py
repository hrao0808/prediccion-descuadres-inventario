import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv("retail_store_inventory.csv")

df['Error_Pronostico'] = df['Units Sold'] - df['Demand Forecast']

df['Tasa_Consumo'] = df['Units Sold'] / (df['Inventory Level'] + 1)

df['Riesgo_Quiebre'] = df['Tasa_Consumo'].apply(lambda x: 1 if x>= 0.80 else 0)

print("--- Distribución de Riesgo de Quiebre (0 = Sano, 1 = Alerta)--- ")
print(df['Riesgo_Quiebre'].value_counts())

columnas_causas = [
    'Category', 'Region', 'Inventory Level', 'Units Ordered',
    'Demand Forecast', 'Price', 'Discount', 'Weather Condition',
    'Holiday/Promotion', 'Competitor Pricing', 'Seasonality'
]

X = pd.get_dummies(df[columnas_causas], drop_first=True)
y = df['Riesgo_Quiebre']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

predicciones = modelo.predict(X_test)
precision = accuracy_score(y_test, predicciones)
print(f"\n Precisión del Modelo de Inventarios: {precision * 100:.2f}%")