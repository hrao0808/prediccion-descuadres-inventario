import pandas as pd

df_inv = pd.read_csv("retail_store_inventory.csv")

print("--- TAMAÑO DE LA BASE DE DATOS ---")
print(df_inv.shape)

print("\n--- COLUMNAS DISPONIBLES ---")
print(df_inv.columns)

print("\n--- PRIMEROS 5 REGISTROS ---")
print(df_inv.head())
