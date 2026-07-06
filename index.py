import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(42)

n = 10_000

# Categorie e sottocategorie
categorie = {
    "Furniture": ["Chairs", "Tables", "Bookcases", "Furnishings"],
    "Office Supplies": ["Binders", "Paper", "Storage", "Art", "Labels"],
    "Technology": ["Phones", "Accessories", "Copiers", "Machines"]
}

# Regioni e stati
regioni = {
    "North": ["Lombardia", "Piemonte", "Veneto", "Liguria"],
    "Center": ["Lazio", "Toscana", "Marche", "Umbria"],
    "South": ["Campania", "Puglia", "Calabria", "Basilicata"],
    "Islands": ["Sicilia", "Sardegna"]
}

# Date ordine casuali nel 2025
order_dates = pd.to_datetime("2025-01-01") + pd.to_timedelta(
    np.random.randint(0, 365, n),
    unit="D"
)

# Date spedizione (1-10 giorni dopo)
ship_dates = order_dates + pd.to_timedelta(
    np.random.randint(1, 11, n),
    unit="D"
)

# Categoria
category = np.random.choice(list(categorie.keys()), n)

# Sottocategoria coerente con la categoria
sub_category = [
    np.random.choice(categorie[cat])
    for cat in category
]

# Regione
region = np.random.choice(list(regioni.keys()), n)

# Stato coerente con la regione
state = [
    np.random.choice(regioni[reg])
    for reg in region
]

# Quantità
quantity = np.random.randint(1, 11, n)

# Vendite
sales = np.round(
    np.random.uniform(10, 2000, n) * quantity,
    2
)

# Profitto (tra -20% e +40%)
profit = np.round(
    sales * np.random.uniform(-0.20, 0.40, n),
    2
)

df = pd.DataFrame({
    "Order Date": order_dates,
    "Ship Date": ship_dates,
    "Category": category,
    "Sub-Category": sub_category,
    "Sales": sales,
    "Profit": profit,
    "Region": region,
    "State": state,
    "Quantity": quantity
})

print(df.head())

# Salvataggio
df.to_csv("sales_dataset.csv", index=False)

# PARTE 1 - PULIZIA DATI
df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")

print("Valori nulli:")
print(df.isnull().sum())

print("\nDuplicati:")
print(df.duplicated().sum())

df = df.drop_duplicates()

df["Year"] = df["Order Date"].dt.year


# PARTE 2 - ANALISI ESPLORATIVA (EDA)
fig, axes = plt.subplots(2,2, figsize=(14,8))

# 1. Totale vendite e profitti per anno
vendite_profitti_anno = df.groupby("Year")[["Sales", "Profit"]].sum().reset_index()

vendite_profitti_anno.plot(
    x="Year",
    y=["Sales", "Profit"],
    kind="bar",
    ax=axes[0,0]
)
axes[0,0].set_title("Vendite e profitti per anno")
axes[0,0].set_xlabel("Anno")
axes[0,0].set_ylabel("Valore (€)")
axes[0,0].tick_params(axis="x", rotation=0)

# 2. Top 5 sottocategorie più vendute
top5_sub = (
    df.groupby("Sub-Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
    .head(5)
    .reset_index()
)

sns.barplot(
    data=top5_sub,
    x="Sales",
    y="Sub-Category",
    color="green",
    ax=axes[0,1]
)
axes[0,1].set_title("Top 5 sottocategorie più vendute")
axes[0,1].set_xlabel("Vendite (€)")
axes[0,1].set_ylabel("Sottocategoria")

# 3. Vendite per categoria
vendite_categoria = df.groupby("Category")["Sales"].sum().reset_index()

sns.barplot(
    data=vendite_categoria,
    x="Category",
    y="Sales",
    color="red",
    ax=axes[1,0]
)
axes[1,0].set_title("Vendite per categoria")
axes[1,0].set_xlabel("Categoria")
axes[1,0].set_ylabel("Vendite (€)")

# 4. Profitti per regione
profitti_regione = df.groupby("Region")["Profit"].sum().reset_index()

sns.barplot(
    data=profitti_regione,
    x="Region",
    y="Profit",
    ax=axes[1,1]
)
axes[1,1].set_title("Profitti per regione")
axes[1,1].set_xlabel("Regione")
axes[1,1].set_ylabel("Profitto (€)")

plt.tight_layout()
plt.show()

# 5. Mappa / heatmap vendite per Region e Category

plt.figure(figsize=(8, 6))
pivot = df.pivot_table(
    values="Sales",
    index="Region",
    columns="Category",
    aggfunc="sum"
)

sns.heatmap(
    pivot,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu"
)

plt.title("Heatmap vendite per regione e categoria")
plt.xlabel("Categoria")
plt.ylabel("Regione")

plt.tight_layout()
plt.show()