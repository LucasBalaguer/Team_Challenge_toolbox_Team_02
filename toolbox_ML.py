import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import f_oneway

# Funcion: plot_features_cat_regression

def plot_features_cat_regression(
    df,
    target_col="",
    columns=[],
    pvalue=0.05,
    with_individual_plot=False
):
    """
    Representa gráficamente la relación entre variables categóricas y una variable
    objetivo numérica mediante histogramas agrupados, siempre que exista una relación
    estadísticamente significativa.

    Argumentos:
    df: DataFrame que contiene las variables a analizar.
    target_col (str): Nombre de la variable objetivo numérica. Por defecto "".
    columns (list[str]): Lista de variables categóricas a evaluar. Si está vacía,
                          se utilizarán automáticamente las variables categóricas
                          del DataFrame.
    pvalue (float): Nivel de significación estadística para el contraste de hipótesis.
                    Por defecto 0.05.
    with_individual_plot (bool): Si es True, genera un gráfico individual por cada
                                 variable significativa. Por defecto False.

    Retorna:
    list[str]: Lista de variables categóricas cuya relación con la variable objetivo
               es estadísticamente significativa según el nivel de significación
               indicado.
    """

  
    # CHECKS
    
    if target_col == "":
        print("❌ Debes indicar una columna target.")
        return []

    if target_col not in df.columns:
        print(f"❌ La columna target '{target_col}' no existe en el DataFrame.")
        return []

    if not pd.api.types.is_numeric_dtype(df[target_col]):
        print(f"❌ La columna target '{target_col}' debe ser numérica.")
        return []

    if not (0 < pvalue < 1):
        print("❌ El valor de pvalue debe estar entre 0 y 1.")
        return []

    
    # SELECCIÓN DE COLUMNAS
   
    if len(columns) == 0:
        columns = df.select_dtypes(include=["object", "category"]).columns.tolist()
    else:
        columns = [col for col in columns if col in df.columns]

    if len(columns) == 0:
        print("⚠️ No hay variables categóricas válidas para analizar.")
        return []

    significant_cols = []

    
    # TEST ESTADÍSTICO
    
    for col in columns:
        grupos = [
            df.loc[df[col] == categoria, target_col].dropna()
            for categoria in df[col].dropna().unique()
        ]

        if len(grupos) < 2:
            continue

        stat, p = f_oneway(*grupos)

        if p < pvalue:
            significant_cols.append(col)

            if with_individual_plot:
                plt.figure(figsize=(8, 4))
                sns.histplot(
                    data=df,
                    x=target_col,
                    hue=col,
                    kde=True,
                    bins=30,
                    element="step"
                )
                plt.title(f"{col} vs {target_col} (p-value={p:.4f})")
                plt.tight_layout()
                plt.show()

    
    # PLOT CONJUNTO
    
    if not with_individual_plot and significant_cols:
        for col in significant_cols:
            plt.figure(figsize=(8, 4))
            sns.histplot(
                data=df,
                x=target_col,
                hue=col,
                kde=True,
                bins=30,
                element="step"
            )
            plt.title(f"{col} vs {target_col}")
            plt.tight_layout()
            plt.show()

    return significant_cols
