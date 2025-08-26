# -*- coding: utf-8 -*-
"""
SVR EXCLUSIVO para predicción de Producción con datasets pequeños
----------------------------------------------------------------
Mejoras implementadas para SVR únicamente:
- Ensemble de diferentes kernels SVR (linear, RBF, polynomial, sigmoid)
- Combinación con modelos de regresión lineal para estabilidad
- Manejo específico para datasets pequeños
- Validación cruzada más robusta
- Regularización adaptativa
- Detección y manejo de outliers
- Sin Random Forest (para comparación posterior)
"""

from __future__ import annotations
import os
import sys
import re
import unicodedata
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import (train_test_split, GridSearchCV, validation_curve, 
                                   cross_val_score, LeaveOneOut, KFold)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.svm import SVR
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.ensemble import VotingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression
from scipy import stats
import joblib

# Configurar estilo de gráficos
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

REQUIRED = ["Año", "Precipitacion", "Temperatura", "Humedad", "Superficie", "Produccion"]
ALL_FEATURES = ["Año", "Precipitacion", "Temperatura", "Humedad", "Superficie"]
TARGET = "Produccion"


def _strip_accents(s: str) -> str:
    return ''.join(ch for ch in unicodedata.normalize('NFD', s) if unicodedata.category(ch) != 'Mn')


def _normalize_name(s: str) -> str:
    s = s.strip().lower()
    s = _strip_accents(s)
    s = re.sub(r'\([^)]*\)', '', s)
    s = re.sub(r'[_\-\/]+', ' ', s)
    s = re.sub(r'[^a-z0-9 %]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def _guess_delimiter(csv_path: str) -> str:
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
        head = f.read(2048)
    if head.count(';') >= head.count(',') and head.count(';') > 0:
        return ';'
    if '\t' in head:
        return '\t'
    return ','


def _read_csv_robust(csv_path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(csv_path)
        if df.shape[1] > 1:
            return df
    except Exception:
        pass
    sep = _guess_delimiter(csv_path)
    df = pd.read_csv(csv_path, sep=sep, engine='python')
    return df


def load_and_prepare_data(csv_path: str) -> pd.DataFrame:
    """Carga y prepara los datos con detección de outliers"""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No se encontró el archivo: {csv_path}")

    df = _read_csv_robust(csv_path)
    df.columns = [c.strip() for c in df.columns]

    # Mapeo de nombres normalizados
    normalized_to_original: Dict[str, str] = {}
    for col in df.columns:
        normalized_to_original[_normalize_name(col)] = col

    synonyms: Dict[str, List[str]] = {
        "Año": ["ano", "anio", "year"],
        "Precipitacion": ["precipitacion", "precipitacion mm", "lluvia", "precip"],
        "Temperatura": ["temperatura", "temperatura media", "temp", "temp media"],
        "Humedad": ["humedad", "humedad media", "umidade", "umidade media"],
        "Superficie": ["superficie", "superficie ha", "area", "hectareas", "hectarea"],
        "Produccion": ["produccion", "produccion toneladas", "produccion tn", "rendimiento", "yield", "toneladas"],
    }

    chosen: Dict[str, str] = {}
    for canonical, keys in synonyms.items():
        found: Optional[str] = None
        for norm in normalized_to_original.keys():
            if norm in keys:
                found = normalized_to_original[norm]
                break
        if found is None:
            for norm in normalized_to_original.keys():
                for key in keys:
                    if key in norm:
                        found = normalized_to_original[norm]
                        break
                if found is not None:
                    break
        if found is not None:
            chosen[canonical] = found

    missing = [c for c in REQUIRED if c not in chosen]
    if missing:
        cols_text = "\n  - ".join(df.columns.astype(str).tolist())
        raise ValueError(
            "Faltan columnas obligatorias: " + ", ".join(missing) +
            "\nEncabezados detectados:\n  - " + cols_text
        )

    rename_map = {chosen[k]: k for k in chosen}
    df = df.rename(columns=rename_map)

    for col in ALL_FEATURES + [TARGET]:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    before = len(df)
    df = df.dropna(subset=[TARGET])
    after = len(df)
    if after < before:
        print(f"[Aviso] Se descartaron {before - after} filas por carecer de 'Produccion'.")

    return df[ALL_FEATURES + [TARGET]]


def detect_and_handle_outliers(df: pd.DataFrame, method: str = 'iqr') -> Tuple[pd.DataFrame, int]:
    """Detecta y maneja outliers usando diferentes métodos"""
    original_size = len(df)
    
    if method == 'iqr':
        # Método del rango intercuartílico
        Q1 = df[TARGET].quantile(0.25)
        Q3 = df[TARGET].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_mask = (df[TARGET] < lower_bound) | (df[TARGET] > upper_bound)
        df_clean = df[~outliers_mask].copy()
        
    elif method == 'zscore':
        # Método del z-score
        z_scores = np.abs(stats.zscore(df[TARGET]))
        df_clean = df[z_scores < 3].copy()
        
    else:  # 'none'
        df_clean = df.copy()
    
    removed = original_size - len(df_clean)
    if removed > 0:
        print(f"[INFO] Se removieron {removed} outliers usando método '{method}'")
    
    return df_clean, removed


def create_ensemble_model(X_train, y_train, dataset_size: int):
    """Crea un ensemble de modelos SVR adaptado al tamaño del dataset"""
    
    if dataset_size < 30:
        print("[INFO] Dataset pequeño (<30): usando SVR con diferentes kernels y regularización fuerte")
        
        # SVR Lineal con regularización fuerte
        svr_linear = Pipeline([
            ("scaler", RobustScaler()),
            ("svr", SVR(kernel="linear", C=0.1, epsilon=0.1))
        ])
        
        # SVR Polinomial de grado 2 
        svr_poly = Pipeline([
            ("scaler", RobustScaler()),
            ("svr", SVR(kernel="poly", degree=2, C=1.0, epsilon=0.1, coef0=1))
        ])
        
        # SVR RBF conservador
        svr_rbf = Pipeline([
            ("scaler", RobustScaler()),
            ("svr", SVR(kernel="rbf", C=1.0, gamma='scale', epsilon=0.1))
        ])
        
        # Modelos lineales para estabilidad
        ridge = Pipeline([
            ("scaler", RobustScaler()),
            ("ridge", Ridge(alpha=10.0))
        ])
        
        lasso = Pipeline([
            ("scaler", RobustScaler()),
            ("lasso", Lasso(alpha=1.0, max_iter=2000))
        ])
        
        ensemble = VotingRegressor([
            ('svr_linear', svr_linear),
            ('svr_poly', svr_poly),
            ('svr_rbf', svr_rbf),
            ('ridge', ridge),
            ('lasso', lasso)
        ])
        
    elif dataset_size < 50:
        print("[INFO] Dataset mediano (30-50): usando SVR con diferentes configuraciones")
        
        # SVR con features polinómicas
        svr_poly_features = Pipeline([
            ("poly", PolynomialFeatures(degree=2, interaction_only=True)),
            ("scaler", RobustScaler()),
            ("svr", SVR(kernel="linear", C=5.0, epsilon=0.1))
        ])
        
        # SVR RBF estándar
        svr_rbf = Pipeline([
            ("scaler", RobustScaler()),
            ("svr", SVR(kernel="rbf", C=10.0, gamma='scale', epsilon=0.1))
        ])
        
        # SVR con kernel polinomial
        svr_poly = Pipeline([
            ("scaler", RobustScaler()),
            ("svr", SVR(kernel="poly", degree=3, C=5.0, epsilon=0.1, coef0=1))
        ])
        
        # Ridge con features polinómicas para estabilidad
        ridge_poly = Pipeline([
            ("poly", PolynomialFeatures(degree=2, interaction_only=True)),
            ("scaler", RobustScaler()),
            ("ridge", Ridge(alpha=5.0))
        ])
        
        ensemble = VotingRegressor([
            ('svr_poly_feat', svr_poly_features),
            ('svr_rbf', svr_rbf),
            ('svr_poly', svr_poly),
            ('ridge_poly', ridge_poly)
        ])
        
    else:
        print("[INFO] Dataset grande (>50): usando SVR con configuraciones complejas")
        
        # SVR RBF con alta complejidad
        svr_rbf_complex = Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="rbf", C=100, gamma='scale', epsilon=0.1))
        ])
        
        # SVR con kernel sigmoid
        svr_sigmoid = Pipeline([
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="sigmoid", C=50, gamma='scale', coef0=1, epsilon=0.1))
        ])
        
        # SVR con features polinómicas complejas
        svr_poly_complex = Pipeline([
            ("poly", PolynomialFeatures(degree=2)),
            ("scaler", StandardScaler()),
            ("svr", SVR(kernel="linear", C=10, epsilon=0.1))
        ])
        
        # Ridge para estabilidad
        ridge = Pipeline([
            ("poly", PolynomialFeatures(degree=2)),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0))
        ])
        
        ensemble = VotingRegressor([
            ('svr_rbf_complex', svr_rbf_complex),
            ('svr_sigmoid', svr_sigmoid),
            ('svr_poly_complex', svr_poly_complex),
            ('ridge', ridge)
        ])
    
    return ensemble


def robust_model_evaluation(model, X, y, dataset_size: int):
    """Evaluación robusta del modelo usando validación cruzada adaptativa"""
    
    if dataset_size < 15:
        # Leave-One-Out para datasets muy pequeños
        cv_strategy = LeaveOneOut()
        cv_name = "Leave-One-Out"
    elif dataset_size < 30:
        # 3-fold para datasets muy pequeños para evitar folds diminutos
        cv_strategy = KFold(n_splits=3, shuffle=True, random_state=42)
        cv_name = "3-Fold"
    elif dataset_size < 50:
        # 5-fold para datasets medianos
        cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_name = "5-Fold"
    else:
        # 10-fold para datasets grandes
        cv_strategy = KFold(n_splits=10, shuffle=True, random_state=42)
        cv_name = "10-Fold"
    
    print(f"[INFO] Usando validación cruzada: {cv_name}")
    
    # Para datasets pequeños, hacer múltiples evaluaciones con diferentes semillas
    if dataset_size < 30:
        print(f"[INFO] Dataset pequeño: evaluando con múltiples semillas para mayor robustez")
        all_r2_scores = []
        all_mae_scores = []
        all_mse_scores = []
        
        # Evaluar con 5 semillas diferentes
        for seed in [42, 123, 456, 789, 999]:
            cv_temp = KFold(n_splits=3, shuffle=True, random_state=seed)
            r2_temp = cross_val_score(model, X, y, cv=cv_temp, scoring='r2', n_jobs=-1)
            mae_temp = cross_val_score(model, X, y, cv=cv_temp, scoring='neg_mean_absolute_error', n_jobs=-1)
            mse_temp = cross_val_score(model, X, y, cv=cv_temp, scoring='neg_mean_squared_error', n_jobs=-1)
            
            all_r2_scores.extend(r2_temp)
            all_mae_scores.extend(mae_temp)
            all_mse_scores.extend(mse_temp)
        
        r2_scores = np.array(all_r2_scores)
        mae_scores = np.array(all_mae_scores)
        mse_scores = np.array(all_mse_scores)
        cv_name = f"3-Fold x 5 semillas (n={len(r2_scores)})"
    else:
        # Evaluación normal para datasets más grandes
        r2_scores = cross_val_score(model, X, y, cv=cv_strategy, scoring='r2', n_jobs=-1)
        mae_scores = cross_val_score(model, X, y, cv=cv_strategy, scoring='neg_mean_absolute_error', n_jobs=-1)
        mse_scores = cross_val_score(model, X, y, cv=cv_strategy, scoring='neg_mean_squared_error', n_jobs=-1)
    
    results = {
        'r2_mean': r2_scores.mean(),
        'r2_std': r2_scores.std(),
        'r2_min': r2_scores.min(),
        'r2_max': r2_scores.max(),
        'mae_mean': -mae_scores.mean(),
        'mae_std': mae_scores.std(),
        'mse_mean': -mse_scores.mean(),
        'mse_std': mse_scores.std(),
        'cv_strategy': cv_name,
        'n_evaluations': len(r2_scores)
    }
    
    return results


def plot_enhanced_diagnostics(model, X_train, X_test, y_train, y_test, y_pred, cv_results):
    """Gráficos de diagnóstico mejorados"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Diagnóstico Completo del Modelo', fontsize=16, fontweight='bold')
    
    # 1. Real vs Predicho mejorado
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred, alpha=0.7, s=80, color='steelblue', edgecolors='black')
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Línea Perfecta')
    
    # Intervalo de confianza
    margin = 0.1 * (max_val - min_val)
    ax1.fill_between([min_val, max_val], 
                     [min_val - margin, max_val - margin],
                     [min_val + margin, max_val + margin], 
                     alpha=0.2, color='red', label='±10% Margen')
    
    ax1.set_xlabel('Valores Reales')
    ax1.set_ylabel('Valores Predichos')
    ax1.set_title('Real vs Predicho')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Distribución de errores relativos
    ax2 = axes[0, 1]
    relative_errors = np.abs((y_test - y_pred) / y_test) * 100
    ax2.hist(relative_errors, bins=10, alpha=0.7, color='orange', edgecolor='black')
    ax2.axvline(relative_errors.mean(), color='red', linestyle='--', 
                label=f'Media: {relative_errors.mean():.1f}%')
    ax2.set_xlabel('Error Relativo (%)')
    ax2.set_ylabel('Frecuencia')
    ax2.set_title('Distribución de Errores Relativos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Residuos vs Orden
    ax3 = axes[1, 0]
    residuals = y_test - y_pred
    ax3.scatter(range(len(residuals)), residuals, alpha=0.7, color='green')
    ax3.axhline(y=0, color='red', linestyle='--')
    ax3.set_xlabel('Índice de la Muestra')
    ax3.set_ylabel('Residuos')
    ax3.set_title('Residuos vs Orden de Muestra')
    ax3.grid(True, alpha=0.3)
    
    # 4. Métricas de validación cruzada
    ax4 = axes[1, 1]
    metrics = ['R²', 'MAE', 'RMSE']
    means = [cv_results['r2_mean'], cv_results['mae_mean'], np.sqrt(cv_results['mse_mean'])]
    stds = [cv_results['r2_std'], cv_results['mae_std'], np.sqrt(cv_results['mse_std'])]
    
    bars = ax4.bar(metrics, means, yerr=stds, capsize=5, alpha=0.7, 
                   color=['blue', 'orange', 'green'])
    ax4.set_title(f'Validación Cruzada ({cv_results["cv_strategy"]})')
    ax4.set_ylabel('Valor de la Métrica')
    ax4.grid(True, alpha=0.3)
    
    # Añadir valores en las barras
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + std,
                f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Ingeniería de características mejorada"""
    df_eng = df.copy()
    
    # Interacciones importantes para agricultura
    df_eng['Precipitacion_Temperatura'] = df_eng['Precipitacion'] * df_eng['Temperatura']
    df_eng['Humedad_Temperatura'] = df_eng['Humedad'] * df_eng['Temperatura']
    df_eng['Superficie_Precipitacion'] = df_eng['Superficie'] * df_eng['Precipitacion'] / 1000
    
    # Variables derivadas
    df_eng['Indice_Sequia'] = df_eng['Temperatura'] / (df_eng['Precipitacion'] / 1000 + 1)
    df_eng['Productividad_Potencial'] = df_eng['Superficie'] * df_eng['Humedad'] / 100
    
    # Tendencia temporal (años desde el inicio)
    df_eng['Tendencia_Temporal'] = df_eng['Año'] - df_eng['Año'].min()
    
    return df_eng


def main():
    csv_path = "datos.csv"
    
    try:
        df = load_and_prepare_data(csv_path)
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        return
    
    print(f"\n[INFO] Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
    dataset_size = len(df)
    
    # Manejo de outliers
    if dataset_size > 20:
        df_clean, removed = detect_and_handle_outliers(df, method='iqr')
    else:
        df_clean, removed = df.copy(), 0
        print("[INFO] Dataset muy pequeño: no se removieron outliers")
    
    # Ingeniería de características (solo para datasets medianos/grandes)
    if dataset_size >= 30:
        print("[INFO] Aplicando ingeniería de características...")
        df_eng = feature_engineering(df_clean)
        # Seleccionar las mejores características
        X_features = df_eng.drop(columns=[TARGET])
        y_target = df_eng[TARGET]
        
        # Selección automática de características
        selector = SelectKBest(score_func=f_regression, k=min(8, X_features.shape[1]))
        X_selected = selector.fit_transform(X_features, y_target)
        selected_features = X_features.columns[selector.get_support()].tolist()
        print(f"[INFO] Características seleccionadas: {selected_features}")
        
        X = pd.DataFrame(X_selected, columns=selected_features, index=X_features.index)
    else:
        # Para datasets pequeños, usar solo características originales
        X = df_clean[ALL_FEATURES].copy()
        y_target = df_clean[TARGET].copy()
        print("[INFO] Usando características originales (dataset pequeño)")
    
    y = y_target
    
    print(f"[INFO] Estadísticas del dataset limpio:")
    print(df_clean[ALL_FEATURES + [TARGET]].describe().round(2))
    
    # División train/test adaptativa
    if dataset_size < 20:
        test_size = 0.1  # Dejar más datos para entrenamiento
    elif dataset_size < 50:
        test_size = 0.2
    else:
        test_size = 0.3
        
    print(f"[INFO] División train/test: {1-test_size:.1%}/{test_size:.1%}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Crear y entrenar modelo ensemble
    print("[INFO] Creando modelo ensemble adaptativo...")
    model = create_ensemble_model(X_train, y_train, dataset_size)
    model.fit(X_train, y_train)
    
    # Evaluación con validación cruzada
    cv_results = robust_model_evaluation(model, X_train, y_train, dataset_size)
    
    # Predicciones
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Métricas finales
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    mse_test = mean_squared_error(y_test, y_pred_test)
    
    # Resultados mejorados
    print("\n" + "="*80)
    print("RESULTADOS DEL MODELO ENSEMBLE MEJORADO")
    print("="*80)
    print(f"Tamaño del dataset: {dataset_size} filas")
    print(f"Outliers removidos: {removed}")
    print(f"Estrategia de validación: {cv_results['cv_strategy']}")
    print("\nVALIDACIÓN CRUZADA:")
    print(f"  R² promedio: {cv_results['r2_mean']:0.4f} ± {cv_results['r2_std']:0.4f}")
    print(f"  R² rango: [{cv_results['r2_min']:0.4f}, {cv_results['r2_max']:0.4f}]")
    print(f"  MAE promedio: {cv_results['mae_mean']:0.2f} ± {cv_results['mae_std']:0.2f}")
    print(f"  RMSE promedio: {np.sqrt(cv_results['mse_mean']):0.2f} ± {np.sqrt(cv_results['mse_std']):0.2f}")
    print(f"  Evaluaciones totales: {cv_results['n_evaluations']}")
    print("\nTEST FINAL:")
    print(f"  R² test: {r2_test:0.4f}")
    print(f"  MAE test: {mae_test:0.2f}")
    print(f"  RMSE test: {np.sqrt(mse_test):0.2f}")
    
    # Interpretación simplificada
    if dataset_size < 30:
        if r2_test > 0.6:
            print("BUENO: El test final muestra buen desempeño")
        elif r2_test > 0.3:
            print("REGULAR: Desempeño moderado en el test final")
        else:
            print("MALO: Mal desempeño en el test final")
    else:
        if cv_results['r2_mean'] > 0.7:
            print("EXCELENTE: Muy buen desempeño")
        elif cv_results['r2_mean'] > 0.5:
            print("BUENO: Desempeño aceptable")
        elif cv_results['r2_mean'] > 0.3:
            print("REGULAR: Desempeño limitado")
        else:
            print("MALO: Necesita más datos")
    
    print("="*80)
    print("="*80)
    print("PREDICCIÓN PERSONALIZABLE")
    print("="*80)
    
    # Escenario personalizable
    mi_escenario = pd.DataFrame([{
        "Año": 2025,
        "Precipitacion": 22500,  # mm anuales
        "Temperatura": 22.0,     # °C promedio
        "Humedad": 70,           # % promedio
        "Superficie": 3633845    # hectáreas
    }])
    
    mi_prediccion = model.predict(mi_escenario)[0]
    
    print("TU ESCENARIO PERSONALIZADO:")
    print(f"  Año: {mi_escenario['Año'].iloc[0]}")
    print(f"  Precipitación: {mi_escenario['Precipitacion'].iloc[0]:,.0f} mm")
    print(f"  Temperatura: {mi_escenario['Temperatura'].iloc[0]:.1f} °C")
    print(f"  Humedad: {mi_escenario['Humedad'].iloc[0]:.0f} %")
    print(f"  Superficie: {mi_escenario['Superficie'].iloc[0]:,.0f} hectáreas")
    print("RESULTADO:")
    print(f" PRODUCCIÓN ESTIMADA: {mi_prediccion:,.0f} TONELADAS")
    print(f" Rango esperado (±20%): {mi_prediccion*0.8:,.0f} - {mi_prediccion*1.2:,.0f} toneladas")


if __name__ == "__main__":
    main()