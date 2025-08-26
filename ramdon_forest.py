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
from sklearn.model_selection import (train_test_split, cross_val_score, KFold, LeaveOneOut)
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, VotingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression
from scipy import stats
import joblib

# Configurar estilo de gráficos
plt.style.use('default')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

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
    """Carga y prepara los datos"""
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
    """Detecta y maneja outliers"""
    original_size = len(df)
    
    if method == 'iqr':
        Q1 = df[TARGET].quantile(0.25)
        Q3 = df[TARGET].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers_mask = (df[TARGET] < lower_bound) | (df[TARGET] > upper_bound)
        df_clean = df[~outliers_mask].copy()
        
    elif method == 'zscore':
        z_scores = np.abs(stats.zscore(df[TARGET]))
        df_clean = df[z_scores < 3].copy()
        
    else:  # 'none'
        df_clean = df.copy()
    
    removed = original_size - len(df_clean)
    if removed > 0:
        print(f"[INFO] Se removieron {removed} outliers usando método '{method}'")
    
    return df_clean, removed


def create_random_forest_ensemble(X_train, y_train, dataset_size: int):
    """Crea un ensemble de Random Forest adaptado al tamaño del dataset"""
    
    if dataset_size < 30:
        print("[INFO] Dataset pequeño: usando Random Forest conservador")
        
        rf_basic = RandomForestRegressor(
            n_estimators=50,
            max_depth=5,
            min_samples_split=5,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        
        et_conservative = ExtraTreesRegressor(
            n_estimators=30,
            max_depth=6,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=123,
            n_jobs=-1
        )
        
        ridge = Ridge(alpha=5.0)
        
        ensemble = VotingRegressor([
            ('rf_basic', rf_basic),
            ('et_conservative', et_conservative),
            ('ridge', ridge)
        ])
        
    elif dataset_size < 50:
        print("[INFO] Dataset mediano: usando Random Forest estándar")
        
        rf_standard = RandomForestRegressor(
            n_estimators=100,
            max_depth=8,
            min_samples_split=4,
            min_samples_leaf=2,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        
        et_aggressive = ExtraTreesRegressor(
            n_estimators=80,
            max_depth=10,
            min_samples_split=3,
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=123,
            n_jobs=-1
        )
        
        dt_simple = DecisionTreeRegressor(
            max_depth=12,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=456
        )
        
        ensemble = VotingRegressor([
            ('rf_standard', rf_standard),
            ('et_aggressive', et_aggressive),
            ('dt_simple', dt_simple)
        ])
        
    else:
        print("[INFO] Dataset grande: usando Random Forest complejo")
        
        rf_large = RandomForestRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )
        
        et_complex = ExtraTreesRegressor(
            n_estimators=150,
            max_depth=18,
            min_samples_split=2,
            min_samples_leaf=1,
            max_features='log2',
            random_state=123,
            n_jobs=-1
        )
        
        rf_max_features = RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_split=3,
            min_samples_leaf=1,
            max_features=None,
            random_state=456,
            n_jobs=-1
        )
        
        ensemble = VotingRegressor([
            ('rf_large', rf_large),
            ('et_complex', et_complex),
            ('rf_max_features', rf_max_features)
        ])
    
    return ensemble


def robust_model_evaluation(model, X, y, dataset_size: int):
    """Evaluación robusta del modelo"""
    
    if dataset_size < 15:
        cv_strategy = LeaveOneOut()
        cv_name = "Leave-One-Out"
    elif dataset_size < 30:
        cv_strategy = KFold(n_splits=3, shuffle=True, random_state=42)
        cv_name = "3-Fold"
    elif dataset_size < 50:
        cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_name = "5-Fold"
    else:
        cv_strategy = KFold(n_splits=10, shuffle=True, random_state=42)
        cv_name = "10-Fold"
    
    print(f"[INFO] Usando validación cruzada: {cv_name}")
    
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


def analyze_feature_importance(model, feature_names):
    """Analiza la importancia de las características"""
    print("\n" + "="*60)
    print("ANÁLISIS DE IMPORTANCIA DE CARACTERÍSTICAS")
    print("="*60)
    
    importances = []
    for name, estimator in model.named_estimators_.items():
        if hasattr(estimator, 'feature_importances_'):
            importances.append(estimator.feature_importances_)
    
    if importances:
        avg_importance = np.mean(importances, axis=0)
        std_importance = np.std(importances, axis=0)
        
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': avg_importance,
            'Std': std_importance
        }).sort_values('Importance', ascending=False)
        
        print("\nIMPORTANCIA DE CARACTERÍSTICAS:")
        for _, row in importance_df.iterrows():
            print(f"  {row['Feature']:20} : {row['Importance']:6.4f} ± {row['Std']:6.4f}")
        
        # Gráfico de importancia
        plt.figure(figsize=(10, 6))
        plt.bar(importance_df['Feature'], importance_df['Importance'], 
               yerr=importance_df['Std'], capsize=5, alpha=0.7, color='forestgreen')
        plt.xlabel('Características')
        plt.ylabel('Importancia')
        plt.title('Importancia de Características - Random Forest')
        plt.xticks(rotation=45)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        return importance_df
    else:
        print("No se encontraron estimadores con importancia de características")
        return None


def plot_results(y_test, y_pred, cv_results):
    """Gráficos de resultados"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Resultados del Modelo Random Forest', fontsize=16, fontweight='bold')
    
    # 1. Real vs Predicho
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred, alpha=0.7, s=80, color='forestgreen', edgecolors='black')
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Línea Perfecta')
    ax1.set_xlabel('Valores Reales')
    ax1.set_ylabel('Valores Predichos')
    ax1.set_title('Real vs Predicho')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Distribución de errores
    ax2 = axes[0, 1]
    residuals = y_test - y_pred
    ax2.hist(residuals, bins=10, alpha=0.7, color='orange', edgecolor='black')
    ax2.axvline(residuals.mean(), color='red', linestyle='--', label=f'Media: {residuals.mean():.0f}')
    ax2.set_xlabel('Residuos')
    ax2.set_ylabel('Frecuencia')
    ax2.set_title('Distribución de Residuos')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Residuos vs Predicciones
    ax3 = axes[1, 0]
    ax3.scatter(y_pred, residuals, alpha=0.7, color='purple')
    ax3.axhline(y=0, color='red', linestyle='--')
    ax3.set_xlabel('Valores Predichos')
    ax3.set_ylabel('Residuos')
    ax3.set_title('Residuos vs Predicciones')
    ax3.grid(True, alpha=0.3)
    
    # 4. Métricas de validación cruzada
    ax4 = axes[1, 1]
    metrics = ['R²', 'MAE', 'RMSE']
    means = [cv_results['r2_mean'], cv_results['mae_mean'], np.sqrt(cv_results['mse_mean'])]
    stds = [cv_results['r2_std'], cv_results['mae_std'], np.sqrt(cv_results['mse_std'])]
    
    bars = ax4.bar(metrics, means, yerr=stds, capsize=5, alpha=0.7, 
                   color=['forestgreen', 'orange', 'purple'])
    ax4.set_title(f'Validación Cruzada ({cv_results["cv_strategy"]})')
    ax4.set_ylabel('Valor de la Métrica')
    ax4.grid(True, alpha=0.3)
    
    for bar, mean, std in zip(bars, means, stds):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + std,
                f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.show()


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Ingeniería de características para agricultura"""
    df_eng = df.copy()
    
    # Interacciones importantes
    df_eng['Precipitacion_Temperatura'] = df_eng['Precipitacion'] * df_eng['Temperatura']
    df_eng['Humedad_Temperatura'] = df_eng['Humedad'] * df_eng['Temperatura']
    df_eng['Superficie_Precipitacion'] = df_eng['Superficie'] * df_eng['Precipitacion'] / 1000
    
    # Variables derivadas
    df_eng['Indice_Sequia'] = df_eng['Temperatura'] / (df_eng['Precipitacion'] / 1000 + 1)
    df_eng['Productividad_Potencial'] = df_eng['Superficie'] * df_eng['Humedad'] / 100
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
        print("[INFO] Dataset pequeño: no se removieron outliers")
    
    # Ingeniería de características
    if dataset_size >= 30:
        print("[INFO] Aplicando ingeniería de características...")
        df_eng = feature_engineering(df_clean)
        X_features = df_eng.drop(columns=[TARGET])
        y_target = df_eng[TARGET]
        
        # Selección de características
        max_features = min(10, X_features.shape[1])
        selector = SelectKBest(score_func=f_regression, k=max_features)
        X_selected = selector.fit_transform(X_features, y_target)
        selected_features = X_features.columns[selector.get_support()].tolist()
        print(f"[INFO] Características seleccionadas: {selected_features}")
        
        X = pd.DataFrame(X_selected, columns=selected_features, index=X_features.index)
    else:
        X = df_clean[ALL_FEATURES].copy()
        y_target = df_clean[TARGET].copy()
        selected_features = ALL_FEATURES.copy()
        print("[INFO] Usando características originales")
    
    y = y_target
    
    print(f"\n[INFO] Estadísticas del dataset:")
    print(df_clean[ALL_FEATURES + [TARGET]].describe().round(2))
    
    # División train/test
    if dataset_size < 20:
        test_size = 0.2
    elif dataset_size < 50:
        test_size = 0.25
    else:
        test_size = 0.3
        
    print(f"[INFO] División train/test: {1-test_size:.1%}/{test_size:.1%}")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    
    # Crear y entrenar modelo
    print("[INFO] Creando modelo Random Forest...")
    model = create_random_forest_ensemble(X_train, y_train, dataset_size)
    model.fit(X_train, y_train)
    
    # Evaluación con validación cruzada
    cv_results = robust_model_evaluation(model, X_train, y_train, dataset_size)
    
    # Predicciones
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    # Análisis de importancia
    importance_df = analyze_feature_importance(model, selected_features)
    
    # Métricas finales
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    mse_test = mean_squared_error(y_test, y_pred_test)
    
    # Mostrar resultados
    print("\n" + "="*80)
    print("RESULTADOS DEL MODELO RANDOM FOREST")
    print("="*80)
    print(f"Tamaño del dataset: {dataset_size} filas")
    print(f"Outliers removidos: {removed}")
    print(f"Características utilizadas: {len(selected_features)}")
    print(f"\nVALIDACIÓN CRUZADA ({cv_results['cv_strategy']}):")
    print(f"  R² promedio: {cv_results['r2_mean']:0.4f} ± {cv_results['r2_std']:0.4f}")
    print(f"  MAE promedio: {cv_results['mae_mean']:0.2f} ± {cv_results['mae_std']:0.2f}")
    print(f"  RMSE promedio: {np.sqrt(cv_results['mse_mean']):0.2f}")
    print(f"\nTEST FINAL:")
    print(f"  R² test: {r2_test:0.4f}")
    print(f"  MAE test: {mae_test:0.2f}")
    print(f"  RMSE test: {np.sqrt(mse_test):0.2f}")
    
    # Evaluación del modelo
    overfitting = r2_train - r2_test
    if r2_test > 0.7 and overfitting < 0.15:
        print("\n✓ EXCELENTE: Muy buen desempeño y generalización")
    elif r2_test > 0.5 and overfitting < 0.25:
        print("\n✓ BUENO: Desempeño aceptable")
    elif r2_test > 0.3:
        print("\n⚠ REGULAR: Desempeño limitado")
    else:
        print("\n✗ MALO: Bajo desempeño")
    
    # Mostrar gráficos
    plot_results(y_test, y_pred_test, cv_results)
    
    print("\n" + "="*80)
    print("PREDICCIÓN PARA ESCENARIO PERSONALIZABLE")
    print("="*80)
    
    # Escenario de predicción
    escenario = pd.DataFrame([{
        "Año": 2025,
        "Precipitacion": 21000,    # mm anuales
        "Temperatura": 22,     # °C promedio
        "Humedad": 65,           # % promedio
        "Superficie": 3633845    # hectáreas
    }])
    
    # Aplicar misma ingeniería de características
    if dataset_size >= 30:
        escenario_eng = feature_engineering(escenario)
        escenario_final = escenario_eng[selected_features]
    else:
        escenario_final = escenario[selected_features]
    
    prediccion = model.predict(escenario_final)[0]
    
    # Calcular intervalo de confianza
    predictions_individual = []
    for name, estimator in model.named_estimators_.items():
        if hasattr(estimator, 'predict'):
            try:
                pred_ind = estimator.predict(escenario_final)[0]
                predictions_individual.append(pred_ind)
            except:
                pass
    
    if len(predictions_individual) > 1:
        pred_std = np.std(predictions_individual)
        margen_error = 1.96 * pred_std
    else:
        margen_error = mae_test
    
    print("\nESCENARIO 2025:")
    print(f"  Año: {escenario['Año'].iloc[0]}")
    print(f"  Precipitación: {escenario['Precipitacion'].iloc[0]:,} mm")
    print(f"  Temperatura: {escenario['Temperatura'].iloc[0]:.1f} °C")
    print(f"  Humedad: {escenario['Humedad'].iloc[0]}%")
    print(f"  Superficie: {escenario['Superficie'].iloc[0]:,} hectáreas")
    print(f"\nPREDICCIÓN:")
    print(f"  PRODUCCIÓN ESTIMADA: {prediccion:,.0f} TONELADAS")
    print(f"  Rango de confianza: {prediccion - margen_error:,.0f} - {prediccion + margen_error:,.0f} toneladas")
    
    if importance_df is not None and len(importance_df) > 0:
        print(f"\n  CARACTERÍSTICA MÁS IMPORTANTE: {importance_df.iloc[0]['Feature']}")
    
    print("="*80)
    
    # Guardar modelo
    try:
        joblib.dump(model, 'random_forest_soja_model.pkl')
        print("[INFO] Modelo guardado como 'random_forest_soja_model.pkl'")
    except Exception as e:
        print(f"[AVISO] No se pudo guardar el modelo: {e}")


if __name__ == "__main__":
    main()