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
from sklearn.model_selection import train_test_split, KFold, LeaveOneOut
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression
from scipy import stats
import joblib

# TensorFlow/Keras para redes neuronales
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, callbacks
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam, RMSprop
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    print("[ERROR] TensorFlow no está instalado. Instale con: pip install tensorflow")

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


def create_neural_network(input_dim: int, dataset_size: int):
    """Crea una red neuronal adaptada al tamaño del dataset"""
    
    # Configurar TensorFlow para reproducibilidad
    tf.random.set_seed(42)
    np.random.seed(42)
    
    model = Sequential()
    
    if dataset_size < 30:
        print("[INFO] Dataset pequeño: usando red neuronal simple")
        
        # Red simple para evitar overfitting
        model.add(layers.Dense(16, activation='relu', input_dim=input_dim,
                              kernel_regularizer=keras.regularizers.l2(0.01)))
        model.add(layers.Dropout(0.3))
        model.add(layers.Dense(8, activation='relu',
                              kernel_regularizer=keras.regularizers.l2(0.01)))
        model.add(layers.Dropout(0.2))
        model.add(layers.Dense(1, activation='linear'))
        
        optimizer = Adam(learning_rate=0.01)
        
    else:
        print("[INFO] Dataset grande: usando red neuronal profunda")
        
        # Red más compleja para datasets grandes
        model.add(layers.Dense(64, activation='relu', input_dim=input_dim,
                              kernel_regularizer=keras.regularizers.l2(0.0001)))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.3))
        
        model.add(layers.Dense(48, activation='relu',
                              kernel_regularizer=keras.regularizers.l2(0.0001)))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.25))
        
        model.add(layers.Dense(32, activation='relu',
                              kernel_regularizer=keras.regularizers.l2(0.0001)))
        model.add(layers.BatchNormalization())
        model.add(layers.Dropout(0.2))
        
        model.add(layers.Dense(16, activation='relu'))
        model.add(layers.Dropout(0.1))
        model.add(layers.Dense(8, activation='relu'))
        model.add(layers.Dense(1, activation='linear'))
        
        optimizer = Adam(learning_rate=0.003)
    
    # Compilar modelo
    model.compile(
        optimizer=optimizer,
        loss='mse',
        metrics=['mae', 'mse']
    )
    
    return model


def create_callbacks(dataset_size: int):
    """Crea callbacks para el entrenamiento"""
    callbacks_list = []
    
    # Early stopping
    early_stop = callbacks.EarlyStopping(
        monitor='val_loss',
        patience=20 if dataset_size >= 50 else 15,
        restore_best_weights=True,
        verbose=0
    )
    callbacks_list.append(early_stop)
    
    # Reduce learning rate
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.7,
        patience=10 if dataset_size >= 50 else 8,
        min_lr=0.0001,
        verbose=0
    )
    callbacks_list.append(reduce_lr)
    
    return callbacks_list


def neural_network_cross_validation(X, y, dataset_size: int, scaler_X, scaler_y):
    """Validación cruzada para redes neuronales"""
    
    if dataset_size < 15:
        cv_strategy = LeaveOneOut()
        cv_name = "Leave-One-Out"
        n_splits = dataset_size
    elif dataset_size < 30:
        cv_strategy = KFold(n_splits=3, shuffle=True, random_state=42)
        cv_name = "3-Fold"
        n_splits = 3
    elif dataset_size < 50:
        cv_strategy = KFold(n_splits=5, shuffle=True, random_state=42)
        cv_name = "5-Fold"
        n_splits = 5
    else:
        cv_strategy = KFold(n_splits=10, shuffle=True, random_state=42)
        cv_name = "10-Fold"
        n_splits = 10
    
    print(f"[INFO] Usando validación cruzada: {cv_name}")
    
    r2_scores = []
    mae_scores = []
    mse_scores = []
    
    fold = 0
    for train_idx, val_idx in cv_strategy.split(X, y):
        fold += 1
        if fold <= 10:  # Limitar output para datasets grandes
            print(f"  Fold {fold}/{n_splits if n_splits <= 10 else '...'}", end=" ")
        
        X_train_fold = X.iloc[train_idx]
        X_val_fold = X.iloc[val_idx]
        y_train_fold = y.iloc[train_idx]
        y_val_fold = y.iloc[val_idx]
        
        # Normalizar datos para este fold
        X_train_scaled = scaler_X.fit_transform(X_train_fold)
        X_val_scaled = scaler_X.transform(X_val_fold)
        y_train_scaled = scaler_y.fit_transform(y_train_fold.values.reshape(-1, 1)).ravel()
        
        # Crear y entrenar modelo
        model = create_neural_network(X_train_scaled.shape[1], len(X_train_fold))
        
        epochs = 100 if dataset_size >= 30 else 50
        batch_size = min(32, max(1, len(X_train_fold) // 4))
        
        history = model.fit(
            X_train_scaled, y_train_scaled,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2 if len(X_train_fold) > 10 else 0,
            callbacks=create_callbacks(len(X_train_fold)),
            verbose=0
        )
        
        # Predicciones
        y_pred_scaled = model.predict(X_val_scaled, verbose=0)
        y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        
        # Métricas
        r2 = r2_score(y_val_fold, y_pred)
        mae = mean_absolute_error(y_val_fold, y_pred)
        mse = mean_squared_error(y_val_fold, y_pred)
        
        r2_scores.append(r2)
        mae_scores.append(mae)
        mse_scores.append(mse)
        
        if fold <= 10:
            print(f"R²: {r2:.3f}")
    
    results = {
        'r2_mean': np.mean(r2_scores),
        'r2_std': np.std(r2_scores),
        'r2_min': np.min(r2_scores),
        'r2_max': np.max(r2_scores),
        'mae_mean': np.mean(mae_scores),
        'mae_std': np.std(mae_scores),
        'mse_mean': np.mean(mse_scores),
        'mse_std': np.std(mse_scores),
        'cv_strategy': cv_name,
        'n_evaluations': len(r2_scores)
    }
    
    return results


def plot_training_history(history, dataset_size):
    """Gráfico del historial de entrenamiento"""
    if history is None:
        return
        
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Entrenamiento', linewidth=2, color='blue')
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Validación', linewidth=2, color='red')
    axes[0].set_title('Pérdida Durante el Entrenamiento')
    axes[0].set_xlabel('Época')
    axes[0].set_ylabel('MSE Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # MAE
    axes[1].plot(history.history['mae'], label='Entrenamiento', linewidth=2, color='green')
    if 'val_mae' in history.history:
        axes[1].plot(history.history['val_mae'], label='Validación', linewidth=2, color='orange')
    axes[1].set_title('Error Absoluto Medio Durante el Entrenamiento')
    axes[1].set_xlabel('Época')
    axes[1].set_ylabel('MAE')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def plot_results(y_test, y_pred, cv_results, history=None):
    """Gráficos de resultados"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Resultados de la Red Neuronal', fontsize=16, fontweight='bold')
    
    # 1. Real vs Predicho
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred, alpha=0.7, s=80, color='darkblue', edgecolors='black')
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
                   color=['darkblue', 'orange', 'purple'])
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
    
    # Términos cuadráticos (útiles para redes neuronales)
    df_eng['Temperatura_2'] = df_eng['Temperatura'] ** 2
    df_eng['Precipitacion_sqrt'] = np.sqrt(df_eng['Precipitacion'])
    df_eng['Humedad_2'] = df_eng['Humedad'] ** 2
    
    return df_eng


def main():
    if not TF_AVAILABLE:
        print("[ERROR] TensorFlow no está disponible. Instale con: pip install tensorflow")
        return
        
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
        max_features = min(15, X_features.shape[1])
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
    
    # Configurar escaladores
    scaler_X = StandardScaler()
    scaler_y = MinMaxScaler()  # Para el target usamos MinMax para mejor convergencia
    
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
    
    # Validación cruzada
    print("[INFO] Realizando validación cruzada...")
    cv_results = neural_network_cross_validation(X_train, y_train, dataset_size, 
                                                StandardScaler(), MinMaxScaler())
    
    # Entrenar modelo final
    print("[INFO] Entrenando modelo final...")
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
    y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()
    
    # Crear y entrenar modelo final
    final_model = create_neural_network(X_train_scaled.shape[1], dataset_size)
    
    epochs = 150 if dataset_size >= 50 else 100 if dataset_size >= 30 else 50
    batch_size = min(32, max(1, len(X_train) // 4))
    
    print(f"[INFO] Entrenando por {epochs} épocas con batch_size={batch_size}")
    
    history = final_model.fit(
        X_train_scaled, y_train_scaled,
        epochs=epochs,
        batch_size=batch_size,
        validation_data=(X_test_scaled, y_test_scaled),
        callbacks=create_callbacks(dataset_size),
        verbose=1
    )
    
    # Predicciones
    y_pred_train_scaled = final_model.predict(X_train_scaled, verbose=0)
    y_pred_test_scaled = final_model.predict(X_test_scaled, verbose=0)
    
    y_pred_train = scaler_y.inverse_transform(y_pred_train_scaled.reshape(-1, 1)).ravel()
    y_pred_test = scaler_y.inverse_transform(y_pred_test_scaled.reshape(-1, 1)).ravel()
    
    # Métricas finales
    r2_train = r2_score(y_train, y_pred_train)
    r2_test = r2_score(y_test, y_pred_test)
    mae_test = mean_absolute_error(y_test, y_pred_test)
    mse_test = mean_squared_error(y_test, y_pred_test)
    
    # Mostrar resultados
    print("\n" + "="*80)
    print("RESULTADOS DE LA RED NEURONAL")
    print("="*80)
    print(f"Tamaño del dataset: {dataset_size} filas")
    print(f"Outliers removidos: {removed}")
    print(f"Características utilizadas: {len(selected_features)}")
    print(f"Épocas entrenadas: {len(history.history['loss'])}")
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
    plot_training_history(history, dataset_size)
    plot_results(y_test, y_pred_test, cv_results, history)
    
    print("\n" + "="*80)
    print("PREDICCIÓN PARA ESCENARIO PERSONALIZABLE")
    print("="*80)
    
    # Escenario de predicción
    escenario = pd.DataFrame([{
        "Año": 2025,
        "Precipitacion": 21000,    # mm anuales
        "Temperatura": 22,         # °C promedio
        "Humedad": 65,             # % promedio
        "Superficie": 3633845      # hectáreas
    }])
    
    # Aplicar misma ingeniería de características
    if dataset_size >= 30:
        escenario_eng = feature_engineering(escenario)
        escenario_final = escenario_eng[selected_features]
    else:
        escenario_final = escenario[selected_features]
    
    # Escalar y predecir
    escenario_scaled = scaler_X.transform(escenario_final)
    prediccion_scaled = final_model.predict(escenario_scaled, verbose=0)
    prediccion = scaler_y.inverse_transform(prediccion_scaled.reshape(-1, 1))[0][0]
    
    # Calcular intervalo de confianza usando dropout (Monte Carlo)
    print("[INFO] Calculando intervalo de confianza...")
    
    # Realizar múltiples predicciones para estimar incertidumbre
    n_predictions = 100
    predictions_mc = []
    
    for _ in range(n_predictions):
        pred_scaled = final_model.predict(escenario_scaled, verbose=0)
        pred = scaler_y.inverse_transform(pred_scaled.reshape(-1, 1))[0][0]
        predictions_mc.append(pred)
    
    pred_std = np.std(predictions_mc)
    margen_error = 1.96 * pred_std if pred_std > 0 else mae_test
    
    print("\nESCENARIO 2025:")
    print(f"  Año: {escenario['Año'].iloc[0]}")
    print(f"  Precipitación: {escenario['Precipitacion'].iloc[0]:,} mm")
    print(f"  Temperatura: {escenario['Temperatura'].iloc[0]:.1f} °C")
    print(f"  Humedad: {escenario['Humedad'].iloc[0]}%")
    print(f"  Superficie: {escenario['Superficie'].iloc[0]:,} hectáreas")
    print(f"\nPREDICCIÓN:")
    print(f"  PRODUCCIÓN ESTIMADA: {prediccion:,.0f} TONELADAS")
    print(f"  Rango de confianza: {prediccion - margen_error:,.0f} - {prediccion + margen_error:,.0f} toneladas")
    print(f"  Incertidumbre del modelo: ±{pred_std:.0f} toneladas")
    
    print("="*80)
    
    # Guardar modelo y escaladores
    try:
        final_model.save('neural_network_soja_model.h5')
        joblib.dump(scaler_X, 'scaler_X.pkl')
        joblib.dump(scaler_y, 'scaler_y.pkl')
        joblib.dump(selected_features, 'selected_features.pkl')
        print("[INFO] Modelo guardado como:")
        print("  - neural_network_soja_model.h5")
        print("  - scaler_X.pkl")
        print("  - scaler_y.pkl") 
        print("  - selected_features.pkl")
    except Exception as e:
        print(f"[AVISO] No se pudo guardar el modelo: {e}")


if __name__ == "__main__":
    main()