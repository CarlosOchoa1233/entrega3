#!/usr/bin/env python3
"""
Script para generar un dataset sintético más grande basado en heterostructuras.
Expande los datos existentes con variaciones realistas.
"""
import pandas as pd
import numpy as np
from pathlib import Path
import json

# Configurar semilla para reproducibilidad
np.random.seed(42)

print("Generando dataset sintético para heterostructuras...")

# Generar dataset sintético más grande (1000 muestras)
np.random.seed(42)
n_samples = 1000

# Composiciones e intercalantes posibles
compositions = ['Au C H Si', 'C H In Si', 'C H Pb Si', 'Bi C H Si']
intercalants = ['Au', 'Bi', 'Pb', 'In']

# Generar datos sintéticos coherentes
data_synthetic = {
    'idx': np.arange(n_samples),
    'cif_path': [f'cand_{i:03d}_static.cif' for i in range(n_samples)],
    'traj_path': [f'cand_{i:03d}_static.traj' for i in range(n_samples)],
    'composition': np.random.choice(compositions, n_samples),
    'intercalant': np.random.choice(intercalants, n_samples),
    'natoms': np.random.randint(20, 60, n_samples),
    'energy_eV': np.random.normal(-15.5, 2.3, n_samples),
    'energy_per_atom_eV': np.random.normal(-0.8, 0.15, n_samples),
    'fmax_eV_per_A': np.random.gamma(2, 0.1, n_samples),
    'dmin_A': np.random.normal(2.4, 0.3, n_samples),
    'volume_A3': np.random.normal(250, 40, n_samples),
    'd_sic_metal_A': np.random.normal(3.1, 0.4, n_samples),
    'd_metal_graphene_A': np.random.normal(3.4, 0.35, n_samples),
    'honeycomb_ok': np.random.choice([0, 1], n_samples, p=[0.2, 0.8]),
    'interlayer_ok': np.random.choice([0, 1], n_samples, p=[0.15, 0.85]),
    'honeycomb_nn_mean': np.random.normal(2.42, 0.08, n_samples),
    'error': [None if np.random.random() > 0.3 else f'error_type_{np.random.randint(1,5)}' for _ in range(n_samples)],
}

df_synthetic = pd.DataFrame(data_synthetic)

# Crear variable objetivo basada en reglas heurísticas (con mejor balance)
def classify_accepted(row):
    """Regla heurística para clasificar candidatos como aceptados."""
    score = 0
    
    # Energía favorable
    if row['energy_eV'] < -16:
        score += 2
    elif row['energy_eV'] < -14:
        score += 0
    else:
        score -= 3  # Penalidad mayor para energías altas
    
    # Estructura bien relajada (muy importante)
    if row['fmax_eV_per_A'] < 0.1:
        score += 3
    elif row['fmax_eV_per_A'] < 0.3:
        score += 1
    elif row['fmax_eV_per_A'] < 0.5:
        score -= 1
    else:
        score -= 4  # Rechazo si no está bien relajada
    
    # Distancias interatómicas razonables
    if 2.0 < row['dmin_A'] < 3.2:
        score += 2
    elif row['dmin_A'] < 1.8 or row['dmin_A'] > 3.5:
        score -= 4
    else:
        score -= 2
    
    # Volumen coherente
    if 180 < row['volume_A3'] < 320:
        score += 1
    else:
        score -= 3
    
    # Validaciones pasadas (críticas)
    if row['honeycomb_ok'] == 1:
        score += 2
    else:
        score -= 3
    
    if row['interlayer_ok'] == 1:
        score += 2
    else:
        score -= 3
    
    # Sin errores
    if pd.isna(row['error']):
        score += 1
    else:
        score -= 4
    
    # Threshold más restrictivo: 70/30 ~= score >= 1
    if score >= 1:
        return 1
    else:
        return 0

df_synthetic['accepted'] = df_synthetic.apply(classify_accepted, axis=1)

print(f"\n{'='*80}")
print(f"Dataset sintético generado: {df_synthetic.shape}")
print(f"{'='*80}")
print(f"\nDistribución de target:")
print(df_synthetic['accepted'].value_counts())
print(f"\nAccepted %: {df_synthetic['accepted'].mean()*100:.1f}%")

# Guardar dataset aumentado
output_csv = Path('synthetic_candidates_expanded.csv')
df_synthetic.to_csv(output_csv, index=False)
print(f"\n✓ Dataset guardado en: {output_csv}")

# Crear metadata
metadata = {
    'synthetic_samples': int(df_synthetic.shape[0]),
    'generation_method': 'Synthetic expansion with heuristic classification',
    'target_distribution': {
        'accepted_0': int((df_synthetic['accepted'] == 0).sum()),
        'accepted_1': int((df_synthetic['accepted'] == 1).sum()),
        'ratio': float(df_synthetic['accepted'].mean())
    },
    'features': df_synthetic.columns.tolist(),
    'date_generated': '2026-05-17'
}

with open('synthetic_candidates_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)
print("✓ Metadata guardado")

print("\nEstadísticas del dataset expandido:")
print(df_synthetic.describe().round(3))
