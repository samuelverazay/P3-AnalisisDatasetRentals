# Moscow Real Estate | Clustering & MLflow

![Python](https://img.shields.io/badge/Python-3.13-3776AB) ![MLflow](https://img.shields.io/badge/MLflow-3.18.2-0194E2) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E) ![Learning](https://img.shields.io/badge/Learning-Unsupervised-64748b)

Segmentación del mercado secundario de viviendas en venta de Moscú mediante aprendizaje no supervisado, con trazabilidad experimental, caracterización empresarial y recuperación del modelo mediante MLflow.

**48.487 propiedades · 5 algoritmos · 2 segmentos · 640 ejecuciones registradas**

## Contenido

- [Objetivo y datos](#objetivo-y-datos)
- [Metodología](#metodología)
- [Selección del modelo](#selección-del-modelo)
- [Resultados](#resultados)
- [MLflow y reproducibilidad](#mlflow-y-reproducibilidad)
- [Ejecución](#ejecución)
- [Limitaciones](#limitaciones)

## Objetivo y datos

Identificar grupos interpretables de propiedades con características económicas, físicas y de accesibilidad similares, para apoyar la segmentación comercial y el análisis de carteras inmobiliarias. No se busca predecir precios ni identificar categorías previamente etiquetadas.

**Fuente:** [Moscow Real Estate Sales and Rentals (2020–2026), Kaggle](https://www.kaggle.com/datasets/sergionefedov/moscow-real-estate-sales-and-rentals-20202026).

El análisis se concentra en el mercado secundario de venta, entre enero de 2020 y abril de 2026. De 50.000 registros originales se conservaron 48.487 (96,974 %) tras los controles de calidad. Los alquileres y las nuevas construcciones no forman parte de la población entrenada.

## Metodología

El flujo sigue las etapas de CRISP-DM: comprensión del negocio y los datos, preparación, modelado, evaluación y preparación para su utilización.

```mermaid
flowchart LR
 A[Negocio y datos] --> B[EDA y limpieza]
 B --> C[Ingeniería de características]
 C --> D[Preprocesamiento]
 D --> E[Experimentación]
 E --> F[Estabilidad y perfiles]
 F --> G[Pipeline C11]
 G --> H[MLflow Registry y respaldo]
```

Se evaluaron tres escenarios de características y dos estrategias de escalado, con cinco familias de algoritmos: K-Means, MiniBatch K-Means, Gaussian Mixture, DBSCAN y HDBSCAN. PCA se utilizó para exploración, no para entrenar el modelo definitivo.

La experimentación sistemática comprendió 591 configuraciones completadas (162 de centroides, 216 GMM y 213 de densidad). El historial completo incluye también pruebas piloto, evaluaciones de estabilidad, registros finales y ejecuciones fallidas.

### Variables del modelo definitivo

| Entrada | Significado | Transformación |
|---|---|---|
| `price_temporal_index` | Precio por m² dividido por la mediana mensual del mercado | log + RobustScaler |
| `total_area` | Superficie total (m²) | log1p + RobustScaler |
| `to_center_km` | Distancia al centro (km) | log1p + RobustScaler |
| `metro_distance_min` | Tiempo de acceso al metro (min) | log1p + RobustScaler |
| `building_age` | Año de publicación menos año de construcción | RobustScaler |

La normalización temporal utiliza 76 referencias mensuales. No equivale a un ajuste oficial por inflación.

## Selección del modelo

| Candidato | Algoritmo | Configuración | ARI global | Grupo minoritario | Score multicriterio |
|---|---|---|---:|---:|---:|
| C02 | K-Means | C_Contextual_robust | 0,9928 | 47,78 % | 0,9702 |
| C07 | K-Means | A_Basico_robust | 0,9835 | 43,93 % | 0,9508 |
| **C11** | **Gaussian Mixture** | **A_Basico_robust** | **0,9936** | **17,80 %** | **0,8918** |
| C13 | Gaussian Mixture | B_Integral_standard | 0,9930 | 11,62 % | 0,8796 |

C11 fue seleccionado por su estabilidad, simplicidad, pertenencia probabilística y cobertura comercial. C02 lideró el ranking multicriterio, pero ese ranking no representa una función de utilidad empresarial validada. C13 obtuvo mejor separación en los espacios comunes de evaluación, aunque delimitó un segmento periférico más reducido. C11 ofrece una segmentación más amplia de dicho mercado.

DBSCAN y HDBSCAN no cumplieron los criterios de viabilidad empresarial en las configuraciones evaluadas, debido al desequilibrio de grupos o a la pérdida de cobertura por ruido.

### Configuración final

`GaussianMixture(n_components=2, covariance_type="diag", n_init=3, max_iter=200, random_state=42, reg_covar=1e-6, tol=0.001, init_params="kmeans")`

El estimador convergió en 30 iteraciones. El pipeline integra el preprocesador ajustado y el estimador entrenado, sin reentrenamiento durante su registro definitivo.

## Resultados

| Métrica | Resultado | Interpretación |
|---|---:|---|
| Silhouette | 0,353721 | Separación moderada; muestra de 5.000 observaciones |
| Davies–Bouldin | 0,959886 | Menor es preferible en un espacio comparable |
| Calinski–Harabasz | 24.490,922383 | Dispersión relativa entre y dentro de grupos |
| AIC | 515.292,674937 | Criterio de información |
| BIC | 515.477,245008 | Criterio de información penalizado por complejidad |
| ARI global de estabilidad | 0,993621 | Alta concordancia entre particiones |
| ARI medio entre semillas | 0,999698 | Estabilidad ante inicializaciones |
| ARI medio entre submuestras | 0,987544 | Estabilidad ante remuestreo |
| Cobertura | 100 % | Todas las observaciones reciben una asignación |
| Probabilidad máxima media | 97,22 % | Pertenencia estimada por el modelo |
| Alta pertenencia (>0,90) | 91,24 % | Asignaciones con alta pertenencia |
| Asignaciones inciertas (<0,60) | 1,47 % | Casos sugeridos para revisión |

Las métricas internas calculadas en espacios de entrenamiento distintos no deben compararse directamente. Las probabilidades de pertenencia no son probabilidades calibradas de acierto.

### Caracterización empresarial

| Indicador (medianas salvo cantidad y participación) | Cluster 0: periférico económico | Cluster 1: urbano de mayor valor |
|---|---:|---:|
| Propiedades | 8.633 | 39.854 |
| Participación | 17,80 % | 82,20 % |
| Precio (RUB) | 4.945.000 | 12.616.000 |
| Precio por m² (RUB) | 76.900 | 190.400 |
| Superficie (m²) | 65,10 | 65,20 |
| Habitaciones | 2 | 2 |
| Antigüedad (años) | 36 | 34 |
| Distancia al centro (km) | 32,59 | 11,86 |
| Tiempo al metro (min) | 132 | 32 |

La diferenciación económica y territorial predomina sobre la superficie. El precio mediano del segmento urbano es aproximadamente 2,55 veces el del periférico. La participación anual del grupo periférico osciló entre 17,41 % y 18,10 % durante el período observado.

**Aplicaciones:** segmentar campañas comerciales, organizar carteras, contextualizar precios y accesibilidad, y revisar propiedades de pertenencia ambigua. No constituye un sistema de tasación.

## MLflow y reproducibilidad

| Elemento | Identificador / resultado |
|---|---|
| Experimento | `Moscow_Real_Estate_Clustering` |
| Ejecuciones | 640: 633 FINISHED y 7 FAILED |
| Run definitivo | `C11_GaussianMixture_Modelo_Final` |
| Run ID | `d30dbb5751fa4e94a553e40a39218d29` |
| Logged Model | `pipeline_clustering_C11` |
| Model URI | `models:/m-772f104410634945b83e35c634aa0e19` |
| Model Registry | `Moscow_Real_Estate_Clustering_C11`, versión 1 |
| Registro final | 25 parámetros, 44 métricas y 25 artefactos del run |

Los artefactos incluyen perfiles empresariales, configuración JSON, referencias mensuales, ocho gráficos y pruebas de validación. El modelo se serializó con `skops` y dispone de firma, ejemplo de entrada y dependencias del entorno.

La firma exige las cinco variables numéricas de tipo `double` indicadas anteriormente y devuelve un tensor `int64` de etiquetas. La interfaz nativa sklearn permite consultar `predict_proba`; PyFunc devuelve etiquetas.

Se verificó la recuperación del modelo sobre las 48.487 observaciones: ARI = 1, coincidencia de asignaciones = 100 % y diferencia máxima de probabilidades = 0 en la recuperación original. También se restauró el respaldo en otro directorio del mismo entorno Colab, verificando el historial, artefactos, registro y predicciones de prueba. Esto no equivale a validación externa ni a una prueba en otra computadora.

## Ejecución

### Organización sugerida del repositorio

```text
moscow-real-estate-clustering-mlflow/
├── README.md
├── Tercer_Parcial_Mercado_Inmobiliario_Moscow_FINAL.ipynb
├── Informe_Clustering_Redisenado.pdf
└── Respaldo_MLflow_Clustering.zip
```

### Reproducir el entrenamiento

1. Descargar los cinco CSV del dataset de Kaggle: `secondary_market.csv`, `new_builds.csv`, `rentals.csv`, `district_prices_monthly.csv` y `metro_stations.csv`.
2. Abrir el notebook en Google Colab y utilizar un entorno nuevo.
3. Colocar los CSV en `/content/dataset` o definir la variable de entorno `MOSCOW_DATA_DIR` con su ubicación.
4. Ejecutar las celdas en orden, incluyendo la instalación de dependencias y la configuración de MLflow. Usar un almacenamiento de MLflow vacío, no el respaldo histórico.
5. Consultar las etapas de evaluación, registro y respaldo al final del notebook.

Entorno histórico: Python 3.13.18, MLflow 3.18.2, scikit-learn 1.6.1, NumPy 2.4.6, pandas 2.2.3 y SciPy 1.16.3. El respaldo incluye las dependencias del entorno. La edición final del notebook conserva las salidas históricas y no fue reejecutada íntegramente tras su edición.

### Recuperar sin reentrenar

Utilizar `Respaldo_MLflow_Clustering.zip` y las instrucciones de la sección 21 del notebook. El ZIP contiene SQLite, artefactos, modelo, dependencias, manifiesto SHA-256 y entradas/salidas de prueba. Al restaurar en otra ruta, actualizar las URI locales según el procedimiento documentado, sobre una copia de la base de datos.

Con MLflow apuntando al almacenamiento restaurado y las dependencias instaladas:

```python
import mlflow
import pandas as pd

model = mlflow.pyfunc.load_model("models:/Moscow_Real_Estate_Clustering_C11/1")
X = pd.DataFrame({
    "price_temporal_index": [0.45, 1.35],
    "total_area": [65.0, 65.0],
    "to_center_km": [35.0, 8.0],
    "metro_distance_min": [140.0, 15.0],
    "building_age": [30.0, 30.0],
})
print(model.predict(X))  # etiquetas esperadas: 0, 1
```

Las entradas son características previamente calculadas, no datos inmobiliarios crudos. Para meses nuevos deben obtenerse referencias de mercado compatibles.

## Limitaciones

- El alcance se restringe al mercado secundario de venta del dataset estudiado.
- La separación entre clusters es moderada y existen casos ambiguos.
- Las asociaciones observadas no implican causalidad.
- La estabilidad histórica y la reproducción exacta no garantizan generalización futura.
- Se recomienda actualizar referencias mensuales, monitorear cambios de distribución y evaluar la necesidad de reentrenamiento.

## Contexto académico

**Universidad Tecnológica Nacional — Facultad Regional Tucumán**  
Ingeniería en Sistemas de Información · Inteligencia Empresarial y Data Mining  
Tercer examen parcial · 2026

**Autores:** Samuel Verazay y Nazarena Fernanda Riquelme Villafañez.

Los datos pertenecen a su fuente original. Consultar las condiciones de uso de Kaggle antes de redistribuirlos. No se presupone una licencia para este repositorio.