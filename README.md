# Predicción de insuficiencia cardíaca con Machine Learning

Estudio de **aprendizaje supervisado de punta a punta** sobre 918 pacientes y 11 variables clínicas: análisis exploratorio, preparación de datos, comparación de **Regresión Logística** frente a **Random Forest** y elección del modelo ganador priorizando minimizar los **falsos negativos** (decirle a un paciente enfermo que está sano). Proyecto final del curso *Python Avanzado en Machine Learning* (Fundación WE, junio–julio 2026).

> Proyecto educativo. No es una herramienta de diagnóstico ni reemplaza una evaluación médica.

## Resultado

| | Regresión Logística (campeón) | Random Forest |
|---|---|---|
| Accuracy | **88.6 %** | 88.0 % |
| Recall (clase "enfermo") | **93.1 %** | 90.2 % |
| F1 (clase "enfermo") | **0.90** | 0.89 |
| Falsos negativos | **7** | 10 |

Métricas sobre el 20 % de prueba (estratificado, `random_state=42`). El campeón se elige ordenando por **Recall y luego F1** de la clase "enfermo", no por accuracy: en este problema un falso negativo es el peor error.

## Datos

- **Fuente:** [Heart Failure Prediction Dataset (Kaggle, fedesoriano)](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction).
- Combina 5 conjuntos clínicos (Cleveland, Húngaro, Suiza, Long Beach VA y Statlog) en **11 características comunes**: 1190 observaciones, de las cuales se eliminaron 272 duplicadas y quedaron **918**.
- **Variable objetivo:** `HeartDisease` (0 = normal, 1 = enfermedad cardíaca).
- El CSV no se incluye en este repositorio; se descarga de Kaggle.

## Flujo

```mermaid
flowchart LR
    D[heart.csv<br/>918 pacientes] --> E[EDA<br/>nulos, duplicados,<br/>histogramas, target]
    E --> C[Codificación<br/>get_dummies drop_first]
    C --> S[Split 80/20<br/>estratificado, seed 42]
    S --> N[StandardScaler<br/>fit solo en train]
    N --> L[Regresión Logística<br/>max_iter=1000]
    N --> R[Random Forest<br/>100 árboles]
    L --> M[Matriz de confusión,<br/>accuracy, precision,<br/>recall, F1]
    R --> M
    M --> K{Campeón:<br/>Recall, luego F1}
    K --> I[Coeficientes<br/>del campeón]
```

## Decisiones

- **División estratificada** (`stratify=y`) para conservar la proporción de enfermos en entrenamiento y prueba.
- **Escalado sin fuga de datos:** `StandardScaler` se ajusta (`fit`) solo con el conjunto de entrenamiento y se aplica (`transform`) al de prueba.
- **Dos modelos de familias distintas:** uno lineal e interpretable (Regresión Logística) y uno de ensamble (Random Forest, `n_estimators=100`).
- **Métrica de decisión:** Recall de la clase "enfermo", con F1 como desempate.
- **Interpretabilidad:** importancia de variables a partir del valor absoluto de los coeficientes del modelo campeón, normalizados entre 0 y 1.

## Hallazgos

- Las variables más influyentes en el campeón son el **tipo de dolor torácico**, la **pendiente del segmento ST** y la **angina inducida por ejercicio**; **Edad** y **Colesterol** pesan menos de lo que la intuición sugiere, y **ECG en reposo normal** casi no aporta.
- Con esto, el notebook propone priorizar esas variables en un cribado inicial y dar seguimiento prioritario a los pacientes cercanos al umbral. Las metas de mejora que menciona (por ejemplo, reducir un 5 % los falsos negativos) son **hipótesis de negocio**, no resultados medidos.

## Cómo ejecutarlo

El código es una exportación de **Google Colab**, así que corre tal cual en Colab:

1. Descarga `heart.csv` de Kaggle y súbelo a tu Google Drive.
2. Abre `MachineLearning_Heart.py` en Colab (o impórtalo como notebook).
3. Ajusta la ruta de `pd.read_csv(...)` a donde guardaste el archivo.
4. Ejecuta las celdas en orden.

Dependencias: `pandas`, `numpy`, `matplotlib`, `seaborn`, `plotly`, `scikit-learn`.

## Estructura

```
MachineLearning_Heart.py   # notebook exportado: EDA, preparación, modelos y conclusiones
README.md
```

## Limitaciones

- **Una sola partición** entrenamiento/prueba: no hay validación cruzada, por lo que las cifras dependen de esa semilla y de 184 pacientes de prueba.
- **Sin ajuste de hiperparámetros:** ambos modelos usan valores casi por defecto.
- **Dataset público y combinado:** conviene validar con datos de una población distinta antes de cualquier uso real.
- El código sigue en formato Colab (rutas de Drive y comandos `!pip`); no está empaquetado como módulo.

## Autor

Franchesco Valenzuela, egresado de Ingeniería Industrial (UNMSM). Otros proyectos: [linkedin-agentops](https://github.com/adriano02536-dev/linkedin-agentops).
