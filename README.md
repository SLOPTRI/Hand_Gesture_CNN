# Clasificación de gestos numéricos con una CNN

Proyecto de computer vision desarrollado para la actividad NF4 de Sistemas de Aprendizaje Automático. La red recibe una imagen RGB y la clasifica en una de **11 categorías**: los gestos que representan los números del **1 al 10** y `Blank`, que corresponde a imágenes sin manos.

El objetivo del experimento es comprobar si añadir `Dropout(0.3)` a la CNN base mejora su rendimiento con imágenes que no ha visto durante el entrenamiento.

[Ver el notebook](main.ipynb)

![Ejemplos de los gestos numéricos del 1 al 10](numbers.jpg)

## Datos y preparación

El conjunto contiene **11.000 imágenes sintéticas** de manos sobre fondos variados, con el mismo número de ejemplos por clase. Se reservó el 20 % de `Train_Nums` para validación mediante una división estratificada, dejando `Test_Nums` intacto para la evaluación final.

| Conjunto | Imágenes | Proporción |
| --- | ---: | ---: |
| Entrenamiento | 7.920 | 72 % |
| Validación | 1.980 | 18 % |
| Prueba | 1.100 | 10 % |

Las imágenes se redimensionan a **128 × 128 píxeles**, se normalizan al intervalo `[0, 1]` y se agrupan en lotes de 32.

**Referencia:** [Cuaderno de Kaggle sobre el conjunto de datos](https://www.kaggle.com/code/stpeteishii/synthetic-asl-numbers-classify-fasiai/notebook).

## Modelos y resultados

Entrené dos CNN desde cero con TensorFlow y Keras. Ambas usan dos capas convolucionales, con 32 y 64 filtros, seguidas de max pooling, y una salida `softmax` de 11 clases. La segunda añade `Dropout(0.3)` después de la capa densa de 64 neuronas. Las dos se entrenaron durante 10 épocas con la misma división de datos.

| Modelo | Acierto en validación | Pérdida en validación | Acierto en prueba | Pérdida en prueba |
| --- | ---: | ---: | ---: | ---: |
| CNN base | 95,81 % | 0,2048 | 95,18 % | 0,2074 |
| CNN con Dropout | **96,57 %** | **0,1471** | **95,91 %** | **0,1349** |

La CNN con Dropout obtuvo menos aciertos durante el entrenamiento, con Dropout activo, pero rindió mejor en validación. Por ese motivo la elegí como modelo final. En prueba obtuvo **ocho aciertos más** que la CNN base sobre 1.100 imágenes.

El notebook incluye las curvas de aprendizaje, la matriz de confusión y ejemplos de aciertos y errores. La clase más difícil fue `Blank`, con **92 aciertos de 100**. La mejora observada es pequeña y corresponde a una sola ejecución. Además, el resultado mide el rendimiento con imágenes sintéticas; queda por comprobar cómo funciona con fotografías reales.

## Cómo ejecutarlo

1. Clona el repositorio y, desde su carpeta raíz, crea un entorno virtual e instala las dependencias:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install tensorflow scikit-learn numpy pandas matplotlib pillow jupyter
   ```

2. Descarga el conjunto de datos por separado y coloca las carpetas `Train_Nums` y `Test_Nums` dentro de `archive/`.

3. Abre `main.ipynb` en Jupyter o VS Code, selecciona el entorno `.venv` y ejecuta las celdas en orden.