# Brechas socioeconómicas en Chile

Dashboard interactivo para explorar cómo cambian el ingreso, la pobreza y el empleo entre las 16 regiones de Chile. Usa la encuesta CASEN 2024, con 218.367 personas, y compara el ingreso con las versiones 2020 y 2022.

Lo hicimos en dupla para el curso Data Visualization de la Universidad de Concepción, en 2026.

![Recorrido por el dashboard. Se elige la región del Biobío en el mapa y todos los gráficos se actualizan.](img/demo.gif)

### [Abrir el dashboard](https://dashboardbrechas.streamlit.app)

Si lleva un tiempo sin uso, Streamlit lo pone a dormir. Aprieta el botón para despertarlo y espera cerca de un minuto.

## El póster

Estos son los gráficos del póster que entregamos en el curso.

<p align="center"><img src="img/poster.jpg" width="720" alt="Póster con el mapa del ingreso por región y gráficos de ingreso, empleo y pobreza por sexo, educación, sector y ocupación."></p>

## Lo que muestran los datos

| | |
|---|---|
| **La pobreza casi se triplica entre regiones** | En La Araucanía alcanza al 28,6% de las personas y en Magallanes al 9,9%. El promedio del país es 17,3%. |
| **El ingreso también depende de dónde vives** | El ingreso per cápita del hogar promedia $802 mil en la Metropolitana y $457 mil en el Maule. |
| **Las regiones parecidas están juntas** | El ingreso regional tiene autocorrelación espacial significativa, con un índice de Moran de 0,395 y p menor a 0,05. |
| **Con la misma educación hay menos mujeres ocupadas** | Entre quienes completaron la media están ocupados el 72% de los hombres y el 49% de las mujeres. Con educación superior completa la distancia baja a 10 puntos. |

## Cómo está hecho

Los datos son públicos y vienen de la encuesta CASEN del Ministerio de Desarrollo Social y Familia. Los dejamos en tablas livianas para que la app cargue rápido.

Usamos **Python** y **pandas** para preparar los datos, **Plotly** para los gráficos, **Streamlit** para la app y **NumPy** para calcular el índice de Moran y los grupos de regiones vecinas.

El ingreso y la pobreza por región usan el factor de expansión de la encuesta. Las diferencias por sexo se calculan sobre la muestra, sin expandir. Los ingresos están en pesos de cada año, sin ajustar por inflación.

## Para correrlo en tu computador

```bash
pip install -r requirements.txt
streamlit run dashboard.py
```

## Autoras

Carla Maureira Venegas y Constanza Luarte Salazar.
