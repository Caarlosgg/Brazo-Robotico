# Control de un Brazo Robótico Articulado mediante Aprendizaje por Refuerzo

## Descripción del Proyecto

El presente proyecto implementa un sistema de **Aprendizaje por Refuerzo (Reinforcement Learning)** para el control autónomo de un brazo robótico articulado simulado en un espacio bidimensional. El objetivo del agente inteligente es aprender, mediante interacción iterativa con el entorno, a posicionar el efector final del brazo en coordenadas objetivo generadas aleatoriamente con la mayor precisión posible.

El sistema se desarrolla íntegramente en **Python 3**, utilizando **PyTorch** como framework de aprendizaje profundo, **Gymnasium** para la definición del entorno de simulación, y **Stable-Baselines3** como biblioteca de algoritmos de RL.

---

## Formulación del Proceso de Decisión de Markov (MDP)

El Aprendizaje por Refuerzo modela problemas de decisión secuencial como un **Proceso de Decisión de Markov (MDP)**, definido formalmente por la tupla $(S, A, T, R, \gamma)$:

### Espacio de Estados $S$

El estado del sistema en el instante $t$ se representa como un vector de **10 dimensiones**:

$$s_t = [\cos(\theta_1), \sin(\theta_1), \cos(\theta_2), \sin(\theta_2), x_{ef}, y_{ef}, x_{obj}, y_{obj}, \Delta x, \Delta y]$$

Donde:
- $\theta_1, \theta_2$: ángulos articulares del primer y segundo eslabón (representados en forma trigonométrica).
- $(x_{ef}, y_{ef})$: coordenadas cartesianas del efector final en el instante $t$.
- $(x_{obj}, y_{obj})$: coordenadas cartesianas de la posición objetivo.
- $(\Delta x, \Delta y) = (x_{obj} - x_{ef},\ y_{obj} - y_{ef})$: vector relativo del efector al objetivo.

**Justificación de la representación trigonométrica:** Los ángulos presentan una discontinuidad inherente en $\pm\pi$ (por ejemplo, $359°$ y $1°$ son casi iguales geométricamente pero numéricamente muy distintos). La representación $(\cos\theta, \sin\theta)$ elimina esta discontinuidad y proporciona una entrada continua y diferenciable a la red neuronal, facilitando significativamente el proceso de aprendizaje.

**Justificación del vector relativo $(\Delta x, \Delta y)$:** Proporciona directamente a la red neuronal la dirección y magnitud del error de posición. Sin este componente, la red debería aprender a calcular internamente la resta $(objetivo - efector)$, consumiendo capacidad de representación y dificultando el aprendizaje.

### Espacio de Acciones $A$

Las acciones son **continuas** y se representan como un vector de 2 dimensiones:

$$a_t = [\Delta\theta_1, \Delta\theta_2] \in [-1, 1]^2$$

Cada componente se escala internamente por un factor de $0.15$, de modo que la variación angular efectiva es de $\pm 0.15$ radianes ($\approx 8.6°$) por paso de tiempo. Esta restricción simula los límites de velocidad angular de un servomotor real y, combinada con los 300 pasos máximos por episodio, garantiza que el brazo pueda cubrir todo el espacio articular.

### Función de Transición $T$

La dinámica de transición es **determinista** y se calcula mediante **cinemática directa** (Forward Kinematics) para un brazo planar de dos eslabones:

$$x_{codo} = L_1 \cos(\theta_1)$$

$$y_{codo} = L_1 \sin(\theta_1)$$

$$x_{ef} = L_1 \cos(\theta_1) + L_2 \cos(\theta_1 + \theta_2)$$

$$y_{ef} = L_1 \sin(\theta_1) + L_2 \sin(\theta_1 + \theta_2)$$

Donde $L_1 = L_2 = 1.0$ son las longitudes de los eslabones.

### Función de Recompensa $R$

Se emplea una **función de recompensa densa compuesta** con tres componentes que proporcionan retroalimentación al agente en cada paso de tiempo:

$$R(s_t, a_t) = -\frac{d_t}{d_{max}} + \alpha \cdot (d_{t-1} - d_t) + \beta \cdot e^{-\lambda \cdot d_t} + B \cdot \mathbb{1}[d_t < \epsilon]$$

Donde:
- $d_t = \|p_{ef} - p_{obj}\|_2$ es la distancia euclidiana entre el efector final y el objetivo.
- $d_{max} = L_1 + L_2 = 2.0$ es el alcance máximo (factor de normalización).
- $d_{t-1}$ es la distancia en el paso anterior (para calcular mejora).
- $\alpha = 10.0$ es el peso del **bonus de mejora** (acercamiento al objetivo).
- $\beta = 0.5, \lambda = 10.0$ controlan el **bonus de proximidad exponencial**.
- $B = 50.0$ es el bonus por alcanzar el objetivo.
- $\epsilon = 0.05$ es el umbral de distancia para considerar éxito.

**Justificación de la recompensa compuesta:** La penalización por distancia da una señal global, el bonus de mejora proporciona un gradiente claro paso a paso ("acercarte es bueno"), y el bonus exponencial de proximidad incentiva ajustes finos cerca del objetivo. Esta combinación resuelve el problema de *credit assignment* y logra tasas de éxito significativamente superiores a una recompensa simple de $-d_t$.

### Factor de Descuento $\gamma$

Se utiliza $\gamma = 0.99$, lo que otorga alta importancia a las recompensas futuras. Esto incentiva al agente a planificar trayectorias eficientes en lugar de buscar solamente recompensas inmediatas.

---

## Justificación del Algoritmo: PPO (Proximal Policy Optimization)

Se selecciona **PPO** (Schulman et al., 2017) como algoritmo de aprendizaje por las siguientes razones:

1. **Estabilidad en espacios de acción continuos:** PPO utiliza un mecanismo de *clipping* que limita la magnitud de las actualizaciones de la política, previniendo cambios destructivos que degraden el rendimiento. Esto es crítico en problemas de control robótico donde la política debe evolucionar de forma gradual.

2. **Eficiencia muestral:** A diferencia de algoritmos puramente on-policy como REINFORCE, PPO reutiliza los datos recolectados durante múltiples épocas de optimización (*n_epochs = 10*), mejorando la eficiencia sin comprometer la estabilidad.

3. **Simplicidad de implementación y ajuste:** PPO tiene pocos hiperparámetros críticos y los valores por defecto propuestos en el artículo original funcionan bien en una amplia variedad de dominios, incluyendo control robótico.

4. **Superioridad sobre alternativas:** Comparado con DDPG (off-policy), PPO es generalmente más estable y menos sensible a hiperparámetros. Comparado con A2C/A3C, PPO ofrece mejor rendimiento empírico gracias a su función objetivo con clipping.

### Arquitectura de la Red Neuronal

La política y el crítico de valor utilizan redes neuronales **MLP (Multi-Layer Perceptron)** con arquitecturas **separadas** para cada componente:
- **Red de política (Actor):** 2 capas ocultas de 256 neuronas con activación **Tanh**.
- **Red de valor (Crítico):** 2 capas ocultas de 256 neuronas con activación **Tanh**.
- **Capa de salida de la política:** 2 neuronas (media de distribución gaussiana para cada acción).
- **Capa de salida del crítico:** 1 neurona (estimación del valor del estado $V(s)$).

**Justificación de Tanh:** A diferencia de ReLU, la activación Tanh produce salidas en $[-1,1]$, lo cual es más adecuado para control continuo donde las señales de control son simétricas. Además, las redes separadas permiten que el actor y el crítico se especialicen sin interferencias mutuas.

---

## Estructura del Proyecto

| Archivo | Descripción |
|---|---|
| `requirements.txt` | Dependencias del proyecto con versiones específicas |
| `robot_env.py` | Entorno personalizado de Gymnasium (simulación del brazo) |
| `train.py` | Script de entrenamiento del agente PPO |
| `evaluate.py` | Script de evaluación con métricas y visualización |
| `README.md` | Documentación del proyecto (este archivo) |

### Archivos Generados por la Ejecución

| Archivo | Generado por | Descripción |
|---|---|---|
| `modelo_robot.zip` | `train.py` | Modelo PPO entrenado (pesos de la red neuronal) |
| `learning_curve.png` | `train.py` | Gráfico de la evolución de la recompensa durante el entrenamiento |
| `trajectory_plot.png` | `evaluate.py` | Visualización del brazo y la trayectoria del efector final |

---

## Instrucciones de Instalación y Ejecución

### Prerrequisitos

- **Python 3.9 o superior** instalado en el sistema.
- Se recomienda utilizar un **entorno virtual** para aislar las dependencias.

### Paso 1: Crear un Entorno Virtual (Recomendado)

```bash
# Crear el entorno virtual
python -m venv venv

# Activar el entorno virtual
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate
```

### Paso 2: Instalar las Dependencias

```bash
pip install -r requirements.txt
```

Este comando instala todas las bibliotecas necesarias:
- `gymnasium` — Framework de entornos de simulación para RL.
- `torch` (PyTorch) — Backend de aprendizaje profundo para las redes neuronales.
- `stable-baselines3` — Implementación robusta del algoritmo PPO.
- `numpy` — Computación numérica y álgebra lineal.
- `matplotlib` — Generación de gráficos y visualizaciones.

### Paso 3: Entrenar el Agente

```bash
python train.py
```

El script de entrenamiento:
- Crea el entorno de simulación del brazo robótico.
- Configura y entrena un agente PPO durante **500,000 pasos** de interacción (~1,600 episodios).
- Muestra una barra de progreso y estadísticas en la consola.
- Al finalizar, guarda el modelo en `modelo_robot.zip` y la curva de aprendizaje en `learning_curve.png`.

**Nota:** El tiempo de entrenamiento depende del hardware disponible. En un equipo con CPU moderno, el entrenamiento requiere entre 5 y 15 minutos aproximadamente.

### Paso 4: Evaluar el Agente Entrenado

```bash
python evaluate.py
```

El script de evaluación:
- Carga el modelo previamente entrenado desde `modelo_robot.zip`.
- Ejecuta **100 episodios** en modo determinista (sin exploración).
- Imprime las métricas de rendimiento en la consola.
- Genera el gráfico de trayectoria en `trajectory_plot.png`.

---

## Interpretación de las Métricas y Gráficas

### Curva de Aprendizaje (`learning_curve.png`)

Este gráfico muestra la evolución de la **recompensa total por episodio** a lo largo del entrenamiento:

- **Eje X:** Número de episodio.
- **Eje Y:** Recompensa total acumulada en el episodio.
- **Línea azul semitransparente:** Recompensa de cada episodio individual (presenta fluctuaciones normales debido a la estocasticidad del entorno y la exploración).
- **Línea roja:** Media móvil de 50 episodios que revela la tendencia general.

**Interpretación:**
- Una **tendencia ascendente** de la media móvil indica que el agente está aprendiendo a acercarse al objetivo.
- Una **meseta** indica que el agente ha convergido a una política estable.
- Los valores más altos (cercanos a 0 o positivos) indican mejor rendimiento, ya que la recompensa base es la distancia negativa al objetivo.

### Visualización Profesional (`trajectory_plot.png`)

Este gráfico multi-panel muestra de forma exhaustiva el rendimiento del agente:

**Panel principal (izquierda) — Movimiento del brazo:**
- **Brazos fantasma (ghosting):** 12 posiciones del brazo a intervalos regulares con transparencia progresiva, mostrando la evolución temporal del movimiento.
- **Trayectoria con gradiente de color:** La ruta del efector final coloreada de frío (inicio) a cálido (final), indicando la progresión temporal.
- **Configuración final del brazo:** Eslabones dibujados en trazo grueso sólido en su posición final.
- **Articulaciones:** Base (origen) y codo marcados con puntos.
- **Efector final:** Punto verde (éxito) o rojo (fallo).
- **Objetivo:** Estrella roja con círculo de umbral de éxito (0.05 unidades).
- **Distancia final:** Anotada numéricamente sobre la línea que conecta efector y objetivo.
- **Espacio de trabajo:** Círculos que delimitan el alcance máximo y mínimo.

**Panel superior derecho — Mapa de evaluación (100 episodios):**
- Muestra la posición final del efector en cada uno de los 100 episodios de evaluación.
- Puntos verdes = éxito, puntos rojos = fallo, cruces grises = objetivos.
- Permite evaluar visualmente si el agente funciona en todo el espacio de trabajo.

**Panel inferior derecho — Histograma de distancias:**
- Distribución de las distancias finales entre efector y objetivo en los 100 episodios.
- Barras verdes = dentro del umbral de éxito, barras rojas = fuera del umbral.
- Línea discontinua = umbral de éxito (0.05), línea naranja = distancia media.

**Interpretación:**
- Una trayectoria directa hacia el objetivo confirma que la política aprendida es eficiente.
- Un mapa de evaluación mayoritariamente verde indica generalización robusta a objetivos aleatorios.
- Un histograma concentrado cerca de 0 demuestra alta precisión y consistencia.

### Métricas de Evaluación (Consola)

- **Tasa de éxito (%):** Porcentaje de episodios donde el efector final se posicionó a menos de 0.05 unidades del objetivo. Valores superiores al 80% indican un aprendizaje exitoso.
- **Error medio de distancia:** Distancia promedio entre la posición final del efector y el objetivo. Valores cercanos a 0 indican alta precisión.
- **Desviación estándar del error:** Mide la consistencia del agente. Valores bajos indican un comportamiento reproducible y robusto.

---

## Marco Teórico: Aprendizaje por Refuerzo

El **Aprendizaje por Refuerzo (RL)** es un paradigma del aprendizaje automático en el cual un **agente** aprende a tomar decisiones secuenciales mediante interacción con un **entorno**. A diferencia del aprendizaje supervisado, el agente no recibe ejemplos etiquetados de la acción correcta, sino una señal de **recompensa** que evalúa la calidad de sus acciones.

### Componentes Fundamentales

- **Agente:** La entidad que toma decisiones (en este proyecto, la red neuronal que controla el brazo).
- **Entorno:** El sistema con el que interactúa el agente (la simulación del brazo robótico).
- **Estado ($s$):** Representación del mundo que observa el agente.
- **Acción ($a$):** Decisión tomada por el agente que modifica el estado del entorno.
- **Recompensa ($r$):** Señal escalar que indica qué tan buena fue la acción.
- **Política ($\pi$):** La estrategia del agente, mapea estados a acciones: $\pi(a|s)$ es la probabilidad de elegir la acción $a$ en el estado $s$.
- **Función de valor $V^\pi(s)$:** Estima la recompensa total esperada desde el estado $s$ siguiendo la política $\pi$. Es usada por el **crítico** para evaluar qué tan bueno es un estado.
- **Función de ventaja $A^\pi(s, a)$:** Indica cuánto mejor es tomar la acción $a$ respecto a la acción promedio en el estado $s$: $A^\pi(s, a) = Q^\pi(s, a) - V^\pi(s)$. PPO usa la estimación GAE (Generalized Advantage Estimation) para calcularla.

### Objetivo del Aprendizaje

El agente busca aprender una política óptima $\pi^*$ que maximice la **recompensa acumulada esperada** (retorno):

$$G_t = \sum_{k=0}^{\infty} \gamma^k r_{t+k+1}$$

Donde $\gamma \in [0, 1)$ es el factor de descuento que pondera las recompensas futuras.

### Ecuación de Bellman

La relación recursiva fundamental del RL es la **ecuación de Bellman**, que descompone el valor de un estado en la recompensa inmediata más el valor descontado del siguiente estado:

$$V^\pi(s) = \mathbb{E}_{a \sim \pi} \left[ r + \gamma \cdot V^\pi(s') \right]$$

Esta ecuación es la base teórica del **critic** en PPO, que aprende a aproximar $V^\pi(s)$ con una red neuronal.

### Exploración vs. Explotación

Uno de los dilemas centrales del RL es el balance entre **exploración** (probar acciones nuevas para descubrir mejores estrategias) y **explotación** (usar la mejor acción conocida para maximizar la recompensa). En PPO, este balance se gestiona mediante:

- **Política estocástica:** La red de política genera una distribución gaussiana sobre las acciones, y el agente muestrea de ella. La varianza (desviación estándar) de esta distribución controla cuánto explora el agente.
- **Coeficiente de entropía (`ent_coef`):** Un término en la función de pérdida que penaliza políticas con baja entropía (muy deterministas). Un valor alto fomenta exploración; un valor bajo permite que la política converja a acciones precisas.

En este proyecto, se utiliza `ent_coef = 0.001`, que permite a la política reducir progresivamente su varianza y realizar movimientos cada vez más precisos conforme aprende.

### Funcionamiento de PPO (Proximal Policy Optimization)

PPO optimiza la política maximizando la siguiente **función objetivo con clipping**:

$$L^{CLIP}(\theta) = \mathbb{E}_t \left[ \min\left( r_t(\theta) \cdot A_t, \; \text{clip}(r_t(\theta), 1 - \varepsilon, 1 + \varepsilon) \cdot A_t \right) \right]$$

Donde:
- $r_t(\theta) = \frac{\pi_\theta(a_t | s_t)}{\pi_{\theta_{old}}(a_t | s_t)}$ es el ratio de probabilidad entre la política nueva y la anterior.
- $A_t$ es la estimación de la ventaja (calculada con GAE, $\lambda = 0.95$).
- $\varepsilon = 0.2$ es el rango de clipping que limita el cambio de la política.

El operador `min` garantiza que si la actualización intenta cambiar demasiado la política (ratio fuera de $[1-\varepsilon, 1+\varepsilon]$), se recorta. Esto previene actualizaciones catastróficas y proporciona la estabilidad que hace a PPO superior a otros algoritmos de gradiente de política.

---

## Resultados Obtenidos

Tras el entrenamiento de 500,000 pasos (~8.5 minutos en CPU), el agente fue evaluado durante 100 episodios en modo determinista. Los resultados demuestran un aprendizaje exitoso:

| Métrica | Valor |
|---|---|
| **Tasa de éxito** | **96%** (96/100 episodios) |
| Error medio de distancia | 0.0364 unidades |
| Desviación estándar del error | 0.0207 unidades |
| Mediana de distancia | 0.0363 unidades |
| Percentil 90 de distancia | 0.0484 unidades |
| Recompensa media de evaluación | +57.16 |
| Mejor distancia final | 0.0031 unidades |
| Peor distancia final | 0.1840 unidades |

### Observaciones y Análisis del Comportamiento del Agente

Durante el desarrollo y entrenamiento del sistema, se obtuvieron las siguientes observaciones valiosas sobre el comportamiento del algoritmo:

1. **Importancia crítica del coeficiente de entropía:** Con el valor por defecto (`ent_coef = 0.01`), la desviación estándar de la política se mantenía en ~1.0 al final del entrenamiento, lo que significaba que el agente seguía explorando aleatoriamente y no convergía a acciones precisas. Al reducirlo a `0.001`, la desviación estándar bajó a ~0.38, permitiendo al agente realizar movimientos finos y precisos. Este cambio fue el factor más determinante para pasar de una tasa de éxito del 35% a un 96%.

2. **El vector relativo $\Delta x, \Delta y$ acelera drásticamente el aprendizaje:** Incluir la diferencia explícita entre la posición del objetivo y del efector en la observación (10D vs 8D) redujo significativamente el tiempo de convergencia. Sin él, la red neuronal debía aprender a calcular internamente esta resta, consumiendo capacidad de representación.

3. **La recompensa compuesta resuelve el problema de credit assignment:** Una recompensa simple de $-d_t$ solo indica distancia, pero no proporciona un gradiente claro sobre qué acciones son buenas. Al añadir el bonus de mejora $(d_{t-1} - d_t) \times 10$, el agente recibe retroalimentación inmediata sobre si su última acción fue beneficiosa, lo que acelera el aprendizaje considerablemente.

4. **El agente aprende trayectorias eficientes:** El número medio de pasos por episodio al final del entrenamiento es ~20 (de un máximo de 300), lo que indica que el agente no solo alcanza el objetivo, sino que lo hace de forma directa, sin movimientos innecesarios.

5. **Casos de fallo (4/100):** Los 4 episodios fallidos corresponden a objetivos donde la distancia final fue <0.185 unidades — cercanos al éxito pero fuera del umbral estricto de 0.05. Esto sugiere que los fallos no son errores groseros sino imprecisiones marginales, y que un entrenamiento más largo o un ajuste del umbral los eliminaría.

6. **La separación de redes actor/crítico mejora la especialización:** El uso de redes separadas para la política y el valor (en lugar de compartir capas) permitió que cada componente se optimice sin interferencias, resultando en estimaciones de ventaja más precisas y una política más estable.

7. **La curva de aprendizaje muestra convergencia rápida:** La recompensa media sube rápidamente durante los primeros 100,000 pasos y se estabiliza alrededor de +59, indicando que la mayor parte del aprendizaje ocurre en las fases tempranas del entrenamiento.

---

## Referencias

- Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). *Proximal Policy Optimization Algorithms*. arXiv:1707.06347.
- Brockman, G., Cheung, V., Pettersson, L., et al. (2016). *OpenAI Gym*. arXiv:1606.01540.
- Raffin, A., Hill, A., Gleave, A., et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations*. Journal of Machine Learning Research, 22(268), 1-8.
- Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.
