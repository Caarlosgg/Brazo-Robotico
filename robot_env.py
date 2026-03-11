# =============================================================================
# robot_env.py — Entorno de Simulación del Brazo Robótico 2D
# =============================================================================
# Este módulo define un entorno personalizado de Gymnasium que simula un brazo
# robótico planar articulado de 2 eslabones. El agente de RL aprende a mover
# las articulaciones para que el efector final alcance un objetivo aleatorio.
#
# Autor: Proyecto Académico de Aprendizaje por Refuerzo
# =============================================================================

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class RoboticArmEnv(gym.Env):
    """
    Entorno custom de Gymnasium para un brazo robótico planar de 2 eslabones.

    Modelado como un Proceso de Decisión de Markov (MDP):
    -------------------------------------------------------
    - Estado (S):  Vector de 10 dimensiones que codifica la configuración
                   articular, las posiciones del efector y el objetivo, y
                   el vector relativo de diferencia (objetivo - efector).
    - Acción (A):  Vector continuo de 2 dimensiones [Δθ1, Δθ2] que
                   representa las variaciones angulares aplicadas.
    - Recompensa (R): Función densa compuesta: penaliza la distancia,
                      bonifica la mejora (acercamiento), y añade un gran
                      bonus por alcanzar el objetivo con precisión.
    - Transición (T): Determinista — la cinemática directa calcula la
                      nueva posición del efector tras aplicar la acción.

    Física del brazo:
    -----------------
    El brazo consta de dos eslabones rígidos conectados por articulaciones
    rotacionales. La posición del efector final se calcula mediante
    cinemática directa:

        Codo:    (L1·cos(θ1), L1·sin(θ1))
        Efector: (L1·cos(θ1) + L2·cos(θ1+θ2), L1·sin(θ1) + L2·sin(θ1+θ2))

    donde L1 y L2 son las longitudes de los eslabones, y θ1, θ2 son los
    ángulos articulares medidos desde la horizontal.
    """

    # Metadatos requeridos por la interfaz de Gymnasium
    metadata = {'render_modes': ['human'], 'render_fps': 30}

    def __init__(self, render_mode=None):
        """
        Inicializa el entorno del brazo robótico.

        Se definen los parámetros físicos del brazo, los espacios de
        observación y acción, y las condiciones de terminación del episodio.

        Args:
            render_mode: Modo de renderizado (no utilizado en este proyecto).
        """
        super().__init__()

        # =====================================================================
        # PARÁMETROS FÍSICOS DEL BRAZO ROBÓTICO
        # =====================================================================
        self.L1 = 1.0  # Longitud del primer eslabón (unidades arbitrarias)
        self.L2 = 1.0  # Longitud del segundo eslabón
        self.alcance_max = self.L1 + self.L2  # Radio máximo del espacio de trabajo

        # =====================================================================
        # PARÁMETROS DEL EPISODIO
        # =====================================================================
        self.max_pasos = 300      # Número máximo de pasos por episodio
        self.umbral_exito = 0.05  # Distancia (en unidades) para considerar éxito
        self.paso_actual = 0      # Contador de pasos en el episodio actual

        # =====================================================================
        # VARIABLE PARA REWARD SHAPING
        # =====================================================================
        # Almacena la distancia al objetivo del paso anterior para calcular
        # el bonus de mejora (si el agente se acercó o se alejó del objetivo).
        self.distancia_anterior = 0.0

        # =====================================================================
        # ESPACIO DE ACCIONES (Action Space)
        # =====================================================================
        # Cada acción es un vector [Δθ1, Δθ2] con valores en [-1, 1].
        # Internamente se escala a [-0.15, 0.15] radianes por paso.
        # Esto limita la velocidad angular del brazo para un movimiento
        # realista pero permite cobertura angular suficiente en 300 pasos.
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32
        )

        # =====================================================================
        # ESPACIO DE OBSERVACIONES (Observation Space)
        # =====================================================================
        # El vector de observación tiene 10 componentes:
        #   [cos(θ1), sin(θ1), cos(θ2), sin(θ2),
        #    x_ef, y_ef, x_obj, y_obj,
        #    dx, dy]
        #
        # donde dx = x_obj - x_ef, dy = y_obj - y_ef es el VECTOR RELATIVO
        # del efector al objetivo.
        #
        # Justificación de usar cos/sin en lugar de ángulos crudos:
        #   Los ángulos tienen una discontinuidad en ±π (359° ≈ 1° pero
        #   numéricamente son muy distintos). La representación trigonométrica
        #   es continua y facilita el aprendizaje de la red neuronal.
        #
        # Justificación del vector relativo (dx, dy):
        #   Proporciona directamente a la red neuronal la dirección y magnitud
        #   del error de posición. Sin él, la red tendría que calcular
        #   internamente la resta (objetivo - efector), lo cual consume
        #   capacidad de representación y dificulta el aprendizaje.
        obs_limite_bajo = np.array(
            [-1.0, -1.0, -1.0, -1.0, -2.0, -2.0, -2.0, -2.0, -4.0, -4.0],
            dtype=np.float32
        )
        obs_limite_alto = np.array(
            [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0, 4.0, 4.0],
            dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=obs_limite_bajo,
            high=obs_limite_alto,
            dtype=np.float32
        )

        # =====================================================================
        # VARIABLES DE ESTADO INTERNO
        # =====================================================================
        self.theta1 = 0.0  # Ángulo de la primera articulación (radianes)
        self.theta2 = 0.0  # Ángulo de la segunda articulación (radianes)
        self.objetivo = np.array([0.0, 0.0])  # Coordenadas (x, y) del objetivo

        # Modo de renderizado (opcional)
        self.render_mode = render_mode

    # =========================================================================
    # CINEMÁTICA DIRECTA
    # =========================================================================

    def _cinematica_directa(self):
        """
        Calcula las posiciones cartesianas de las articulaciones del brazo
        usando cinemática directa (Forward Kinematics).

        La cinemática directa transforma coordenadas articulares (θ1, θ2)
        en coordenadas cartesianas (x, y) del espacio de trabajo.

        Para un brazo planar de 2 eslabones con base en el origen:

            Codo (articulación intermedia):
                x_codo = L1 · cos(θ1)
                y_codo = L1 · sin(θ1)

            Efector final (extremo del brazo):
                x_ef = L1 · cos(θ1) + L2 · cos(θ1 + θ2)
                y_ef = L1 · sin(θ1) + L2 · sin(θ1 + θ2)

        Returns:
            tuple: (posición_codo, posición_efector) como arrays numpy de 2D.
        """
        # Posición del codo: extremo del primer eslabón
        x_codo = self.L1 * np.cos(self.theta1)
        y_codo = self.L1 * np.sin(self.theta1)

        # Posición del efector final: extremo del segundo eslabón
        # θ2 se mide relativo al primer eslabón, por eso se suma θ1 + θ2
        x_ef = x_codo + self.L2 * np.cos(self.theta1 + self.theta2)
        y_ef = y_codo + self.L2 * np.sin(self.theta1 + self.theta2)

        pos_codo = np.array([x_codo, y_codo])
        pos_efector = np.array([x_ef, y_ef])

        return pos_codo, pos_efector

    # =========================================================================
    # CONSTRUCCIÓN DE LA OBSERVACIÓN
    # =========================================================================

    def _obtener_observacion(self):
        """
        Construye el vector de observación del estado actual del sistema.

        La observación combina:
        - Representación trigonométrica de los ángulos articulares (4 valores)
        - Posición cartesiana del efector final (2 valores)
        - Posición cartesiana del objetivo (2 valores)
        - Vector relativo objetivo - efector (2 valores)

        El vector relativo (dx, dy) es la innovación clave que facilita
        el aprendizaje: codifica directamente "hacia dónde y cuánto debe
        moverse" el efector. Esto convierte el problema de control en
        una tarea de reducir el vector de error a cero.

        Returns:
            np.array: Vector de observación de 10 dimensiones (float32).
        """
        # Calcular posición actual del efector final
        _, pos_efector = self._cinematica_directa()

        # Vector relativo: dirección y distancia desde el efector al objetivo
        diferencia = self.objetivo - pos_efector

        # Construir vector de observación
        observacion = np.array([
            np.cos(self.theta1),    # Componente coseno del ángulo 1
            np.sin(self.theta1),    # Componente seno del ángulo 1
            np.cos(self.theta2),    # Componente coseno del ángulo 2
            np.sin(self.theta2),    # Componente seno del ángulo 2
            pos_efector[0],         # Posición X del efector final
            pos_efector[1],         # Posición Y del efector final
            self.objetivo[0],       # Posición X del objetivo
            self.objetivo[1],       # Posición Y del objetivo
            diferencia[0],          # Δx = x_objetivo - x_efector
            diferencia[1],          # Δy = y_objetivo - y_efector
        ], dtype=np.float32)

        return observacion

    # =========================================================================
    # GENERACIÓN DE OBJETIVOS
    # =========================================================================

    def _generar_objetivo_aleatorio(self):
        """
        Genera una posición objetivo aleatoria dentro del espacio de trabajo
        alcanzable del brazo robótico.

        Estrategia de generación:
        - Se usa coordenadas polares (radio, ángulo) para garantizar una
          distribución uniforme dentro del área circular de trabajo.
        - El radio mínimo es 0.5 para evitar objetivos muy cercanos a la
          base (que requerirían configuraciones singulares del brazo).
        - El radio máximo es el 85% del alcance total para evitar puntos
          en el límite extremo (singularidades cinemáticas donde el brazo
          está completamente extendido y pierde un grado de libertad).

        Returns:
            np.array: Coordenadas [x, y] del nuevo objetivo.
        """
        # Radio aleatorio entre 0.5 y 85% del alcance máximo
        # Se evitan distancias extremas para que todos los objetivos
        # sean cinemáticamente alcanzables con margen de maniobra.
        radio = np.random.uniform(0.5, 0.85 * self.alcance_max)
        # Ángulo aleatorio en todo el plano [0, 2π)
        angulo = np.random.uniform(0, 2 * np.pi)

        # Conversión de coordenadas polares a cartesianas
        x_objetivo = radio * np.cos(angulo)
        y_objetivo = radio * np.sin(angulo)

        return np.array([x_objetivo, y_objetivo])

    # =========================================================================
    # RESET — Inicio de un nuevo episodio
    # =========================================================================

    def reset(self, seed=None, options=None):
        """
        Reinicia el entorno al comienzo de un nuevo episodio.

        Acciones realizadas:
        1. Inicializar la semilla aleatoria (para reproducibilidad).
        2. Asignar ángulos articulares iniciales aleatorios.
        3. Generar un nuevo objetivo aleatorio.
        4. Reiniciar el contador de pasos.
        5. Calcular la distancia inicial para el reward shaping.

        Args:
            seed (int, optional): Semilla para el generador aleatorio.
            options (dict, optional): Opciones adicionales (no utilizadas).

        Returns:
            tuple: (observación_inicial, diccionario_info_vacío)
        """
        # Llamar al reset del padre para inicializar el RNG de Gymnasium
        super().reset(seed=seed)

        # Establecer ángulos iniciales aleatorios en [-π, π]
        # Esto da variedad a las configuraciones de partida del brazo
        self.theta1 = np.random.uniform(-np.pi, np.pi)
        self.theta2 = np.random.uniform(-np.pi, np.pi)

        # Generar un nuevo objetivo aleatorio para este episodio
        self.objetivo = self._generar_objetivo_aleatorio()

        # Reiniciar el contador de pasos
        self.paso_actual = 0

        # Calcular la distancia inicial para usarla en el primer paso
        # del reward shaping (comparar con la distancia tras la acción)
        _, pos_efector = self._cinematica_directa()
        self.distancia_anterior = np.linalg.norm(pos_efector - self.objetivo)

        # Devolver la observación inicial y un diccionario de info vacío
        return self._obtener_observacion(), {}

    # =========================================================================
    # STEP — Ejecución de un paso de simulación
    # =========================================================================

    def step(self, action):
        """
        Ejecuta un paso de simulación dado una acción del agente.

        Flujo del paso:
        1. Aplicar la acción (variaciones angulares) a las articulaciones.
        2. Normalizar los ángulos al rango [-π, π].
        3. Calcular la nueva posición del efector final.
        4. Computar la recompensa compuesta (distancia + mejora + bonus).
        5. Verificar condiciones de terminación (éxito o truncamiento).

        Args:
            action (np.array): Vector [Δθ1, Δθ2] con valores en [-1, 1].

        Returns:
            tuple: (observación, recompensa, terminado, truncado, info)
                - observación: nuevo estado del sistema (10D)
                - recompensa: valor escalar de retroalimentación
                - terminado: True si el agente alcanzó el objetivo
                - truncado: True si se agotaron los pasos máximos
                - info: diccionario con métricas adicionales
        """
        # =================================================================
        # PASO 1: Aplicar la acción a las articulaciones
        # =================================================================
        # Las acciones vienen en el rango [-1, 1] del espacio de acciones.
        # Se escalan por un factor de 0.15 para convertirlas a radianes.
        # Esto limita el movimiento a ±0.15 rad (~8.6°) por paso de tiempo,
        # suficiente para cubrir todo el espacio articular en 300 pasos.
        factor_escala = 0.15
        self.theta1 += action[0] * factor_escala
        self.theta2 += action[1] * factor_escala

        # =================================================================
        # PASO 2: Normalizar ángulos al rango [-π, π]
        # =================================================================
        # Se usa arctan2(sin, cos) para mapear cualquier ángulo al rango
        # canónico, evitando valores que crezcan indefinidamente.
        self.theta1 = np.arctan2(np.sin(self.theta1), np.cos(self.theta1))
        self.theta2 = np.arctan2(np.sin(self.theta2), np.cos(self.theta2))

        # Incrementar el contador de pasos del episodio
        self.paso_actual += 1

        # =================================================================
        # PASO 3: Calcular nueva posición del efector final
        # =================================================================
        pos_codo, pos_efector = self._cinematica_directa()

        # =================================================================
        # PASO 4: Calcular la recompensa compuesta (Reward Shaping)
        # =================================================================
        # La recompensa se compone de TRES señales complementarias que
        # guían al agente desde diferentes perspectivas:

        # Distancia euclidiana actual entre el efector final y el objetivo
        distancia = np.linalg.norm(pos_efector - self.objetivo)

        # ---- COMPONENTE 1: Penalización por distancia ----
        # Señal que indica "qué tan lejos estás". Se normaliza dividiendo
        # por el alcance máximo (2.0) para mantener valores en [0, -1].
        # Multiplicada por un factor para balancear con las otras señales.
        penalizacion_distancia = -distancia / self.alcance_max

        # ---- COMPONENTE 2: Bonus por mejora (acercamiento) ----
        # Diferencia entre la distancia anterior y la actual.
        # Positivo si el agente se acercó al objetivo, negativo si se alejó.
        # Este es el componente MÁS IMPORTANTE para el aprendizaje porque
        # proporciona un gradiente claro: "cada paso que te acerca es bueno".
        mejora = self.distancia_anterior - distancia
        bonus_mejora = mejora * 10.0  # Escalar para hacer la señal prominente

        # ---- COMPONENTE 3: Bonus de proximidad exponencial ----
        # Recompensa que crece exponencialmente al acercarse al objetivo.
        # Cuando distancia → 0, este bonus crece rápidamente, incentivando
        # al agente a hacer ajustes finos cerca del objetivo.
        # exp(-10 * d) vale ~0.007 a d=0.5, ~0.37 a d=0.1, ~1.0 a d=0.0
        bonus_proximidad = np.exp(-10.0 * distancia) * 0.5

        # ---- Recompensa total del paso ----
        recompensa = penalizacion_distancia + bonus_mejora + bonus_proximidad

        # Actualizar la distancia anterior para el próximo paso
        self.distancia_anterior = distancia

        # =================================================================
        # PASO 5: Verificar condiciones de terminación
        # =================================================================
        terminado = False  # Se activa si el agente alcanza el objetivo
        truncado = False   # Se activa si se agotan los pasos máximos

        # Comprobar si el efector está dentro del umbral de éxito
        if distancia < self.umbral_exito:
            # BONUS POR ÉXITO: recompensa grande para reforzar fuertemente
            # el comportamiento de alcanzar el objetivo. Este bonus es mayor
            # que la suma típica de todas las penalizaciones del episodio,
            # garantizando que "alcanzar el objetivo" siempre sea rentable.
            recompensa += 50.0
            terminado = True

        # Comprobar si se excedió el límite de pasos (truncamiento)
        if self.paso_actual >= self.max_pasos:
            truncado = True

        # =================================================================
        # PASO 6: Construir diccionario de información adicional
        # =================================================================
        # Este diccionario contiene métricas que no afectan al aprendizaje
        # pero son útiles para evaluación y visualización.
        info = {
            'distancia': distancia,                # Distancia actual al objetivo
            'exito': distancia < self.umbral_exito, # Booleano de éxito
            'pos_efector': pos_efector.copy(),      # Posición del efector final
            'pos_codo': pos_codo.copy(),            # Posición del codo
            'pos_objetivo': self.objetivo.copy(),   # Posición del objetivo
        }

        return self._obtener_observacion(), recompensa, terminado, truncado, info

    # =========================================================================
    # MÉTODOS AUXILIARES
    # =========================================================================

    def render(self):
        """Renderizado visual del entorno (no utilizado en este proyecto)."""
        pass

    def close(self):
        """Libera recursos al cerrar el entorno."""
        pass
