# =============================================================================
# train.py — Script de Entrenamiento del Agente de Aprendizaje por Refuerzo
# =============================================================================
# Este script configura y ejecuta el entrenamiento de un agente PPO
# (Proximal Policy Optimization) para controlar un brazo robótico simulado
# de 2 eslabones. Al finalizar, guarda el modelo entrenado y genera una
# gráfica de la curva de aprendizaje.
#
# Uso: python train.py
#
# Salidas generadas:
#   - modelo_robot.zip      → Modelo PPO entrenado (pesos de la red neuronal)
#   - learning_curve.png    → Gráfica de evolución de la recompensa
#
# Autor: Proyecto Académico de Aprendizaje por Refuerzo
# =============================================================================

import numpy as np
import matplotlib
# Usar backend no interactivo para evitar errores en entornos sin GUI
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

# Importar el entorno personalizado del brazo robótico
from robot_env import RoboticArmEnv


# =============================================================================
# CALLBACK PERSONALIZADO PARA REGISTRO DE MÉTRICAS
# =============================================================================

class RegistroRecompensasCallback(BaseCallback):
    """
    Callback que se ejecuta en cada paso del entrenamiento para registrar
    las métricas de los episodios completados.

    Stable-Baselines3 maneja el bucle de entrenamiento internamente, por lo
    que necesitamos este mecanismo de callback para interceptar y almacenar
    las recompensas y longitudes de cada episodio completado.

    El wrapper Monitor de SB3 añade automáticamente un campo 'episode' al
    diccionario de info cuando un episodio termina, con las claves:
        - 'r': recompensa total acumulada del episodio
        - 'l': longitud del episodio (número de pasos)
        - 't': tiempo transcurrido
    """

    def __init__(self, verbose=0):
        """
        Inicializa las listas para almacenar las métricas.

        Args:
            verbose: Nivel de verbosidad (0 = silencioso).
        """
        super().__init__(verbose)
        self.recompensas_episodio = []  # Recompensa total de cada episodio
        self.longitudes_episodio = []   # Número de pasos de cada episodio

    def _on_step(self) -> bool:
        """
        Método ejecutado automáticamente por SB3 en cada paso de entrenamiento.

        Revisa si algún entorno vectorizado completó un episodio. Si es así,
        extrae la recompensa total y la longitud del episodio desde el
        diccionario 'info' proporcionado por el wrapper Monitor.

        Returns:
            bool: True para continuar el entrenamiento, False para detenerlo.
        """
        # Obtener la lista de diccionarios de info (uno por entorno vectorizado)
        infos = self.locals.get('infos', [])

        for info in infos:
            # El wrapper Monitor añade 'episode' cuando el episodio termina
            if 'episode' in info:
                recompensa_total = info['episode']['r']
                longitud = info['episode']['l']
                self.recompensas_episodio.append(recompensa_total)
                self.longitudes_episodio.append(longitud)

        # Siempre retornar True para que el entrenamiento continúe
        return True


# =============================================================================
# FUNCIONES DE UTILIDAD
# =============================================================================

def media_movil(datos, ventana=50):
    """
    Calcula la media móvil de una serie temporal de datos.

    La media móvil suaviza las fluctuaciones aleatorias entre episodios,
    permitiendo visualizar la tendencia general de aprendizaje del agente.
    Es una técnica estándar en análisis de series temporales.

    Args:
        datos (list): Serie de valores numéricos (ej. recompensas).
        ventana (int): Número de valores a promediar en cada punto.

    Returns:
        np.array: Serie suavizada (longitud = len(datos) - ventana + 1).
    """
    if len(datos) < ventana:
        # Si hay menos datos que el tamaño de ventana, usar todos los datos
        ventana = max(1, len(datos))
    # np.convolve con un kernel uniforme calcula el promedio deslizante
    return np.convolve(datos, np.ones(ventana) / ventana, mode='valid')


def graficar_curva_aprendizaje(recompensas, archivo_salida='learning_curve.png'):
    """
    Genera y guarda la gráfica de la curva de aprendizaje del agente.

    La curva de aprendizaje muestra cómo evoluciona la recompensa total
    por episodio a lo largo del entrenamiento. Es la métrica principal
    para evaluar si el agente está aprendiendo correctamente:
    - Tendencia ascendente → el agente está mejorando
    - Meseta → el agente ha convergido
    - Tendencia descendente → posible inestabilidad o sobreajuste

    Args:
        recompensas (list): Lista de recompensas totales por episodio.
        archivo_salida (str): Ruta del archivo PNG de salida.
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # --- Recompensa cruda por episodio ---
    # Se dibuja con transparencia (alpha=0.3) porque las recompensas
    # individuales fluctúan mucho entre episodios. La transparencia
    # permite ver la densidad de puntos y la tendencia subyacente.
    episodios = range(1, len(recompensas) + 1)
    ax.plot(
        episodios, recompensas,
        alpha=0.3, color='steelblue',
        label='Recompensa por episodio'
    )

    # --- Media móvil para visualizar la tendencia ---
    # Una ventana de 50 episodios suaviza el ruido estadístico
    # y revela si el agente realmente está mejorando.
    ventana = 50
    if len(recompensas) >= ventana:
        media = media_movil(recompensas, ventana)
        # Los índices de la media móvil empiezan en 'ventana'
        # porque los primeros valores no tienen suficientes datos previos
        ax.plot(
            range(ventana, len(recompensas) + 1), media,
            color='crimson', linewidth=2,
            label=f'Media móvil ({ventana} episodios)'
        )

    # --- Configuración estética del gráfico ---
    ax.set_xlabel('Episodio', fontsize=12)
    ax.set_ylabel('Recompensa Total', fontsize=12)
    ax.set_title(
        'Curva de Aprendizaje del Agente PPO — Brazo Robótico 2D',
        fontsize=14, fontweight='bold'
    )
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.3)

    # Guardar la figura con alta resolución
    plt.tight_layout()
    plt.savefig(archivo_salida, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[OK] Curva de aprendizaje guardada en '{archivo_salida}'")


# =============================================================================
# FUNCIÓN PRINCIPAL DE ENTRENAMIENTO
# =============================================================================

def main():
    """
    Función principal que orquesta todo el proceso de entrenamiento.

    Flujo de ejecución:
    1. Crear el entorno de simulación con wrapper Monitor para métricas.
    2. Configurar el agente PPO con hiperparámetros optimizados.
    3. Entrenar el agente durante N pasos totales de interacción.
    4. Guardar el modelo entrenado en disco.
    5. Generar y guardar la gráfica de la curva de aprendizaje.
    6. Imprimir estadísticas finales del entrenamiento.
    """
    print("=" * 65)
    print("  ENTRENAMIENTO — Brazo Robótico 2D con PPO")
    print("=" * 65)

    # =====================================================================
    # 1. CREAR EL ENTORNO DE SIMULACIÓN
    # =====================================================================
    # Envolvemos el entorno con Monitor para que SB3 registre
    # automáticamente las recompensas y duraciones de cada episodio.
    env = Monitor(RoboticArmEnv())

    print("\n[INFO] Entorno creado correctamente.")
    print(f"  Espacio de observacion: {env.observation_space.shape} dimensiones")
    print(f"  Espacio de acciones:    {env.action_space.shape} dimensiones")
    print(f"  Longitudes eslabones:   L1=1.0, L2=1.0")
    print(f"  Umbral de exito:        0.05 unidades")
    print(f"  Pasos maximos/episodio: 300")

    # =====================================================================
    # 2. CONFIGURAR EL AGENTE PPO
    # =====================================================================
    # PPO (Proximal Policy Optimization) es el algoritmo elegido por:
    #   - Estabilidad: el clipping evita actualizaciones destructivas.
    #   - Eficiencia muestral: reutiliza datos con múltiples épocas.
    #   - Robustez: funciona bien en espacios de acción continuos.
    #   - Simplicidad: pocos hiperparámetros críticos que ajustar.
    #
    # Función de schedule lineal para la tasa de aprendizaje:
    # Empieza en lr_inicial y decrece linealmente hasta 0 al final del
    # entrenamiento. Esto permite exploración amplia al principio y
    # ajuste fino al final, técnica estándar en deep RL.
    def schedule_lineal(progreso_restante: float) -> float:
        """Decae linealmente el learning rate de 3e-4 a 5e-5."""
        return 5e-5 + progreso_restante * (3e-4 - 5e-5)

    # Hiperparámetros optimizados para máxima tasa de éxito:
    modelo = PPO(
        # --- Arquitectura de la política ---
        policy='MlpPolicy',        # Red neuronal MLP (fully-connected)
        env=env,                    # Entorno de entrenamiento

        # --- Tasa de aprendizaje con schedule lineal ---
        # Comienza en 3e-4 (recomendado por autores de PPO) y decrece
        # linealmente. Esto estabiliza el entrenamiento en etapas tardías
        # cuando la política ya es buena y cambios grandes la degradarían.
        learning_rate=schedule_lineal,

        # --- Parámetros de recolección de experiencia ---
        # n_steps: número de pasos de interacción antes de cada update.
        # 4096 (vs 2048 anterior) reduce la varianza del gradiente,
        # dando estimaciones más estables de la ventaja (GAE).
        n_steps=4096,

        # --- Parámetros de optimización ---
        # batch_size: tamaño del mini-lote para SGD.
        # 128 (vs 64 anterior) es más eficiente con n_steps=4096.
        batch_size=128,

        # n_epochs: número de pasadas sobre los datos recolectados.
        # PPO puede reutilizar datos gracias al clipping.
        n_epochs=10,

        # --- Factor de descuento (gamma) ---
        # Determina cuánto valora el agente las recompensas futuras:
        #   gamma=1.0 → recompensas futuras valen igual que las inmediatas
        #   gamma=0.0 → solo importa la recompensa inmediata
        # 0.99 da importancia a planes a largo plazo.
        gamma=0.99,

        # --- GAE Lambda (Generalized Advantage Estimation) ---
        # Controla el sesgo vs. varianza en la estimación de ventaja.
        # 0.95 es el valor estándar que balancea ambos.
        gae_lambda=0.95,

        # --- Rango de clipping de PPO ---
        # Limita cuánto puede cambiar la política en cada actualización.
        # 0.2 es el valor canónico del paper original de PPO.
        # Previene actualizaciones catastróficas que degraden la política.
        clip_range=0.2,

        # --- Coeficiente de entropía ---
        # Valor bajo (0.001 vs 0.01 anterior) para que la política
        # converja a acciones precisas. Con 0.01 el std se mantenía en
        # 1.0 al final del entrenamiento, impidiendo precisión.
        # Con 0.001 la red puede reducir la varianza de sus acciones.
        ent_coef=0.001,

        # --- Coeficiente de la función de valor ---
        # Peso de la pérdida del crítico. 0.5 es el valor estándar.
        vf_coef=0.5,

        # --- Max gradient norm (clipping de gradientes) ---
        # Previene explosión de gradientes que desestabilice el entrenamiento.
        max_grad_norm=0.5,

        # --- Configuración general ---
        verbose=1,                  # Imprimir info básica durante entrenamiento
        seed=42,                    # Semilla para reproducibilidad de resultados

        # --- Arquitectura de la red neuronal ---
        # Dos capas ocultas de 256 neuronas con activación Tanh.
        # Tanh produce salidas en [-1,1], más adecuado para control
        # continuo que ReLU (que puede saturar en una dirección).
        # Redes separadas para política (pi) y valor (vf) permiten
        # que cada una se especialice sin interferencias.
        policy_kwargs=dict(
            net_arch=dict(pi=[256, 256], vf=[256, 256]),
            activation_fn=__import__('torch').nn.Tanh
        ),
    )

    print(f"\n[INFO] Agente PPO configurado:")
    print(f"  Arquitectura de red:  MLP [256, 256] (pi y vf separadas, Tanh)")
    print(f"  Tasa de aprendizaje:  3e-4 → 5e-5 (schedule lineal)")
    print(f"  Factor de descuento:  0.99")
    print(f"  Clip range:           0.2")
    print(f"  Pasos por update:     4096")
    print(f"  Batch size:           128")
    print(f"  Entropía (ent_coef):  0.001")

    # =====================================================================
    # 3. ENTRENAR EL AGENTE
    # =====================================================================
    # Definir el número total de pasos de interacción agente-entorno.
    # Con 500,000 pasos y episodios de ~300 pasos máx., esto equivale
    # a aproximadamente 1,600+ episodios de entrenamiento. Las mejoras
    # en la función de recompensa y la observación permiten converger
    # con menos pasos que un entorno mal diseñado.
    total_timesteps = 500_000

    print(f"\n[INFO] Iniciando entrenamiento: {total_timesteps:,} pasos totales")
    print("-" * 65)

    # Crear callback para registrar métricas por episodio
    callback = RegistroRecompensasCallback()

    # Ejecutar el bucle de entrenamiento completo
    # SB3 maneja internamente: recolección de experiencia, cálculo de
    # ventajas con GAE, optimización por mini-batches, y clipping de PPO.
    modelo.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=True           # Mostrar barra de progreso
    )

    print("-" * 65)
    n_episodios = len(callback.recompensas_episodio)
    print(f"[OK] Entrenamiento completado: {n_episodios} episodios.")

    # =====================================================================
    # 4. GUARDAR EL MODELO ENTRENADO
    # =====================================================================
    # SB3 guarda el modelo en formato .zip que incluye:
    # - Pesos de la red de política (actor)
    # - Pesos de la red de valor (crítico)
    # - Hiperparámetros de entrenamiento
    ruta_modelo = 'modelo_robot'
    modelo.save(ruta_modelo)
    print(f"[OK] Modelo guardado en '{ruta_modelo}.zip'")

    # =====================================================================
    # 5. GENERAR GRÁFICA DE LA CURVA DE APRENDIZAJE
    # =====================================================================
    if n_episodios > 0:
        graficar_curva_aprendizaje(callback.recompensas_episodio)

        # Calcular estadísticas finales del entrenamiento
        ultimas_100 = callback.recompensas_episodio[-100:]
        print(f"\n{'=' * 65}")
        print(f"  ESTADISTICAS FINALES DEL ENTRENAMIENTO")
        print(f"{'=' * 65}")
        print(f"  Episodios totales:                  {n_episodios}")
        print(f"  Recompensa media (ultimos 100 ep.): {np.mean(ultimas_100):.2f}")
        print(f"  Recompensa maxima registrada:       {np.max(callback.recompensas_episodio):.2f}")
        print(f"  Recompensa minima registrada:       {np.min(callback.recompensas_episodio):.2f}")
        print(f"  Desviacion estandar (ultimos 100):  {np.std(ultimas_100):.2f}")
    else:
        print("[ADVERTENCIA] No se registraron episodios completos.")

    # =====================================================================
    # 6. LIMPIEZA
    # =====================================================================
    env.close()
    print(f"\n[OK] Proceso de entrenamiento finalizado con exito.")
    print(f"     Ejecute 'python evaluate.py' para evaluar el modelo.\n")


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================
if __name__ == '__main__':
    main()
