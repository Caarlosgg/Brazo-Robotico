# =============================================================================
# evaluate.py — Script de Evaluación del Agente Entrenado
# =============================================================================
# Este script carga el modelo PPO previamente entrenado y evalúa su
# rendimiento durante 100 episodios en modo determinista (sin exploración).
#
# Métricas calculadas:
#   - Tasa de éxito (%) — porcentaje de episodios donde el efector final
#     alcanzó el objetivo dentro del umbral de distancia.
#   - Error medio de distancia — distancia promedio entre el efector final
#     y el objetivo al finalizar cada episodio.
#
# Salidas generadas:
#   - trajectory_plot.png  — Visualización profesional multi-panel del brazo
#     mostrando posiciones fantasma, trayectoria con gradiente de color,
#     y mapa de éxito/fracaso de los 100 episodios de evaluación.
#
# Uso: python evaluate.py
#
# Autor: Proyecto Académico de Aprendizaje por Refuerzo
# =============================================================================

import os
import sys
import numpy as np
import matplotlib
# Backend no interactivo para generar gráficos sin ventana
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch

from stable_baselines3 import PPO
from robot_env import RoboticArmEnv


# =============================================================================
# CONSTANTES DE CONFIGURACIÓN
# =============================================================================

RUTA_MODELO = 'modelo_robot.zip'    # Archivo del modelo entrenado
NUM_EPISODIOS_EVAL = 100            # Número de episodios de evaluación
ARCHIVO_TRAYECTORIA = 'trajectory_plot.png'  # Archivo de salida del gráfico


# =============================================================================
# FUNCIÓN DE EVALUACIÓN
# =============================================================================

def evaluar_agente(modelo, env, num_episodios=100):
    """
    Evalúa el agente entrenado durante múltiples episodios sin exploración.

    En modo determinista, la política del agente siempre elige la acción
    con mayor probabilidad (la media de la distribución gaussiana en PPO),
    sin añadir ruido de exploración. Esto muestra el rendimiento real
    aprendido por el agente.

    Para el último episodio, se registran las configuraciones articulares
    completas en cada paso para generar la visualización con brazos fantasma.

    Args:
        modelo: Modelo PPO cargado desde disco.
        env: Instancia del entorno RoboticArmEnv.
        num_episodios (int): Cantidad de episodios a evaluar.

    Returns:
        dict: Diccionario con las métricas de evaluación y datos de
              todos los episodios para generar visualizaciones.
    """
    exitos = []                     # Registro de éxito/fracaso por episodio
    distancias_finales = []         # Distancia al objetivo al final del episodio
    recompensas_totales = []        # Recompensa acumulada por episodio
    posiciones_finales_efector = [] # Posición final del efector en cada episodio
    posiciones_objetivos = []       # Objetivo de cada episodio

    # Datos detallados del último episodio (para gráfica profesional)
    datos_ultimo = {}

    print(f"\n[INFO] Evaluando {num_episodios} episodios en modo determinista...")
    print("-" * 50)

    for episodio in range(num_episodios):
        # Reiniciar el entorno para un nuevo episodio
        obs, info = env.reset()

        # Variables acumulativas del episodio actual
        recompensa_episodio = 0.0
        trayectoria_episodio = []       # Posiciones del efector en cada paso
        configuraciones_episodio = []   # (theta1, theta2) en cada paso
        distancia_final = None
        episodio_exitoso = False

        # Registrar estado inicial
        _, pos_ef_inicial = env._cinematica_directa()
        trayectoria_episodio.append(pos_ef_inicial.copy())
        configuraciones_episodio.append((env.theta1, env.theta2))

        # Ejecutar el episodio paso a paso
        terminado = False
        truncado = False

        while not terminado and not truncado:
            # Predecir la acción en modo determinista (sin ruido)
            accion, _ = modelo.predict(obs, deterministic=True)

            # Ejecutar la acción en el entorno
            obs, recompensa, terminado, truncado, info = env.step(accion)

            # Acumular recompensa
            recompensa_episodio += recompensa

            # Registrar configuración y posición del efector
            pos_codo, pos_efector = env._cinematica_directa()
            trayectoria_episodio.append(pos_efector.copy())
            configuraciones_episodio.append((env.theta1, env.theta2))

            # Guardar la distancia y éxito
            distancia_final = info['distancia']
            episodio_exitoso = info['exito']

        # Guardar métricas del episodio
        exitos.append(episodio_exitoso)
        distancias_finales.append(distancia_final)
        recompensas_totales.append(recompensa_episodio)
        posiciones_finales_efector.append(pos_efector.copy())
        posiciones_objetivos.append(env.objetivo.copy())

        # Guardar datos completos del último episodio
        datos_ultimo = {
            'trayectoria': trayectoria_episodio,
            'configuraciones': configuraciones_episodio,
            'codo_final': pos_codo.copy(),
            'efector_final': pos_efector.copy(),
            'objetivo': env.objetivo.copy(),
            'exito': episodio_exitoso,
            'distancia_final': distancia_final,
        }

        # Mostrar progreso cada 10 episodios
        if (episodio + 1) % 10 == 0:
            tasa_parcial = sum(exitos) / len(exitos) * 100
            print(f"  Episodio {episodio + 1:3d}/{num_episodios} | "
                  f"Tasa de exito parcial: {tasa_parcial:.1f}%")

    # Empaquetar resultados
    resultados = {
        'exitos': exitos,
        'distancias_finales': distancias_finales,
        'recompensas': recompensas_totales,
        'posiciones_finales': posiciones_finales_efector,
        'posiciones_objetivos': posiciones_objetivos,
        'ultimo_episodio': datos_ultimo,
    }

    return resultados


# =============================================================================
# FUNCIONES AUXILIARES DE VISUALIZACIÓN
# =============================================================================

def _dibujar_brazo(ax, theta1, theta2, L1=1.0, L2=1.0, alpha=0.15,
                   color_e1='#2c3e50', color_e2='#7f8c8d', lw=3):
    """
    Dibuja un brazo robótico de 2 eslabones en la posición articular dada.

    Se utiliza para dibujar las posiciones fantasma (con alpha bajo) que
    muestran la evolución temporal del movimiento del brazo.

    Args:
        ax: Eje de matplotlib donde dibujar.
        theta1 (float): Ángulo de la primera articulación (radianes).
        theta2 (float): Ángulo de la segunda articulación (radianes).
        L1, L2 (float): Longitudes de los eslabones.
        alpha (float): Transparencia (0=invisible, 1=opaco).
        color_e1, color_e2 (str): Colores de los eslabones.
        lw (float): Grosor de línea.
    """
    # Cinemática directa
    x_codo = L1 * np.cos(theta1)
    y_codo = L1 * np.sin(theta1)
    x_ef = x_codo + L2 * np.cos(theta1 + theta2)
    y_ef = y_codo + L2 * np.sin(theta1 + theta2)

    # Eslabón 1 (base → codo)
    ax.plot([0, x_codo], [0, y_codo],
            color=color_e1, linewidth=lw, alpha=alpha,
            solid_capstyle='round', zorder=2)
    # Eslabón 2 (codo → efector)
    ax.plot([x_codo, x_ef], [y_codo, y_ef],
            color=color_e2, linewidth=lw, alpha=alpha,
            solid_capstyle='round', zorder=2)
    # Articulaciones
    ax.plot(x_codo, y_codo, 'o', color=color_e1,
            markersize=4, alpha=alpha, zorder=3)


def _dibujar_trayectoria_gradiente(ax, trayectoria, cmap_name='cool'):
    """
    Dibuja la trayectoria del efector final con un gradiente de color
    que indica la progresión temporal (inicio → fin).

    Usa LineCollection de matplotlib para asignar un color diferente
    a cada segmento de la trayectoria.

    Args:
        ax: Eje de matplotlib.
        trayectoria (np.array): Array Nx2 de posiciones del efector.
        cmap_name (str): Nombre del colormap de matplotlib.
    """
    tray = np.array(trayectoria)
    n = len(tray)
    if n < 2:
        return

    # Crear segmentos para LineCollection
    # Cada segmento conecta el punto i con el punto i+1
    puntos = tray.reshape(-1, 1, 2)
    segmentos = np.concatenate([puntos[:-1], puntos[1:]], axis=1)

    # Normalizar el índice temporal [0, 1] para mapear colores
    norma = plt.Normalize(0, n - 1)
    lc = LineCollection(segmentos, cmap=cmap_name, norm=norma,
                        linewidth=2.0, alpha=0.8, zorder=3)
    lc.set_array(np.arange(n - 1))
    ax.add_collection(lc)

    return lc


# =============================================================================
# FUNCIÓN PRINCIPAL DE VISUALIZACIÓN PROFESIONAL
# =============================================================================

def graficar_profesional(resultados, archivo_salida='trajectory_plot.png'):
    """
    Genera una visualización profesional multi-panel del rendimiento del agente.

    Panel izquierdo (grande): Episodio detallado con:
    - Posiciones fantasma del brazo a intervalos regulares (ghosting)
    - Trayectoria del efector con gradiente temporal de color
    - Configuración final del brazo en trazo grueso
    - Objetivo, distancia, y espacio de trabajo

    Panel derecho superior: Mapa de éxito/fracaso de los 100 episodios,
    mostrando la posición final del efector vs el objetivo.

    Panel derecho inferior: Histograma de distancias finales.

    Args:
        resultados (dict): Resultados completos de la evaluación.
        archivo_salida (str): Ruta del archivo PNG a guardar.
    """
    datos_ep = resultados['ultimo_episodio']
    trayectoria = np.array(datos_ep['trayectoria'])
    configuraciones = datos_ep['configuraciones']
    objetivo = datos_ep['objetivo']
    efector = datos_ep['efector_final']
    codo = datos_ep['codo_final']
    d_final = datos_ep['distancia_final']
    exito = datos_ep['exito']

    # =====================================================================
    # CREAR FIGURA CON LAYOUT PROFESIONAL
    # =====================================================================
    fig = plt.figure(figsize=(16, 9))

    # Layout: panel principal izquierdo (2/3) + dos paneles derechos (1/3)
    gs = fig.add_gridspec(2, 3, width_ratios=[2, 2, 1.5],
                          hspace=0.35, wspace=0.35)

    # Panel principal: brazo y trayectoria (ocupa 2 columnas izquierdas)
    ax_main = fig.add_subplot(gs[:, :2])
    # Panel superior derecho: mapa de evaluación
    ax_mapa = fig.add_subplot(gs[0, 2])
    # Panel inferior derecho: histograma de distancias
    ax_hist = fig.add_subplot(gs[1, 2])

    # =====================================================================
    # PANEL PRINCIPAL: BRAZO ROBÓTICO CON GHOSTING Y TRAYECTORIA
    # =====================================================================

    # --- Fondo del espacio de trabajo ---
    circulo_ext = plt.Circle((0, 0), 2.0, fill=True,
                              facecolor='#f0f4f8', edgecolor='#bdc3c7',
                              linestyle='--', linewidth=1.2, alpha=0.6)
    ax_main.add_patch(circulo_ext)

    # Círculo interior (radio mínimo de los objetivos)
    circulo_int = plt.Circle((0, 0), 0.5, fill=False,
                              edgecolor='#bdc3c7', linestyle=':',
                              linewidth=0.8, alpha=0.4)
    ax_main.add_patch(circulo_int)

    # --- Dibujar posiciones fantasma del brazo ---
    # Seleccionar 12 instantes distribuidos uniformemente a lo largo del episodio.
    # Estos "fantasmas" muestran cómo el brazo se mueve paso a paso.
    n_total = len(configuraciones)
    n_fantasmas = min(12, n_total)  # Máximo 12 posiciones fantasma
    indices_fantasma = np.linspace(0, n_total - 1, n_fantasmas, dtype=int)

    for i, idx in enumerate(indices_fantasma[:-1]):  # No dibujar el último (será el sólido)
        t1, t2 = configuraciones[idx]
        # La transparencia crece progresivamente para mostrar el orden temporal
        alpha_ghost = 0.06 + 0.12 * (i / max(n_fantasmas - 1, 1))
        _dibujar_brazo(ax_main, t1, t2, alpha=alpha_ghost,
                       color_e1='#3498db', color_e2='#85c1e9', lw=3.5)

    # --- Dibujar trayectoria con gradiente de color ---
    lc = _dibujar_trayectoria_gradiente(ax_main, trayectoria, cmap_name='cool')
    if lc is not None:
        cbar = fig.colorbar(lc, ax=ax_main, shrink=0.4, aspect=20,
                           pad=0.02, label='Paso temporal')

    # --- Posición inicial del efector ---
    ax_main.plot(trayectoria[0, 0], trayectoria[0, 1],
                 's', color='#3498db', markersize=10, zorder=7,
                 markeredgecolor='white', markeredgewidth=1.5,
                 label='Inicio')

    # --- Configuración FINAL del brazo (trazo sólido grueso) ---
    base = np.array([0.0, 0.0])
    ax_main.plot([base[0], codo[0]], [base[1], codo[1]],
                 color='#2c3e50', linewidth=7, solid_capstyle='round',
                 zorder=5, label='Eslabon 1')
    ax_main.plot([codo[0], efector[0]], [codo[1], efector[1]],
                 color='#34495e', linewidth=7, solid_capstyle='round',
                 zorder=5, label='Eslabon 2')

    # --- Articulaciones finales ---
    ax_main.plot(0, 0, 'o', color='#2c3e50', markersize=14,
                 zorder=8, markeredgecolor='white', markeredgewidth=2)
    ax_main.plot(codo[0], codo[1], 'o', color='#2c3e50', markersize=11,
                 zorder=8, markeredgecolor='white', markeredgewidth=1.5)

    # --- Efector final ---
    color_ef = '#27ae60' if exito else '#e74c3c'
    ax_main.plot(efector[0], efector[1], 'o', color=color_ef,
                 markersize=13, zorder=8,
                 markeredgecolor='white', markeredgewidth=2,
                 label=f'Efector ({"EXITO" if exito else "FALLO"})')

    # --- Objetivo ---
    ax_main.plot(objetivo[0], objetivo[1], '*', color='#e74c3c',
                 markersize=24, zorder=8,
                 markeredgecolor='white', markeredgewidth=1,
                 label='Objetivo')

    # Círculo de umbral de éxito alrededor del objetivo
    circulo_umbral = plt.Circle(objetivo, 0.05, fill=False,
                                 edgecolor='#e74c3c', linestyle='-',
                                 linewidth=1.5, alpha=0.6)
    ax_main.add_patch(circulo_umbral)

    # --- Línea de distancia efector → objetivo ---
    ax_main.plot([efector[0], objetivo[0]], [efector[1], objetivo[1]],
                 '--', color='#e74c3c', alpha=0.5, linewidth=1.2, zorder=4)

    punto_medio = (efector + objetivo) / 2
    ax_main.annotate(
        f'd = {d_final:.4f}',
        xy=punto_medio, fontsize=11, fontweight='bold',
        color='#c0392b', ha='center', va='bottom',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                  edgecolor='#e74c3c', alpha=0.9))

    # --- Configuración estética del panel principal ---
    ax_main.set_xlim(-2.5, 2.5)
    ax_main.set_ylim(-2.5, 2.5)
    ax_main.set_aspect('equal')
    ax_main.set_xlabel('Posicion X (unidades)', fontsize=12, fontweight='bold')
    ax_main.set_ylabel('Posicion Y (unidades)', fontsize=12, fontweight='bold')
    ax_main.set_title(
        'Movimiento del Brazo Robotico — Episodio de Evaluacion',
        fontsize=15, fontweight='bold', pad=12)
    ax_main.legend(loc='upper left', fontsize=9, framealpha=0.95,
                   edgecolor='#bdc3c7')
    ax_main.grid(True, alpha=0.2, linestyle='-')

    # Info box con pasos y distancia
    n_pasos = len(trayectoria) - 1
    estado_txt = 'EXITO' if exito else 'FALLO'
    info_text = (f'Pasos: {n_pasos}\n'
                 f'Distancia: {d_final:.4f}\n'
                 f'Resultado: {estado_txt}')
    ax_main.text(0.98, 0.02, info_text,
                 transform=ax_main.transAxes, fontsize=10,
                 verticalalignment='bottom', horizontalalignment='right',
                 fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#ecf0f1',
                          edgecolor='#95a5a6', alpha=0.95))

    # =====================================================================
    # PANEL SUPERIOR DERECHO: MAPA DE ÉXITO/FRACASO (100 EPISODIOS)
    # =====================================================================
    pos_ef_arr = np.array(resultados['posiciones_finales'])
    pos_obj_arr = np.array(resultados['posiciones_objetivos'])
    exitos_arr = np.array(resultados['exitos'])

    # Dibujar líneas de cada efector final a su objetivo
    for i in range(len(exitos_arr)):
        color_linea = '#27ae60' if exitos_arr[i] else '#e74c3c'
        ax_mapa.plot([pos_ef_arr[i, 0], pos_obj_arr[i, 0]],
                     [pos_ef_arr[i, 1], pos_obj_arr[i, 1]],
                     '-', color=color_linea, alpha=0.15, linewidth=0.8)

    # Objetivos (puntos grises)
    ax_mapa.scatter(pos_obj_arr[:, 0], pos_obj_arr[:, 1],
                    c='#95a5a6', s=20, marker='x', alpha=0.5,
                    zorder=4, label='Objetivo')

    # Posiciones finales del efector: verde=éxito, rojo=fallo
    mascara_exito = exitos_arr.astype(bool)
    if mascara_exito.any():
        ax_mapa.scatter(pos_ef_arr[mascara_exito, 0],
                        pos_ef_arr[mascara_exito, 1],
                        c='#27ae60', s=30, marker='o', alpha=0.7,
                        zorder=5, edgecolors='white', linewidths=0.5,
                        label=f'Exito ({mascara_exito.sum()})')
    if (~mascara_exito).any():
        ax_mapa.scatter(pos_ef_arr[~mascara_exito, 0],
                        pos_ef_arr[~mascara_exito, 1],
                        c='#e74c3c', s=30, marker='o', alpha=0.7,
                        zorder=5, edgecolors='white', linewidths=0.5,
                        label=f'Fallo ({(~mascara_exito).sum()})')

    # Espacio de trabajo
    ws_circle = plt.Circle((0, 0), 2.0, fill=False,
                            linestyle='--', color='#bdc3c7',
                            linewidth=0.8, alpha=0.5)
    ax_mapa.add_patch(ws_circle)

    tasa = mascara_exito.sum() / len(exitos_arr) * 100
    ax_mapa.set_xlim(-2.3, 2.3)
    ax_mapa.set_ylim(-2.3, 2.3)
    ax_mapa.set_aspect('equal')
    ax_mapa.set_title(f'Mapa de Evaluacion ({tasa:.0f}% exito)',
                      fontsize=11, fontweight='bold')
    ax_mapa.legend(fontsize=7, loc='upper left', framealpha=0.9)
    ax_mapa.grid(True, alpha=0.15)
    ax_mapa.set_xlabel('X', fontsize=9)
    ax_mapa.set_ylabel('Y', fontsize=9)

    # =====================================================================
    # PANEL INFERIOR DERECHO: HISTOGRAMA DE DISTANCIAS FINALES
    # =====================================================================
    distancias = np.array(resultados['distancias_finales'])

    # Colorear las barras: verde para las que están dentro del umbral
    colores_hist = ['#27ae60' if d < 0.05 else '#e74c3c' for d in distancias]

    # Usar bins definidos para buena visualización
    bins = np.linspace(0, max(distancias.max(), 0.5), 25)
    n_vals, bin_edges, patches = ax_hist.hist(distancias, bins=bins,
                                              edgecolor='white', linewidth=0.8)

    # Colorear cada barra según si está dentro del umbral
    for patch, bin_left in zip(patches, bin_edges[:-1]):
        if bin_left < 0.05:
            patch.set_facecolor('#27ae60')
            patch.set_alpha(0.8)
        else:
            patch.set_facecolor('#e74c3c')
            patch.set_alpha(0.6)

    # Línea del umbral de éxito
    ax_hist.axvline(x=0.05, color='#2c3e50', linestyle='--',
                    linewidth=1.5, label=f'Umbral ({0.05})')

    # Línea de la distancia media
    ax_hist.axvline(x=distancias.mean(), color='#f39c12', linestyle='-',
                    linewidth=1.5, alpha=0.8,
                    label=f'Media ({distancias.mean():.3f})')

    ax_hist.set_xlabel('Distancia final', fontsize=9)
    ax_hist.set_ylabel('Frecuencia', fontsize=9)
    ax_hist.set_title('Distribucion de Distancias', fontsize=11,
                      fontweight='bold')
    ax_hist.legend(fontsize=7, loc='upper right', framealpha=0.9)
    ax_hist.grid(True, alpha=0.15, axis='y')

    # =====================================================================
    # GUARDAR FIGURA
    # =====================================================================
    plt.savefig(archivo_salida, dpi=180, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print(f"[OK] Visualizacion profesional guardada en '{archivo_salida}'")


# =============================================================================
# FUNCIÓN PRINCIPAL
# =============================================================================

def main():
    """
    Función principal de evaluación.

    Flujo:
    1. Verificar que el modelo entrenado existe.
    2. Cargar el modelo PPO desde disco.
    3. Crear una instancia limpia del entorno.
    4. Evaluar el agente durante 100 episodios deterministas.
    5. Calcular e imprimir métricas de rendimiento.
    6. Generar la visualización profesional multi-panel.
    """
    print("=" * 65)
    print("  EVALUACION — Brazo Robotico 2D con PPO")
    print("=" * 65)

    # =====================================================================
    # 1. VERIFICAR QUE EL MODELO EXISTE
    # =====================================================================
    if not os.path.exists(RUTA_MODELO):
        print(f"\n[ERROR] No se encontro el modelo '{RUTA_MODELO}'.")
        print("        Ejecute primero 'python train.py' para entrenar el agente.")
        sys.exit(1)

    # =====================================================================
    # 2. CARGAR EL MODELO ENTRENADO
    # =====================================================================
    print(f"\n[INFO] Cargando modelo desde '{RUTA_MODELO}'...")
    modelo = PPO.load(RUTA_MODELO)
    print("[OK] Modelo cargado correctamente.")

    # =====================================================================
    # 3. CREAR EL ENTORNO DE EVALUACIÓN
    # =====================================================================
    env = RoboticArmEnv()

    # =====================================================================
    # 4. EVALUAR EL AGENTE
    # =====================================================================
    resultados = evaluar_agente(modelo, env, NUM_EPISODIOS_EVAL)

    # =====================================================================
    # 5. CALCULAR E IMPRIMIR MÉTRICAS
    # =====================================================================
    tasa_exito = sum(resultados['exitos']) / len(resultados['exitos']) * 100
    error_medio = np.mean(resultados['distancias_finales'])
    error_std = np.std(resultados['distancias_finales'])
    recompensa_media = np.mean(resultados['recompensas'])
    dist_arr = np.array(resultados['distancias_finales'])

    # Calcular percentiles para análisis más detallado
    p50 = np.percentile(dist_arr, 50)
    p90 = np.percentile(dist_arr, 90)

    print(f"\n{'=' * 65}")
    print(f"  RESULTADOS DE LA EVALUACION ({NUM_EPISODIOS_EVAL} episodios)")
    print(f"{'=' * 65}")
    print(f"  Tasa de exito:              {tasa_exito:.1f}%")
    print(f"  Episodios exitosos:         {sum(resultados['exitos'])}/{NUM_EPISODIOS_EVAL}")
    print(f"  Error medio de distancia:   {error_medio:.4f} unidades")
    print(f"  Desviacion estandar error:  {error_std:.4f} unidades")
    print(f"  Mediana de distancia:       {p50:.4f} unidades")
    print(f"  Percentil 90 distancia:     {p90:.4f} unidades")
    print(f"  Recompensa media:           {recompensa_media:.2f}")
    print(f"  Mejor distancia final:      {dist_arr.min():.4f} unidades")
    print(f"  Peor distancia final:       {dist_arr.max():.4f} unidades")
    print(f"{'=' * 65}")

    # =====================================================================
    # 6. GENERAR VISUALIZACIÓN PROFESIONAL
    # =====================================================================
    graficar_profesional(resultados, ARCHIVO_TRAYECTORIA)

    # =====================================================================
    # 7. RESUMEN FINAL
    # =====================================================================
    print(f"\n[OK] Evaluacion completada con exito.")
    print(f"     Graficos generados: {ARCHIVO_TRAYECTORIA}")
    print(f"     El agente alcanzo el objetivo en {tasa_exito:.1f}% de los episodios.\n")

    env.close()


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================
if __name__ == '__main__':
    main()
