# -*- coding: utf-8 -*-
# """
# Created on 21/07/2020
# @author: Jorge Camacho
#
# funciones relacionadas con la detección de líneas A
# """
"""This module contains all functions related with A lines detection."""

from   numba import jit
import numpy as np
from scipy import signal
from    generic_functions import *
import  cv2
import  matplotlib.pyplot   as plt

def check_alines_ai(b_scan, mask,pleura_line_valid, pleura_ix, ALINE_MORPH_FILTER=None, ALINES_GROUP_TOL=None, ALINE_FACT=None):
    ALINE_MIN_UMB=0.5
    if ALINE_MORPH_FILTER == None: ALINE_MORPH_FILTER = 2

    # Variables auxiliares
    ns, nlin = b_scan.shape  # Obtengo las dimensiones de la matriz de imagen polar

    # elimino ultimas muestras para evitar falsos positivos
    mask_new = np.float32(mask[:ns - 4, :]>ALINE_MIN_UMB)
    # opening filter a la prediccion para eliminar outliers
    mask_opening = cv2.morphologyEx(mask_new, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    pleu_mean_ix=int(np.mean(np.asarray(pleura_ix)[np.nonzero(pleura_ix)]))
    #esto es solo el primer eco
    mask_zone=np.zeros_like(mask_opening)
    mask_zone[int(pleu_mean_ix*ALINE_FACT):int(pleu_mean_ix*ALINES_GROUP_TOL),:]=mask_opening[int(pleu_mean_ix*ALINE_FACT):int(pleu_mean_ix*ALINES_GROUP_TOL), :]


    a_lines_ini = np.argmax(mask_zone, axis=0)

    #vamos a por el segundo eco
    mask_zone_2 = np.zeros_like(mask_opening)
    mask_zone_2[int(pleu_mean_ix * (ALINE_FACT+1)):int(pleu_mean_ix * (ALINES_GROUP_TOL+1)), :] = mask_opening[int(
        pleu_mean_ix * (ALINE_FACT+1)):int(pleu_mean_ix * (ALINES_GROUP_TOL+1)), :]
    a_lines_ini_2 = np.argmax(mask_zone_2, axis=0)
    #si se permite por tamaño de frame se busca un tercer eco
    if pleu_mean_ix * (ALINES_GROUP_TOL+2) < ns:
        mask_zone_3 = np.zeros_like(mask_opening)
        mask_zone_3[int(pleu_mean_ix * (ALINE_FACT+2)):int(pleu_mean_ix * (ALINES_GROUP_TOL+2)), :] = mask_opening[int(
            pleu_mean_ix * (ALINE_FACT+2)):int(pleu_mean_ix * (ALINES_GROUP_TOL+2)), :]
        a_lines_ini_3 = np.argmax(mask_zone_3, axis=0)

    if np.any(a_lines_ini) or np.any(a_lines_ini_2):
        # Aplico dos filtros morfológicos: CLOSE para cerrar huecos entre líneas marcadas como B y OPEN para eliminar puntos aislados
        a_lines = closing_filter(a_lines_ini, ALINE_MORPH_FILTER)
        a_lines = opening_filter(a_lines, ALINE_MORPH_FILTER)
        a_lines_2 = closing_filter(a_lines_ini_2, ALINE_MORPH_FILTER)
        a_lines_2 = opening_filter(a_lines_2, ALINE_MORPH_FILTER)
        if pleu_mean_ix * ALINES_GROUP_TOL * 3 < ns:
            a_lines_3 = closing_filter(a_lines_ini_3, ALINE_MORPH_FILTER)
            a_lines_3 = opening_filter(a_lines_3, ALINE_MORPH_FILTER)
        a_lines_tot= np.zeros_like(a_lines)
        for i in range(nlin): #Aqui estamos priorizando a marcar las lineas a superiores, es decir las mas cercanas a la pleura
            if a_lines[i]:
                a_lines_tot[i]=a_lines[i]
            elif a_lines_2[i]:
                a_lines_tot[i] = a_lines_2[i]
            elif pleu_mean_ix * ALINES_GROUP_TOL * 3 < ns and a_lines_3[i]:
                a_lines_tot[i] = a_lines_3[i]
        a_lines_out = (a_lines_tot * pleura_line_valid).astype(int)#linea A si se detecta pleura
        a_lines_val = a_lines_out.astype(bool)

    else:

        a_lines_val = np.zeros(nlin, 'bool')  # Variable de salida para todas las secciones de la pleura
        a_lines_out = np.zeros(nlin,dtype='int')
    return a_lines_out, a_lines_val


def detect_alines(b_scan, b_scan_val, pleura_ix, pleura_amp, pleura_lim_val, pleura_sections, mm2px, nlin, ALINE_Y_TOL = None, ALINE_FACT = None, ALINE_COEF = None, ALINE_Q1 = None,
                  ALINE_RANGE_PEAK = None, ALINES_SIZE = None, ALINES_GROUP_TOL = None, ALINE_PEAK_WIDTH_MAX = None,
                  ALINE_PEAK_WIDTH_MIN = None, ALINE_PEAK_UMB = None, ALINE_SMOOTH_FILTER = None):
    """Main function to detect A lines. Look for a single A-line on each A-scan at twice the depth of the pleura.
        We look for a maximum in a window, group large intervals and then measure the Q factor over the average A-Scan in the interval.

        .. tabularcolumns:: |\Y{0.3}|\Y{0.7}|

        ========================         ================================================================================================
        **Parameters**

            ALINE_Y_TOL                  Size of the line search window in mm (pleura_ix * ALINE_FACT +- ALINE_TOL)
            ALINE_FACT                   Distance at which we look for line A with respect to the pleura
            ALINE_COEF                   Minimum amplitude of an A-line with respect to the pleura
            ALINE_Q1                     Minimum Q factor
            ALINE_RANGE_PEAK             Range around the peak for the calculation of the Q factor (mm)
            ALINES_SIZE                  Minimum width of line A horizontally (lines)
            ALINES_GROUP_TOL             Tolerance of the Y-peak position for defining a continuous A-line
            ALINE_PEAK_WIDTH_MAX         Half of the maximum peak width to be considered A-line (mm)
            ALINE_PEAK_WIDTH_MIN         Half of the minimum peak width to be considered A-line (mm)
            ALINE_PEAK_UMB               Threshold at which I measure beak width
            ALINE_SMOOTH_FILTER          Line smoothing filter A (2n+1) (note: I am not using it. I do it after the morphological filter)
        ========================         ================================================================================================

        """
    # Por ahora busco una sóla línea A en cada A-Scan al doble de profundidad que la pleura
    # Busco máximo a lo bruto en una ventana, agrupar intervalos grandes y después medir el Q sobre el A-Scan medio en el inervalo.

    if ALINE_Y_TOL == None:      ALINE_Y_TOL        = 4     # Tamaño de la ventana de búsqueda de las líneas en mm (pleura_ix * ALINE_FACT +- ALINE_TOL)
    if ALINE_FACT == None:       ALINE_FACT         = 1.25  # Distancia a la que busco la línea A con respecto a la pleura
    if ALINE_COEF == None:       ALINE_COEF         = 0.25  # Amplitud mínima de una línea A con respecto a la pleura
    if ALINE_Q1 == None:         ALINE_Q1           = 8#12  # 8:nigun falso positivo en Blines  5:ningún falso negativo en Alines
    if ALINE_RANGE_PEAK == None: ALINE_RANGE_PEAK   = 2.5   # Rango entorno al pico para el cálculo del factor Q (mm)
    if ALINES_SIZE == None:      ALINES_SIZE        = 8     # anchura mínima de la línea A en horizontal (líneas)
    if ALINES_GROUP_TOL == None: ALINES_GROUP_TOL   = 1.5#2.5#1.5   # Tolerancia de la posición del pico en Y para definir una línea A continua
    if ALINE_PEAK_WIDTH_MAX == None: ALINE_PEAK_WIDTH_MAX = 4    # Mitad del ancho del pico máximo para considerarlo A-line (mm)
    if ALINE_PEAK_WIDTH_MIN == None: ALINE_PEAK_WIDTH_MIN = 0.75#1    # Mitad del ancho del pico mínima para considerarlo A-line (mm)
    if ALINE_PEAK_UMB == None:       ALINE_PEAK_UMB       = 0.8   # Umbral al que mido el ancho del pico
    if ALINE_SMOOTH_FILTER == None:  ALINE_SMOOTH_FILTER  = 5     # Filtro de suavizado de líneas A (2n+1) (nota: no lo estoy usando. Lo hago después del filtro morfológico)

    # Convierto de mm a muestras
    ALINE_Y_TOL_n          = int(ALINE_Y_TOL * mm2px)
    ALINES_GROUP_TOL_n     = int(ALINES_GROUP_TOL * mm2px)
    ALINE_RANGE_PEAK_n     = int(ALINE_RANGE_PEAK * mm2px)
    ALINE_PEAK_WIDTH_MAX_n = int(ALINE_PEAK_WIDTH_MAX * mm2px)
    ALINE_PEAK_WIDTH_MIN_n = int(ALINE_PEAK_WIDTH_MIN * mm2px)

    # Reservo memoria para las variables de salida
    a_lines_ix_out  = np.zeros(nlin, 'int')
    a_lines_val_out = np.zeros(nlin, 'bool')

    # Análisis independiente en cada sub-sección de la pleura
    for sec in range(pleura_sections):

        # Reservo memoria
        a_scan_w   = np.zeros([ALINE_Y_TOL_n + 5 * ALINE_Y_TOL_n, nlin]) # Matriz que contendrá todas las señales en la ventana
        a_lines_ix  = np.zeros(nlin, dtype='int')   # Índice a la posición de la línea A
        a_lines_val = np.zeros(nlin, dtype='bool')  # Bandera de línea A detectada

        # Recorro toda la pleura
        for j in range(pleura_lim_val[0, sec], pleura_lim_val[1, sec] + 1):

            ascan = b_scan[b_scan_val[:, j], j]       # Copio el A-Scan actual
            ixc = int((ALINE_FACT + 1) * pleura_ix[j])      # Índice al centro de la ventana
            w1 = np.maximum(0,  ixc - ALINE_Y_TOL_n)  # Inicio de la venana
            w2 = np.minimum(ascan.size, ixc + ALINE_Y_TOL_n)      # Final de la ventana corta
            w3 = np.minimum(ascan.size, ixc + 5 * ALINE_Y_TOL_n)  # Final de la ventana larga

            if w2 > w1: # Si el A-Scan es muy corto w1 > w2 y no puedo evaluar

                a_lines_ix[j]    = np.argmax(ascan[w1:w2+1]) + w1 # Busco la posición del máximo en la ventana
                a_lines_val[j]   = 1                            # Por defecto marco la línea como A-line

                a_scan_w[0:w3-w1, j] = ascan[w1:w3]  # guardo una ventana más larga para comparar con la zona lejana

        # Eliminación de falsos positivos:
        # - Lineas A muy cortas en horizontal (ALINES_SIZE)
        # - Si el ancho (en profundidad) del pico es muy corto : tiene que tener el ancho de la pleura o más, sino es ruido
        # - Si el ancho (en profundidad) del pico es muy largo : por ejemplo una línea B, donde en realidad no tengo un pico porque es ruido blanco
        # - Si la amplitud es muy baja con respecto a la pleura (las líneas A tienen que ser brillantes)

        g, n, ix = busca_grupos(a_lines_ix, ALINES_GROUP_TOL_n, 2, 1) # Busco grupos con poca diferencia en Y para considerarlos líneas A

        for k in range(n.size):  # Para cada grupo

            if (n[k] >= ALINES_SIZE) and k != 0:  # Si es un grupo grande y cumple el criterio de continuidad

                # Calculo el A-Scan promedio del grupo, y sobre ese mido el ancho del pico y el factor Q para saber si es una
                # réplica de la pleura o es un artefacto (p.ej. ruido impulsivo en varias lineas consecutivas)

                ascan_sum = np.mean(a_scan_w[:, g == k], 1)                # A-Scan promedio del grupo
                ix_max_rf = np.argmax(ascan_sum[0:2 * ALINE_Y_TOL_n + 1])  # Posición del máximo en la ventana corta
                amax_rf   = np.max(ascan_sum[0:2 * ALINE_Y_TOL_n + 1])     # Amplitud del máximo en la ventana corta

                # Mido el ancho del pico
                ixw = ix_max_rf                 # Empiezo en la posición del pico
                umb = amax_rf * ALINE_PEAK_UMB  # Umbral para medir el ancho con respecto al valor de pico
                while (ascan_sum[ixw] > umb) and (ixw < ascan_sum.size - 1):
                    ixw = ixw + 1
                peak_width = ixw - ix_max_rf

                # Para medir la relación entre el pico y el fondo de ruido tengo que eliminar la baja frecuancia en el A-Scan
                ascan_sum = moving_substract(ascan_sum, 2 * ALINE_RANGE_PEAK_n)  # filtro paso-alto para elminiar tendencias y poder medir varianzas
                ascan_sum = ascan_sum * (ascan_sum > 0)                          # Elimino los valores negativos que resultan del filtrado

                # Vuelvo a buscar el máximo en la ventana corta sobre la señal filtrada (debería coincidir con el anterior, pero por si acaso ...)
                ix_max = np.argmax(ascan_sum[0:2 * ALINE_Y_TOL_n + 1])  # Posición del máximo
                amax   = np.max(ascan_sum[0:2 * ALINE_Y_TOL_n + 1])     # Valor del máximo

                # Intervalo en torno al pico para excuirlo del cálculo de la media y std
                w2_e = np.minimum(ascan_sum.size - 1, ix_max + ALINE_RANGE_PEAK_n).astype('int')

                amed = np.mean(ascan_sum[w2_e:ascan_sum.size])  # Valor medio fuera de la ventana
                q = amax / amed                                 # Factor Q del pico

                # Verifico que el pico cumple con todas las condiciones:
                # - Q muy alto (> ALINE_Q2)
                # - Q alto (> ALINE_Q1), ancho dentro de los márgenes y línea brillante
                ival =  ((amax_rf > ALINE_COEF * np.mean(pleura_amp[g == k]))
                        and (q > ALINE_Q1)
                        and (peak_width < ALINE_PEAK_WIDTH_MAX_n)
                        and (peak_width > ALINE_PEAK_WIDTH_MIN_n))

                a_lines_val[g == k] = ival

            else: # La línea A no es lo suficientemente ancha en horizontal
                a_lines_val[g == k] = 0

        # # Filtro para suavizar las líneas A
        # if np.sum(a_lines_val) > 2 * ALINE_SMOOTH_FILTER + 1:
        #     a_lines_ix[a_lines_val] = moving_average(a_lines_ix[a_lines_val], ALINE_SMOOTH_FILTER) # Filtro de media móvil para suavizar las líneas A

        # Asigno las variables de salida
        a_lines_ix_out  = a_lines_ix_out + a_lines_ix
        a_lines_val_out = np.logical_or(a_lines_val_out, a_lines_val)

    return a_lines_ix_out, a_lines_val_out

def filter_alines_sequence(alines_ix, alines_val, nlin, ALINES_CLOSE_FILTER = None, ALINES_OPEN_FILTER = None, ALINE_SMOOTH_FILTER = None):
    """Morphological filter to close gaps and eliminate outliers. Requires 3 frames to operate."""
    # Filtro morfológico para cerrar huecos y eliminar outliers. Necesita 3 frames para operar

    if ALINES_CLOSE_FILTER == None: ALINES_CLOSE_FILTER = np.ones([2,3],np.uint8)  # Filtro de "close"
    if ALINES_OPEN_FILTER == None:  ALINES_OPEN_FILTER  = np.ones([1,3],np.uint8)  # Filtro de "open"
    if ALINE_SMOOTH_FILTER == None:  ALINE_SMOOTH_FILTER = 5  # Filtro de suavizado de líneas A (2n+1)

    tmp             = cv2.morphologyEx(alines_val.astype('uint8'), cv2.MORPH_CLOSE, ALINES_CLOSE_FILTER)
    alines_val[:,1] = tmp[:,1] # Me quedo sólo con la línea central porque la anterior y la última están afectadas por el transitorio del filtro
    tmp             = cv2.morphologyEx(alines_val.astype('uint8'), cv2.MORPH_OPEN, ALINES_OPEN_FILTER).astype('bool')
    alines_val_out  = tmp[:,1] * (alines_ix > 0) # Las líneas que tienen el índice en 0 no las puedo usar

    # Filtro cada línea A por separado para no tener transitorios entre líneas
    #g, n, ix = busca_grupos(alines_val_out, 1, 0, 0)  # Busco grupos con poca diferencia en Y para considerarlos líneas A
    g, n, ix = busca_grupos(alines_ix * alines_val_out, 20, 2, 1)  # Busco grupos con poca diferencia en Y para considerarlos líneas A
    alines_ix_out = np.zeros(nlin, dtype='int')

    for k in range(1,n.size):
        # Filtro para suavizar las líneas A
        if n[k] > 2 * ALINE_SMOOTH_FILTER + 1:
            alines_ix_out[g == k] = moving_average(alines_ix[g == k], ALINE_SMOOTH_FILTER) # Filtro de media móvil para suavizar las líneas A
        else:
            alines_ix_out[g == k] = alines_ix[g == k]

    # plt.figure(101).clear()
    # plt.subplot(131); plt.imshow(alines, aspect='auto')
    # plt.subplot(132); plt.imshow(tmp, aspect='auto')
    # plt.subplot(133); plt.imshow(alines_out, aspect='auto')
    # plt.pause(0.01)

    return alines_ix_out, alines_val_out