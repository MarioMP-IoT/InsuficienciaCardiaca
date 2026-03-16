# -*- coding: utf-8 -*-
# """
# Created on 21/07/2020
# @author: Jorge Camacho
#
# funciones relacionadas con la detección de líneas B
# """
"""This module contains all functions related with B lines detection."""
import numpy as np
from scipy import stats as stats
import cv2
from generic_functions import *
from scipy import signal as sig
import matplotlib.pyplot as plt

def detect_blines(b_scan, b_scan_val, b_scan_x, pleura_ix, pleura_line_val, pleura_amp, pleura_lim, pleura_sections, mm2px,
                  BLINES_R0 = None, BLINES_SLOPE = None, BLINES_STD = None, BLINES_UMB_K = None,
                  BLINES_N_UMB = None, BLINES_ASCAN_LENGTH = None, BLINE_REG_POINTS = None, BLINE_MORPH_FILTER = None,
                  BLINE_WIDTH_MIN = None):
    """Main function to detect B lines.

        ========================         ================================================================================================
        **Parameters**

            BLINES_R0                       Initial range after pleura
            BLINES_SLOPE                    Maximum slope to consider line B
            BLINES_STD                      Maximum standard deviation to be considered as line B
            BLINES_UMB_K                    Threshold relative to the image mean
            BLINES_N_UMB                    Number of samples below the threshold I tolerate to be line B
            BLINES_ASCAN_LENGTH             Minimal depth of the image with respect to pleura
            BLINE_REG_POINTS                Number of samples for linear regression calculation
            BLINE_MORPH_FILTER              Size of open and close morphological filters (2m+1)
            BLINE_WIDTH_MIN                 Minimum width of a B line (mm)
        ========================         ================================================================================================

    """

    if BLINES_R0 == None:       BLINES_R0    = 15       # Rango inicial después de la pleura
    if BLINES_SLOPE == None:    BLINES_SLOPE = -0.125   # Pendiente máxima para considerar línea B
    if BLINES_STD == None:      BLINES_STD   = 20       # Desviación estándar máxima para considerar que es línea B
    if BLINES_UMB_K == None:    BLINES_UMB_K = 0.75#0.8      # Umbral relativo a la media de la imagen
    if BLINES_N_UMB == None:    BLINES_N_UMB = 30       # Número de muestras por debajo del umbral que tolero para ser línea B
    if BLINES_ASCAN_LENGTH == None: BLINES_ASCAN_LENGTH = 1.25 # Profundidad mínima de la imagen con respecto a la pleura
    if BLINE_REG_POINTS == None:  BLINE_REG_POINTS = 50     # Número de muestras para el cálculo de la regresión lineal
    if BLINE_MORPH_FILTER == None:  BLINE_MORPH_FILTER = 2  # Tamaño de los filtros morfológicos de open y close (2m+1)
    if BLINE_WIDTH_MIN == None:     BLINE_WIDTH_MIN   = 3  # Anchura mínima de una línea B (mm)

    # Variables auxiliares
    ns, nlin = b_scan.shape  # Obtengo las dimensiones de la matriz de imagen polar

    # #TODO: OJO, prueba de filtro lateral
    # pru_fil = 3 # tamaño del filtro 2n+1
    # for i in range(ns):
    #     b_scan[i,:] = moving_average(b_scan[i,:],pru_fil)


    #Conversión de mm a píxeles
    BLINES_R0_int = int(BLINES_R0 * mm2px)

    b_lines_out = np.zeros(nlin, 'bool') # Variable de salida para todas las secciones de la pleura

    for k in range(pleura_sections):

        # Conversión de la anchura mínima de mm a líneas. Hay que tener en cuenta la profundidad de la pleura para la conversión
        ixc = int(nlin / 2)  # Índice a la línea central del barrido
        pleura_ix_mean = int(np.mean(pleura_ix[pleura_lim[0,k]:pleura_lim[1,k]]))  # Profundidad media de la pleura
        dx = b_scan_x[pleura_ix_mean, ixc + 1] - b_scan_x[pleura_ix_mean, ixc]  # Distancia horizontal entre líneas en el centro de la imagen
        BLINES_WIDTH_MIN_n = int(BLINE_WIDTH_MIN / (dx / mm2px))  # Convierto la anchura mínima a número de líneas

        # Calculo el valor medio de la imagen por debajo de la pleura y defino el umbral de amplitud
        img_med = 0
        for i in range(pleura_lim[0,k], pleura_lim[1,k]+1):
            ascan     = b_scan[pleura_ix[i]:, i]            # A-Scan desde la pleura
            ascan_val = b_scan_val[pleura_ix[i]:, i]        # Muestras válidas
            if ascan_val.any() == True:
                img_med = img_med + np.mean(ascan[ascan_val])   # Valor medio de cada A-Scan
        img_med = img_med / (pleura_lim[1,k]-pleura_lim[0,k]+1) / np.max(pleura_amp[pleura_line_val]) # Valor medio de la imagen con respecto al máximo de la pleura

        BLINES_UMB = img_med * BLINES_UMB_K  # Valor minimo de la línea B con respecto a la pleura en función del brillo de la imagen

        # Verifico que el rango en general no sea muy corto. Al menos el punto medio de la pleura tiene que cumplir con el rango mínimo
        if np.mean(pleura_ix[pleura_line_val]) * (1 + BLINES_ASCAN_LENGTH) > ns:
            raise Exception('Imagen demasiado corta para detectar líneas B')

        # Recorro las líneas válidas buscando líneas B
        b_lines = np.zeros(nlin, dtype='bool') # Bandera de línea B
        for j in range(pleura_lim[0,k], pleura_lim[1,k]+1):

            ascan_full = b_scan[pleura_ix[j]:, j]       # A-Scan desde la pleura hasta el final
            ascan_val  = b_scan_val[pleura_ix[j]:, j]   # Muestras válidas del A-Scan
            ascan = ascan_full[ascan_val]               # Ascan sólo de muestras válidas
            r     = np.arange(ascan.size)               # Vector índice de muestras para ajuste por mínimos cuadrados

            if ascan.size > BLINES_R0_int + BLINE_REG_POINTS:  # si el A-scan es más corto que la zona muerta más las muestras a interpolar, no puedo analizar

                vmax = pleura_amp[j]  # valor máximo de la pleura

                # Ajusto el A-Scan desde R0 en adelante a una recta

                #OLD --> slope, intercept, r_value, p_value, std_err = stats.linregress(r[BLINES_R0_int::BLINE_DECIMATE], ascan[BLINES_R0_int::BLINE_DECIMATE])

                # Calculo el factor de diezmado para quedarme con BLINE_REG_PPOINTS muestras
                decimate = np.ceil(ascan[BLINES_R0_int:].size / BLINE_REG_POINTS).astype('int')

                # Calculo la regresión lineal todo: esta es la funcón que consume más tiempo. Pasar de 'linregress' a 'polyfit' duplicó la velocidad
                coef = np.polyfit(r[BLINES_R0_int::decimate], ascan[BLINES_R0_int::decimate], 1)

                slope = coef[0]      # Pendiente de la resta de ajuste
                intercept = coef[1]  # Ordenada en el origen

                # Calculo la desviación estándar del ajuste. Si es muy alta no es una línea B, porque no es ruido blanco.
                err = ascan[BLINES_R0_int::1] - (r[BLINES_R0_int::1] * slope + intercept)  # error absoluto
                err_std = np.std(err)  # Desviación estándar del error de ajuste

                # Verifico las condiciones para ser línea B
                ok_slope  = slope > BLINES_SLOPE # La pendiente supera el umbral
                ok_umb    = (np.sum(ascan < vmax * BLINES_UMB) < BLINES_N_UMB) and \
                            (np.sum(ascan[0:int(ascan.size / 2)] < vmax * BLINES_UMB) < BLINES_N_UMB / 3)  # Agrego la condición de que no se acumulen puntos no válidos en la primera parte de la imagen
                ok_std    = (err_std < BLINES_STD)                           # La desviación estándar es menor que un umbral
                ok_length = ascan.size > BLINES_ASCAN_LENGTH * pleura_ix[j]  # El número de muestras del A-Scan tiene que ser mayor al doble de la pleura para poder buscar líneas A.

                b_lines[j] = ok_slope & ok_umb & ok_std & ok_length #Marco la línea B

        # Aplico dos filtros morfológicos: CLOSE para cerrar huecos entre líneas marcadas como B y OPEN para eliminar puntos aislados
        b_lines = closing_filter(b_lines, BLINE_MORPH_FILTER)
        b_lines = opening_filter(b_lines, BLINE_MORPH_FILTER).astype('bool')

        # Las líneas B con menos de BLINES_WIDTH_MIN se eliminan
        g, n, ix = busca_grupos(b_lines, 1, 0, 0)  # busco las zonas continuas válidas
        if n.size > 0: #Hay líneas B
            for j in range(1,n.size):
                if n[j] < BLINES_WIDTH_MIN_n:
                    b_lines[ix[0,j]:ix[1,j]+1] = False

        # Asigno al vector de salida
        b_lines_out = np.logical_or(b_lines_out, b_lines)



    return b_lines_out

def check_blines_ai(b_scan,mask,pleura_line_valid,pleura_ix,pleura_sections, pleura_lim_valid, pleura_amp,  BLINE_MORPH_FILTER=None):
    BLINE_MIN_UMB = 0.5 #Umbral para aplicar a la salida de la red
    BLINES_STD = 23 #23
    BLINES_R0 = 15  # 0#15  # Rango inicial después de la pleura a partir del cual aplico la regresión lineal
    BLINES_SLOPE=-0.8
    #defino un umbral dinamico en funcion del valor medio de la imagen en la parte central (de la muestra 100-500)
    mean_value_bscan=np.mean(b_scan[100:500,:])
    if mean_value_bscan<=255 and mean_value_bscan>170:
        BLINES_MEAN_THR = 0.6
    elif mean_value_bscan<=170 and mean_value_bscan>127.5:
        BLINES_MEAN_THR = 0.55
    elif mean_value_bscan<=127.5 and mean_value_bscan>85:
        BLINES_MEAN_THR = 0.50
    else:
        BLINES_MEAN_THR=0.45 #porcentaje threshold de amplitud media de ascan con respecto pleura para considerar linea b
    if BLINE_MORPH_FILTER == None: BLINE_MORPH_FILTER = 2

    # Variables auxiliares
    ns, nlin = b_scan.shape  # Obtengo las dimensiones de la matriz de imagen polar
    #TODO: NECESITO NORMALIZAR LA IMAGEN PARA EVITAR QUE EL POSTPROCESAMIENTO ME FASTIDIE LA PREDICCION
    minimum = np.min(b_scan)
    maximum = np.max(b_scan)
    b_scan = 255*((b_scan - minimum) / (maximum - minimum))
    # elimino ultimas muestras para evitar falsos positivos
    mask_new = np.float32(mask[:ns - 4, :] > BLINE_MIN_UMB)
    # opening filter a la prediccion para eliminar outliers
    mask_opening = cv2.morphologyEx(mask_new, cv2.MORPH_OPEN, np.ones((6, 3), np.uint8), iterations=1)
    # b_lines_out = np.zeros(nlin, 'bool')  # Variable de salida para todas las secciones de la pleura

    # Verificar si hay más de muestras True en cada columna
    column_sums = np.sum(mask_opening, axis=0)  # Suma a lo largo de las filas
    b_lines_ini = column_sums > 15 #Numero de muestras positivas por linea para contar como B line en la mascara

    if np.any(b_lines_ini):
        # Aplico dos filtros morfológicos: CLOSE para cerrar huecos entre líneas marcadas como B y OPEN para eliminar puntos aislados
        b_lines = closing_filter(b_lines_ini, BLINE_MORPH_FILTER)
        b_lines = opening_filter(b_lines, 1).astype('bool')
        b_lines_out = b_lines * pleura_line_valid  # solo hay linea B si se detecta pleura
        #compruebo la desviacion estandar de cada linea a ver si cumple el criterio en una ventana desde la pleura hasta la mitad de distancia del final de la imagen
        # Calcular la mitad del tamaño vertical de la imagen
        mid_img_height = ns // 2

        b_line_ok = np.zeros(nlin).astype('bool')
        slope_ok = np.zeros(nlin).astype('bool')

        for npleu in range(pleura_sections):

            pleu_mean_amp=np.mean(pleura_amp[pleura_lim_valid[0][npleu]:pleura_lim_valid[1][npleu]])

            for line in range(pleura_lim_valid[0][npleu],pleura_lim_valid[1][npleu]+1): #recorremos cada pleura detectada

                if b_lines_out[line]:
                    pleura_idx = pleura_ix[line]
                    # Escogemos un numero de muestras fijas para evaluar pendiente y linea B
                    final_sample = pleura_idx + BLINES_R0 + 200
                    region = b_scan[pleura_idx + BLINES_R0:final_sample, line]

                    # Ajustamos una línea recta (grado 1) a la señal de esta región
                    x_vals = np.arange(pleura_idx + BLINES_R0, final_sample)
                    coef = np.polyfit(x_vals, region, 1)  # Coeficientes de la recta ajustada
                    slope = coef[0]
                    linea_ajustada = np.polyval(coef, x_vals)  # Valores de la recta ajustada
                    mean = np.mean(linea_ajustada)
                    # Calculamos el error (diferencia entre la señal y la línea ajustada)
                    error = region - linea_ajustada

                    # Calculamos la desviación estándar del error
                    std_error = np.std(error)
                    # Si la desviación estándar es menor al umbral, consideramos que hay una línea B
                    if std_error < BLINES_STD and mean > pleu_mean_amp*BLINES_MEAN_THR:
                        b_line_ok[line] = True
                    else:
                        b_line_ok[line] = False
                    if slope>BLINES_SLOPE:
                        slope_ok[line] = True
                    else:
                        slope_ok[line] = False

        b_lines_out = b_lines_out * b_line_ok #  * slope_ok
    else:

        b_lines_out = np.zeros(nlin, 'bool')  # Variable de salida para todas las secciones de la pleura

    return b_lines_out





def detect_blines_v2(b_scan, b_scan_time, b_scan_val,pleura_ix, pleura_line_val, pleura_amp, pleura_lim, pleura_sections, pleura_ireg, mm2px, ix_frame = None,
                  BLINES_R0 = None, BLINES_SLOPE = None, BLINES_STD = None, BLINES_UMB_K = None,
                  BLINES_N_UMB = None, BLINES_ASCAN_LENGTH = None, BLINE_REG_POINTS = None, BLINE_MORPH_FILTER = None,
                  BLINE_WIDTH_MIN = None, BLINES_SLOPE_1=None, BLINES_SLOPE_2=None):
    """Main function to detect B lines.

        ========================         ================================================================================================
        **Parameters**

            BLINES_R0                       Initial range after pleura
            BLINES_SLOPE                    Maximum slope to consider line B
            BLINES_STD                      Maximum standard deviation to be considered as line B
            BLINES_UMB_K                    Threshold relative to the image mean
            BLINES_N_UMB                    Number of samples below the threshold I tolerate to be line B
            BLINES_ASCAN_LENGTH             Minimal depth of the image with respect to pleura
            BLINE_REG_POINTS                Number of samples for linear regression calculation
            BLINE_MORPH_FILTER              Size of open and close morphological filters (2m+1)
            BLINE_WIDTH_MIN                 Minimum width of a B line (mm)
        ========================         ================================================================================================



    """

    if BLINES_R0 == None:       BLINES_R0    = 15       # Rango inicial después de la pleura
    if BLINES_SLOPE == None:    BLINES_SLOPE = -0.125#-0.1   # Pendiente máxima para considerar línea B
    if BLINES_STD == None:      BLINES_STD   = 20       # Desviación estándar máxima para considerar que es línea B
    if BLINES_UMB_K == None:    BLINES_UMB_K = 0.75#0.8      # Umbral relativo a la media de la imagen
    if BLINES_N_UMB == None:    BLINES_N_UMB = 30       # Número de muestras por debajo del umbral que tolero para ser línea B
    if BLINES_ASCAN_LENGTH == None: BLINES_ASCAN_LENGTH = 1.25 # Profundidad mínima de la imagen con respecto a la pleura
    if BLINE_REG_POINTS == None:  BLINE_REG_POINTS = 50     # Número de muestras para el cálculo de la regresión lineal
    if BLINE_MORPH_FILTER == None:  BLINE_MORPH_FILTER = 2#2  # Tamaño de los filtros morfológicos de open y close (2m+1)
    if BLINE_WIDTH_MIN == None:     BLINE_WIDTH_MIN   = 3  # Anchura mínima de una línea B (mm)

    if BLINES_SLOPE_1==None:       BLINES_SLOPE_1 = -0.9
    if BLINES_SLOPE_2==None:       BLINES_SLOPE_2 = -0.05
    if ix_frame==None:              ix_frame=0
    # Control de flujo
    ECHO = 0

    # Variables auxiliares
    ns, nlin = b_scan.shape  # Obtengo las dimensiones de la matriz de imagen polar

    # #TODO: OJO, prueba de filtro lateral
    # pru_fil = 3 # tamaño del filtro 2n+1
    # for i in range(ns):
    #     b_scan[i,:] = moving_average(b_scan[i,:],pru_fil)

    #todo: NEW: elimino los extremos porque tienden a dar falsos positivos de líneas B. Sacar como parámetro
    # TODO: Comentar para poder etiquetar la pleura completa
    nlin_off = 9
    pleura_line_val[0:nlin_off] = False
    pleura_line_val[-nlin_off:] = False

    #Conversión de mm a píxeles
    BLINES_R0_int = int(BLINES_R0 * mm2px)

    b_lines_out = np.zeros(nlin, 'bool') # Variable de salida para todas las secciones de la pleura
    slope_vector = np.zeros(nlin) # Vector con la pendiente en la parte final
    m2_vector = np.zeros(nlin) # vector con el valor medio de la parte final

    for k in range(pleura_sections):

        # Conversión de la anchura mínima de mm a líneas. Hay que tener en cuenta la profundidad de la pleura para la conversión
        ixc = int(nlin / 2)  # Índice a la línea central del barrido
        pleura_ix_mean = int(np.mean(pleura_ix[pleura_lim[0,k]:pleura_lim[1,k]]))  # Profundidad media de la pleura
        #TODO: Es necesario hacer una aproximacion de las siguientes 2 lineas para poder procesar imagenes capturadas
        # dx = b_scan_x[pleura_ix_mean, ixc + 1] - b_scan_x[pleura_ix_mean, ixc]  # Distancia horizontal entre líneas en el centro de la imagen
        # BLINES_WIDTH_MIN_n = int(BLINE_WIDTH_MIN / (dx / mm2px))  # Convierto la anchura mínima a número de líneas
        BLINES_WIDTH_MIN_n=4 #pongo lo mismo que en nuestros videos
        # Calculo el valor medio de la imagen por debajo de la pleura y defino el umbral de amplitud
        img_med = 0
        for i in range(pleura_lim[0,k], pleura_lim[1,k]+1):
            ascan     = b_scan[pleura_ix[i]:, i]            # A-Scan desde la pleura
            ascan_val = b_scan_val[pleura_ix[i]:, i]        # Muestras válidas
            if ascan_val.any() == True:
                img_med = img_med + np.mean(ascan[ascan_val])   # Valor medio de cada A-Scan
        img_med = img_med / (pleura_lim[1,k]-pleura_lim[0,k]+1) / np.max(pleura_amp[pleura_line_val]) # Valor medio de la imagen con respecto al máximo de la pleura

        BLINES_UMB = img_med * BLINES_UMB_K  # Valor minimo de la línea B con respecto a la pleura en función del brillo de la imagen

        # Verifico que el rango en general no sea muy corto. Al menos el punto medio de la pleura tiene que cumplir con el rango mínimo
        if np.mean(pleura_ix[pleura_line_val]) * (1 + BLINES_ASCAN_LENGTH) > ns:
            raise Exception('Imagen demasiado corta para detectar líneas B')

        # Recorro las líneas válidas buscando líneas B
        b_lines = np.zeros(nlin, dtype='bool') # Bandera de línea B
        for j in range(pleura_lim[0,k], pleura_lim[1,k]+1):

            ascan_full = b_scan[pleura_ix[j]:, j]       # A-Scan desde la pleura hasta el final
            ascan_val  = b_scan_val[pleura_ix[j]:, j]   # Muestras válidas del A-Scan
            ascan = ascan_full[ascan_val]               # Ascan sólo de muestras válidas
            r     = np.arange(ascan.size)               # Vector índice de muestras para ajuste por mínimos cuadrados

            if ascan.size > BLINES_R0_int + BLINE_REG_POINTS:  # si el A-scan es más corto que la zona muerta más las muestras a interpolar, no puedo analizar

                vmax = pleura_amp[j]  # valor máximo de la pleura

                # Ajusto el A-Scan desde R0 en adelante a una recta

                #OLD --> slope, intercept, r_value, p_value, std_err = stats.linregress(r[BLINES_R0_int::BLINE_DECIMATE], ascan[BLINES_R0_int::BLINE_DECIMATE])

                #Calculo el valor medio del segundo tramo
                m2 = np.mean(ascan[BLINES_R0_int:])
                m2_vector[j] = m2

                # Calculo el factor de diezmado para quedarme con BLINE_REG_PPOINTS muestras
                decimate = np.ceil(ascan[BLINES_R0_int:].size / BLINE_REG_POINTS).astype('int')

                # Calculo la regresión lineal todo: esta es la funcón que consume más tiempo. Pasar de 'linregress' a 'polyfit' duplicó la velocidad
                coef = np.polyfit(r[BLINES_R0_int::decimate], ascan[BLINES_R0_int::decimate], 1)

                # coef_2 = np.polyfit(r[BLINES_R0_int::decimate], ascan[BLINES_R0_int::decimate], 2)
                # # if j == 79:
                # #     print(coef_2[0])

                slope = coef[0]      # Pendiente de la resta de ajuste
                intercept = coef[1]  # Ordenada en el origen
                slope_vector[j] = slope

                #NUEVO: PENDIENTE DEL PRIMER TRAMO
                # Calculo el factor de diezmado para quedarme con BLINE_REG_PPOINTS muestras en el primer tramo
                decimate = np.ceil(BLINES_R0_int / BLINE_REG_POINTS).astype('int')
                # Calculo la regresión lineal
                coef_1      = np.polyfit(r[:BLINES_R0_int:decimate], ascan[:BLINES_R0_int:decimate], 1)
                slope_1     = coef_1[0]  # Pendiente de la resta de ajuste
                intercept_1 = coef_1[1]  # Ordenada en el origen

                # Calculo la desviación estándar del ajuste. Si es muy alta no es una línea B, porque no es ruido blanco.
                err = ascan[BLINES_R0_int::1] - (r[BLINES_R0_int::1] * slope + intercept)  # error absoluto
                err_std = np.std(err)  # Desviación estándar del error de ajuste

                ok_std = True

                # if ns / pleura_ix[j] - 1 < 1.5:
                #     # Si es pleura profunda pido línea más clara
                #     umb_slope = 0
                # else:
                #     umb_slope = -0.1
                umb_slope = BLINES_SLOPE #-1#-0.1

                # # Verifico las- condiciones para ser línea B
                #if slope_1 > -0.7 and coef_2[0] > 0:
                if slope_1 > BLINES_SLOPE_1: #-2.5: #-0.9:  #-0.7:
                #Si la primer pendiente es muy empinada NO es línea B (típico en A-Scans oscuros)
                    if m2 > vmax * 0.25:
                        #Línea brillante, permito slope más baja
                        if not pleura_ireg[j]: #todo: esto no está muy claro. Parece afectar a pocos casos
                            ok_slope = slope > BLINES_SLOPE_2 #-1#-0.05 # La pendiente supera el umbral
                        else:
                            ok_slope = slope > umb_slope  # La pendiente supera el umbral
                        if not ok_slope and ECHO:
                            print('({},{}) BLine: Descarto por pendiente de línea brillante (slope = {:.3f})'.format(
                                ix_frame, j, slope))

                    elif m2 > vmax * 0.1:#0.15: #todo: ojo con ésto, puede dar muchos falsos positivos
                        # Si es poco brillante y está en el borde la descarto, suele dar falsos positivos
                        if j < 10 or j > nlin - 10:
                            ok_slope = False #todo: chapuza, poner una variable específica si al final queda este criterio
                            print('>>>> Descartando por detección en borde')
                        else:
                            #Línea poco brillange, exijo pendiente más alta a no ser que sea
                            if slope > umb_slope: #0:
                                if slope > -0.05:
                                    ok_slope = 1
                                else:
                                    ok_slope = 1
                                    # if slope_1 > -0.1:
                                    #     ok_slope = True # La pendiente supera el umbral más exigente y la pendiente 1 no es muy pronunciada
                                    # else:
                                    #     ok_slope = False
                                    #     if ECHO: print('({},{}) BLine: Descarto por línea oscura con mucha pendiente_1 (slope_1 = {:.3f})'.format(ix_frame, j, slope_1))
                            else:
                                ok_slope = False
                                if ECHO: print('({},{}) BLine: Descarto por pendiente de línea oscura (slope = {:.3f})'.format(ix_frame, j, slope))
                                # print("Poco brillante y poca pendiente")
                                # if slope > -0.1 and m2 / vmax > img_med:
                                #     ok_slope = 1
                                # todo: estas son las que podría pedir menos pendiente si slope_1 = slpe_2
                                # todo: o podría mirar patrón lateral, proque suelen ser más brilantes que el fondo
                    else:
                        #Línea demasiado oscura
                        if ECHO: print('({},{}) BLine: Descarto por línea oscura (m2 = {:.3f})'.format(ix_frame,j,m2))
                        ok_slope = False
                else:
                    if ECHO: print('({},{}) BLine: Descarto por slope_1 muy empinada (slope_1 = {:.3f})'.format(ix_frame,j, slope_1))
                    # Demasiado pendiente en zona 1
                    ok_slope = False

                ok_umb    = (np.sum(ascan < vmax * BLINES_UMB) < BLINES_N_UMB) and \
                            (np.sum(ascan[0:int(ascan.size / 2)] < vmax * BLINES_UMB) < BLINES_N_UMB / 3)  # Agrego la condición de que no se acumulen puntos no válidos en la primera parte de la imagen

                if ok_umb == 0 and ECHO:
                    print('({},{}) BLine: Descarto por umbral ({:.3f} > {:.3f})'.format(ix_frame,j, np.sum(ascan < vmax * BLINES_UMB),BLINES_N_UMB))

                #ok_std    = (err_std < BLINES_STD)                           # La desviación estándar es menor que un umbral
                ok_length = ascan.size > BLINES_ASCAN_LENGTH * pleura_ix[j]  # El número de muestras del A-Scan tiene que ser mayor al doble de la pleura para poder buscar líneas A.

                if ok_length == 0 and ECHO:
                    print('({},{}) BLine: Descarto por largo ({:.3f} > {:.3f})'.format(ix_frame,j, ascan.size, BLINES_ASCAN_LENGTH * pleura_ix[j]))

                b_lines[j] = ok_slope & ok_umb & ok_std & ok_length #Marco la línea B

                if b_lines[j] == 1 and ECHO:
                    print('({},{}) BLine: Linea B sospechosa slope = {:.3f} slope_1 = {:.3f}'.format(ix_frame, j, slope, slope_1))

        # Aplico dos filtros morfológicos: CLOSE para cerrar huecos entre líneas marcadas como B y OPEN para eliminar puntos aislados
        b_lines = closing_filter(b_lines, BLINE_MORPH_FILTER)
        b_lines = opening_filter(b_lines, BLINE_MORPH_FILTER).astype('bool')

        # Varios criterios para eliminar falsos positivos
        g, n, ix = busca_grupos(b_lines, 1, 0, 0)  # busco las zonas continuas válidas
        if ECHO: print('({}) grupos líneas B = {}'.format(ix_frame, len(n)-1))
        if n.size > 0: #Hay líneas B
            for j in range(1,n.size):
                # Si no supera el ancho mínimo la elimino
                if n[j] < BLINES_WIDTH_MIN_n:
                    b_lines[ix[0,j]:ix[1,j]+1] = False
                    if ECHO: print('({},bline_{}) Descartando por ancho mínimo'.format(ix_frame, j))
                #
                # # Si está en un borde la imagen la elimino. Dan muchas veces problemas y no sé bien porqué
                # elif ix[0,j] < 5 or ix[1,j] > nlin-5:
                #     b_lines[ix[0, j]:ix[1, j] + 1] = False
                #     print('>>>> Descartando por detección en borde')

                else:
                    amedio = np.mean(b_scan[:, ix[0,j]:ix[1,j]+1], 1)
                    slope_medio = np.mean(slope_vector[ix[0,j]:ix[1,j]+1])
                    m2_medio = np.mean(m2_vector[ix[0,j]:ix[1,j]+1])
                    vmax_medio = np.mean(pleura_amp[ix[0,j]:ix[1,j]+1])

                    r      = np.arange(amedio.size)
                    pleu = np.mean(pleura_ix[ix[0,j]:ix[1,j]+1]).astype(int)

                    # amedio_time = np.mean(b_scan_time[:, ix[0,j]:ix[1,j]+1, :], 1)
                    # amedio_dif  = np.abs(np.diff(amedio_time,axis=1))
                    # dif_media = np.mean(amedio_dif[pleu:,:])
                    # print('Diferencia media = {}'.format(dif_media))

                    bscan_dif  = np.abs(np.diff(b_scan_time[pleu:, ix[0,j]:ix[1,j]+1, :],axis=2))
                    dif_media = np.mean(np.abs(bscan_dif))
                    if ECHO: print('({},bline_{}) Diferencia media = {}'.format(ix_frame, j-1, dif_media))


                    # Primer ajuste con respecto a una recta. Busco un sólo cruce por cero grande
                    coef_1, residuals, rank, singular_values, rcond  = np.polyfit(r[pleu + BLINES_R0_int:], amedio[pleu + BLINES_R0_int:], 1, full = True)

                    # Calculo el ancho de los cruces por cero del error para descartar las que no son ruido blanco
                    err = amedio[pleu + BLINES_R0_int:] - (coef_1[0] * r[pleu + BLINES_R0_int:] + coef_1[1])

                    g1, n1, ix1 = busca_grupos(np.sign(err), 1, 2, 0)  # busco las zonas con el mismo signo

                    ix_ordered_1 = np.flip(np.argsort(n1[1:])) + 1  # Ordeno el vector de tamaños de intervalo en orden descendente
                                                                    # Quito el  0 para exluir el grupo 0 que es el de los grupos que no cumplen


                    coef_2, residuals, rank, singular_values, rcond  = np.polyfit(r[pleu + BLINES_R0_int:], amedio[pleu + BLINES_R0_int:], 2, full = True)

                    # Calculo la desviación estándar con respecto al ajuste
                    err_std = residuals / len(r[pleu + BLINES_R0_int:])

                    # Calculo el ancho de los cruces por cero del error para descartar las que no son ruido blanco
                    err = amedio[pleu + BLINES_R0_int:] - (coef_2[0] * r[pleu + BLINES_R0_int:]**2 + coef_2[1] * r[pleu + BLINES_R0_int:] + coef_2[2])

                    g2, n2, ix2 = busca_grupos(np.sign(err), 1, 2, 0)  # busco las zonas con el mismo signo

                    ix_ordered = np.flip(np.argsort(n2[1:])) + 1  # Ordeno el vector de tamaños de intervalo en orden descendente
                                                                  # Quito el  0 para exluir el grupo 0 que es el de los grupos que no cumplen

                    falso_positivo = False
                    #if (coef_2[0] < 0) or (err_std > BLINES_STD) or (n2[ix_ordered[0]] > 100) or ((n2[ix_ordered[0]] + n2[ix_ordered[1]]) > 150) or ((n2[ix_ordered[0]] + n2[ix_ordered[1]] + n2[ix_ordered[2]]) > 175):

                    # print('cruces: {}'.format(n2[ix_ordered[0:np.minimum(3,len(n2))]]))
                    # print('std : {}'.format(err_std))

                    # Si la pendiente es clara no aplico umbral de variabilidad
                    if slope_medio > 0:
                        umb_var = 0
                    else:
                        umb_var = 6#0

                    if m2_medio > vmax_medio * 0.25:
                        umb_coef_2 = -500 / 1000000
                    else:
                        # A las líneas oscuras les pido más rectitud
                        # todo: creo que esto no sirve para nada
                        umb_coef_2 = -50 / 1000000

                    umb_zero_cross_1 = 1000000 # todo: si no lo activo me puedo ahorrar el ajuste lineal

                    if ECHO: print('({},bline_{}) Cruces por cero = {}'.format(ix_frame, j - 1, n2[ix_ordered[0:np.minimum(3,len(n2))]]))
                    if ECHO: print('({},bline_{}) Coef 2 = {}'.format(ix_frame, j - 1, coef_2[0] * 1000000))

                    #if labelConfig=='Human':
                    if (coef_2[0] < umb_coef_2) \
                       or (err_std > BLINES_STD) \
                       or (n2[ix_ordered[0]] > 100) \
                       or ((n2[ix_ordered[0]] + n2[ix_ordered[1]]) > 150) or ((n2[ix_ordered[0]] + n2[ix_ordered[1]] + n2[ix_ordered[2]]) > 175) \
                       or (dif_media < umb_var) \
                       or (n1[ix_ordered_1[0]] > umb_zero_cross_1):

                        b_lines[ix[0, j]:ix[1, j] + 1] = False
                        falso_positivo = True
                        if (coef_2[0] < umb_coef_2) and ECHO:
                            print('({},bline_{}) Falso positivo: descartado por coeficiente negativo {:.3f} (Umbral = {})'.format(ix_frame, j-1, coef_2[0], umb_coef_2))
                        elif (err_std > BLINES_STD) and ECHO:
                            print('({},bline_{}) Falso positivo: descartado por STD = {} umbral {}'.format(ix_frame, j-1, err_std, BLINES_STD))
                        elif (dif_media < umb_var) and ECHO:
                            print('({},bline_{}) Falso positivo : descartado por variabilidad'.format(ix_frame, j-1))
                        elif (n1[ix_ordered_1[0]] > umb_zero_cross_1):
                            print('({},bline_{}) Falso positivo : descartado cruces por cero lineal'.format(ix_frame, j - 1))
                        else:
                            if ECHO: print('({},bline_{}) Falso positivo : descartado por cruces por cero cuadrático'.format(ix_frame, j-1))

                    # plt.figure(1).clf()
                    # plt.plot(r, amedio)
                    # plt.plot(r,coef_2[0] * r**2 + coef_2[1] * r + coef_2[2])
                    # plt.plot(r,coef_1[0] * r + coef_1[1])
                    # plt.axvline(pleu, 0, 255)
                    # plt.axvline(pleu + BLINES_R0_int, 0, 255)
                    # plt.ylim([0, 255])
                    # if falso_positivo:
                    #     plt.title('c_2 = {:.5f}  std = {:.3f}  cruces^2 = [{} {} {}] cruces = {}'.format(coef_2[0]*1000000, err_std[0], n2[ix_ordered[0]], n2[ix_ordered[1]], n2[ix_ordered[3]], n1[ix_ordered_1[0]]), color='r')
                    # else:
                    #     plt.title('c_2 = {:.5f}  std = {:.3f}  cruces^2 = [{} {} {}] cruces = {}'.format(coef_2[0]*1000000, err_std[0],
                    #                                                                     n2[ix_ordered[0]],
                    #                                                                     n2[ix_ordered[1]], n2[ix_ordered[3]], n1[ix_ordered_1[0]]), color='k')
                    # plt.pause(0.5)

        # Asigno al vector de salida
        b_lines_out = np.logical_or(b_lines_out, b_lines)
        #
        # if b_lines_out.any():
        #     plt.figure(1).clf()
        #     plt.plot(np.mean(b_scan[:,b_lines_out],1))
        #     plt.ylim([0, 255])
        #     plt.pause(0.1)

    return b_lines_out

def check_blines_ai_v3(b_scan, mask, pleura_line_valid, pleura_ix, pleura_sections, pleura_lim_valid, pleura_amp,
                       BLINE_MORPH_FILTER=None):
    # --- Parámetros adaptativos ---
    BLINE_MIN_UMB = 0.5
    SNR_THRESHOLD = 1.2  # La línea B debe ser un 20% más brillante que el fondo
    STD_FACTOR = 0.35  # La STD máxima permitida será proporcional al brillo local
    MIN_LINES_PX = 10
    BLINES_SLOPE = -0.6

    ns, nlin = b_scan.shape
    if BLINE_MORPH_FILTER is None: BLINE_MORPH_FILTER = 2

    # --- 1. NORMALIZACIÓN ADAPTATIVA (RESCATE DE IMÁGENES OSCURAS) ---
    # En lugar de min/max absoluto, usamos percentiles para estirar el rango útil.
    # Esto "ilumina" artificialmente las imágenes oscuras para el post-proceso.
    p_low, p_high = np.percentile(b_scan, [2, 99.5])

    if p_high > p_low:
        # Estiramos el histograma a rango 0.0 - 255.0
        b_scan_proc = 255.0 * (b_scan.astype(np.float32) - p_low) / (p_high - p_low)
        b_scan_proc = np.clip(b_scan_proc, 0, 255)
    else:
        b_scan_proc = b_scan.astype(np.float32)

    # 1. Normalización y limpieza de máscara
    mask_new = (mask[:ns - 4, :] > BLINE_MIN_UMB).astype(np.float32)
    column_sums = np.sum(mask_new, axis=0)
    b_lines_ini = column_sums > MIN_LINES_PX

    # Solo procesamos si hay candidatos
    if not np.any(b_lines_ini):
        return np.zeros(nlin, dtype=bool)

    # Filtros morfológicos iniciales
    b_lines = closing_filter(b_lines_ini, BLINE_MORPH_FILTER)
    b_lines = opening_filter(b_lines, 1).astype(bool)
    b_lines_out = b_lines * pleura_line_valid

    # 2. CALCULO DEL NIVEL DE RUIDO DE FONDO (SUB-PLEURAL)
    # Buscamos áreas por debajo de la pleura donde la red NO vio nada
    background_pixels = []
    for line in range(nlin):
        if not b_lines_ini[line] and pleura_line_valid[line]:
            p_idx = pleura_ix[line]
            # Tomamos una muestra del tejido "normal" debajo de la pleura
            sample_area = b_scan_proc[p_idx + 20: p_idx + 300, line]
            if sample_area.size > 0:
                background_pixels.append(np.mean(sample_area))

    # Nivel base de brillo de la imagen actual
    img_floor = np.median(np.array(background_pixels)) if len(background_pixels) > 0 else np.mean(b_scan_proc)

    # 3. VERIFICACIÓN ADAPTATIVA
    b_line_ok = np.zeros(nlin, dtype=bool)

    for npleu in range(pleura_sections):
        idx_start = pleura_lim_valid[0][npleu]
        idx_end = pleura_lim_valid[1][npleu] + 1

        for line in range(idx_start, idx_end):
            if b_lines_out[line]:
                p_idx = pleura_ix[line]
                # Evaluamos una ventana larga para capturar la esencia de la línea B
                eval_start = p_idx + 20
                eval_end = min(eval_start + 300, ns)
                region = b_scan_proc[eval_start:eval_end, line]

                if region.size < 50: continue

                # Ajuste lineal para evaluar la persistencia vertical
                x_vals = np.arange(len(region))
                coef = np.polyfit(x_vals, region, 1)
                linea_ajustada = np.polyval(coef, x_vals)

                mean_signal = np.mean(region)
                std_error = np.std(region - linea_ajustada)

                # --- CRITERIOS DINÁMICOS ---
                # 1. Contraste: ¿Es significativamente más brillante que el fondo de esta imagen?
                contrast_ok = mean_signal > (img_floor * SNR_THRESHOLD)

                # 2. Coherencia: ¿La desviación es razonable para el brillo que tiene?
                # En imágenes brillantes, el speckle es mayor, permitimos más STD.
                #dynamic_std_limit = max(20, mean_signal * STD_FACTOR)
                dynamic_std_limit = mean_signal * STD_FACTOR
                std_ok = std_error < dynamic_std_limit

                # 3. Pendiente: Una línea B no debería desvanecerse bruscamente (slope ~ 0 o negativa leve)
                slope = coef[0]
                slope_ok = slope > BLINES_SLOPE

                if contrast_ok and std_ok and slope_ok:
                    b_line_ok[line] = True

    return b_lines_out * b_line_ok
def eliminate_false_blines(b_lines, a_lines, nlin):
    """Elimination of false positives on B lines (3 frames are needed)"""
    #Eliminación de falsos positivos en líneas B (hay que pasarle 3 frames):
    # 2. Si hay línea A (Las líneas B tienen que "borrar" a las líneas A)
    # 3. Si sólo se ve en un frame (Detección espúrea)

    #Si en los frames anterior y posterior no hay líneas B, tampoco las hay en el central
    if (np.sum(b_lines[:,0]) == 0) and (np.sum(b_lines[:,2]) == 0):
        b_lines[:,1] = 0

    # Las líneas B que no borran las líneas A se eliminan
    for j in range(nlin):
        #Si hay línea A la línea B no es válida
        if a_lines[j,1]: b_lines[j,1] = False

    return b_lines[:,1]

def eliminate_false_blines_ai(b_lines, a_lines, nlin):
    # Las líneas B que no borran las líneas A se eliminan
    for j in range(nlin):
        # Si hay línea A la línea B no es válida
        if a_lines[j]: b_lines[j] = False
    return b_lines

def count_b_lines(c_scan, b_lines_val, COUNT_BLINES_DISTANCE = None, COUNT_BLINES_MAX = None):
    """Counts the number of B lines present in the image."""
    # Cuento el número de líneas B presentes en la imagen

    if COUNT_BLINES_DISTANCE == None:   COUNT_BLINES_DISTANCE = 2  # Distancia mínima entre líneas B para considerarlas independientes
    if COUNT_BLINES_MAX == None:        COUNT_BLINES_MAX = 20      # Máximo número de líneas B que permito

    # Calculo los máximos locales en el c_scan sin importar si son líneas B por ahora
    ix_blines = sig.argrelextrema(c_scan, np.greater)[0]

    # Un máximo es válido si está marcado como línea B y si no está muy cerca de otro (líneas B confluyentes)
    kval = 0
    blines_n = np.zeros(COUNT_BLINES_MAX + 1) # El primer valor es el número de líneas B y los demás los índices a las líneas
    for k in range(ix_blines.size):

        # Descarto las que están muy juntas en el eje x
        if k == 0:
            # Si es la primera hago que cumpla el criterio
            xdif = COUNT_BLINES_DISTANCE + 1
        else:
            xdif = ix_blines[k] - ix_blines[k - 1]

        if xdif > COUNT_BLINES_DISTANCE and b_lines_val[ix_blines[k]]: # Marcada como línea B y separada de la anterior

            kval = kval + 1               # Incremento el número de líneas B
            blines_n[kval] = ix_blines[k] # Guardo el índice a la línea B detecgtada

    blines_n[0] = kval   # El primer elemento del vector es el número de líneas detectadas

    return blines_n