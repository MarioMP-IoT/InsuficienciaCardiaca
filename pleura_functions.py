# -*- coding: utf-8 -*-
# """
# Created on 21/07/2020
# @author: Jorge Camacho
#
# funciones relacionadas con la detección de la pleura
# """

""" This module contains all functions related to the pleura detection."""

from   numba import jit
import numpy as np
from    scipy import signal
from    generic_functions import *
import  cv2
import matplotlib.pyplot as plt

def detecta_pleura_intervalo(b_scans_dif_mean, b_scans_mean, b_scans_val,  b_scans_x, b_scans_y, nlin, lines, mm2px,
                             PLEU_INI_MED_FILT = None, PLEU_INI_PA_FILT = None, PLEU_INI_OFFSET_1 = None, PLEU_INI_OFFSET_2 = None,
                             PLEU_INI_MED_TOL_mm = None, PLEU_INI_TOL_mm = None, PLEU_INI_MAX_mm = None, PLEU_INI_MIN_mm = None,
                             PLEU_INI_AMP = None, PLEU_ORDER = None, PLEU_MIN_VAL_2ND = None, PLEU_MIN_VAL = None, PLEU_SHD_MIN_LINES = None,
                             PLEU_INI_UMB = None):

    """Initial estimation of pleura from the time-averaged differential image at a valid interval.

    .. tabularcolumns:: |\Y{0.3}|\Y{0.7}|

    ====================    ==================================================================================
    **Parameters**

    PLEU_INI_MED_FILT       Moving median filter for smoothing the differential image
    PLEU_INI_PA_FILT        High-pass filter (average subtraction in window) to detect the step in the pleura
    PLEU_INI_OFFSET_1       Offset from which the pleura is searched for
    PLEU_INI_OFFSET_2       Offset up to which the pleura is sought
    PLEU_INI_MED_TOL_mm     Maximum distance to the median to be considered a valid point
    PLEU_INI_TOL_mm         Tolerance between consecutive points to consider them in the same range (mm)
    PLEU_INI_MAX_mm         Maximum distance to search the pleura (mm)
    PLEU_INI_MIN_mm         Minimum distance to search the pleura (mm)
    PLEU_INI_AMP            Minimum mean value of the line to be considered valid (discarding dark lines)
    PLEU_ORDER              Order for pleura adjustment
    PLEU_MIN_VAL_2ND        Percentage of valid lines to use second order
    PLEU_MIN_VAL            Percentage of valid lines to be considered as well detected
    PLEU_INI_UMB            Percentage of valid lines to be considered as well detected
    ====================    ==================================================================================

    """
    # Estimación inicial de la pleura a partir de la imagen diferencial promediada en el tiempo en un intervalo válido

    # Constantes
    if PLEU_INI_MED_FILT == None: PLEU_INI_MED_FILT = 101#201#101 #Filtro de mediana movil para suavizar la imagen diferencial
    if PLEU_INI_PA_FILT == None:  PLEU_INI_PA_FILT  = 20#10  #Filtro paso-alto (resta media en ventana) para detectar el escalón en la pleura
    if PLEU_INI_OFFSET_1 == None: PLEU_INI_OFFSET_1 = 0#25#25  #Offset a partir del cual se busca la pleura
    if PLEU_INI_OFFSET_2 == None: PLEU_INI_OFFSET_2 = 1#50  #Offset hasta el cual se busca la pleura

    if PLEU_INI_MED_TOL_mm == None: PLEU_INI_MED_TOL_mm = 15 # Distancia máxima a la mediana para considerar un punto válido
    if PLEU_INI_TOL_mm == None:     PLEU_INI_TOL_mm  = 7     # Tolerancia entre puntos consecutivos para considerarlos en un mismo intervalo (mm)
    if PLEU_INI_MAX_mm == None:     PLEU_INI_MAX_mm  = 60    # Distancia máxima para buscar la pleura (mm)
    if PLEU_INI_MIN_mm == None:     PLEU_INI_MIN_mm  = 5     # Distancia mínima para buscar la pleura (mm)
    if PLEU_INI_AMP == None:        PLEU_INI_AMP     = 0.25  # Valor medio mínimo de la línea para ser considerada válida (descarto líneas oscuras)

    if PLEU_ORDER == None:          PLEU_ORDER   = 2       #Orden para el ajuste de la pleura
    if PLEU_MIN_VAL_2ND == None:    PLEU_MIN_VAL_2ND = 0.3 #porcentaje de líneas válidas para usar segundo orden
    if PLEU_MIN_VAL == None:        PLEU_MIN_VAL = 0.15    # porcentaje de líneas válidas para considerar que detecté bien
    if PLEU_INI_UMB == None:        PLEU_INI_UMB = 0.6  # porcentaje de líneas válidas para considerar que detecté bien

    # Normalizo la imagen de amplitud para usarla como máscara
    b_scans_mean = b_scans_mean / np.max(b_scans_mean)

    # Reservo memoria
    pleura_ini    = np.zeros(nlin) #Coordenada 'r' de la estimación inicial de la pleura
    pleura_ini_y  = np.zeros(nlin) #Coordenada 'y' de la estimación inicial de la pleura
    pleura_ini_x  = np.zeros(nlin) #Coordenada 'x' de la estimación inicial de la pleura
    for i in range(nlin): #Recorro los Ascan buscando el flanco en la pleura

        # # Filtro de mediana para quitar el ruido y después un paso-alto para detectar el flanco
        # #s = moving_substract(signal.medfilt(b_scans_dif_mean[b_scans_val[:,i],i],PLEU_INI_MED_FILT),PLEU_INI_PA_FILT) #Filtro
        # s = moving_substract(moving_median(b_scans_dif_mean[b_scans_val[:, i], i], PLEU_INI_MED_FILT), PLEU_INI_PA_FILT)  # Filtro
        #
        # # El máximo del filtro paso-alto se da en la posición del flanco
        # pleura_ini[i]   = np.argmax(np.abs(s[PLEU_INI_OFFSET_1:-PLEU_INI_OFFSET_2])) + PLEU_INI_OFFSET_1

        # No uso el paso-alto. Detecto por umbral
        #TODO: si presupongo que no hubo mucho movimiento puedo promediar todos los frames válidos
        #s = moving_median(b_scans_dif_mean[b_scans_val[:, i], i], PLEU_INI_MED_FILT)
        s = moving_median(b_scans_dif_mean[b_scans_val[:, i], i] * b_scans_mean[b_scans_val[:, i], i], PLEU_INI_MED_FILT)

        j = 0
        umb = PLEU_INI_UMB * np.max(s[PLEU_INI_OFFSET_1:PLEU_INI_OFFSET_2])
        #umb = 0.8 * np.mean(s[PLEU_INI_OFFSET_1:-PLEU_INI_OFFSET_2])
        while s[j] < umb:
            j = j + 1
        pleura_ini[i] = np.maximum(j, PLEU_INI_OFFSET_1) # todo: controlar que vale poner una distancia mínima

        # plt.figure(100).clf()
        # plt.plot(s)
        # plt.plot(s[PLEU_INI_OFFSET_1:PLEU_INI_OFFSET_2],'g')
        # plt.plot(pleura_ini[i],s[int(pleura_ini[i])],'ro')
        # plt.plot([0, len(s)],[umb, umb],'r')
        # plt.title(np.max(s[PLEU_INI_OFFSET_1:PLEU_INI_OFFSET_2]))
        # plt.pause(0.25)

        # Asigno las coordenadas x e y
        pleura_ini_x[i] = b_scans_x[pleura_ini[i].astype('int'), i]
        pleura_ini_y[i] = b_scans_y[pleura_ini[i].astype('int'), i]

    # plt.figure(100)
    # plt.imshow(b_scans_dif_mean, cmap ='gray', aspect='auto')
    # plt.plot(lines,pleura_ini,'r.')
    # #plt.colorbar()
    # plt.pause(0.1)

    #primera eliminación de outliers: marco como no validos los que se alejan mucho de la mediana
    PLEU_INI_MED_TOL  = int(PLEU_INI_MED_TOL_mm * mm2px)
    PLEU_INI_TOL  = int(PLEU_INI_TOL_mm * mm2px)
    PLEU_INI_MAX  = int(PLEU_INI_MAX_mm * mm2px)
    PLEU_INI_MIN  = int(PLEU_INI_MIN_mm * mm2px)

    # no considero para la mediana los puntos fuera de rango
    pleu_median = np.median(pleura_ini[(pleura_ini > PLEU_INI_MIN) * (pleura_ini < PLEU_INI_MAX)])

    mean_amp = np.mean(b_scans_dif_mean,0)  #Valor medio de cada línea
    ref_amp  = np.max(mean_amp)             #Valor medio más alto de toda la imagen

    # marco como válidos los que están dentro de los rangos
    pleura_ini_val =  (pleura_ini < PLEU_INI_MAX) * (pleura_ini > PLEU_INI_MIN) * (np.abs(pleura_ini - pleu_median) < PLEU_INI_MED_TOL) * (mean_amp > PLEU_INI_AMP * ref_amp)

    #Busco grupos de puntos próximos entre ellos. Uso sólo los puntos válidos
    g, n, ix = busca_grupos(pleura_ini[pleura_ini_val], PLEU_INI_TOL, 2, 0)
    #Mapeo los puntos encontrados en un vector del tamaño de la pleura para mantener siempre los mismos tamaños de variable
    tmp = np.zeros(nlin)
    tmp[pleura_ini_val] = g
    g = tmp.copy()
    #Analizo el resultado del agrupamiento
    if n.size > 3:  #hay al menos 3 grupos

        ixg = np.argsort(n[1:]) + 1 #Ordeno los grupos de menor a mayor (el primero no cuenta porque es el de no válidos)

        # Cada conjunto tiene que ser al menos la quinta parte del primero. Para evitar grupúsculos aislados
        # La separación vertical entre intervalos tiene que ser baja para usar el segundo (3 veces la tolerancia para definir grupo)
        m1 = np.mean(pleura_ini[ix[0, ixg[-1]]:ix[1, ixg[-1]]]) # Valor medio del primer grupo
        m2 = np.mean(pleura_ini[ix[0, ixg[-2]]:ix[1, ixg[-2]]]) # Valor medio del segundo grupo
        m3 = np.mean(pleura_ini[ix[0, ixg[-3]]:ix[1, ixg[-3]]]) # Valor medio del tercer grupo

        if (n[ixg[-2]] > n[ixg[-1]] / 5) and (np.abs(m2 - m1) < 3 * PLEU_INI_TOL)\
                and (n[ixg[-3]] > n[ixg[-1]] / 5) and (np.abs(m3 - m1) < 3 * PLEU_INI_TOL):  # Cumple todos los criterios
            pleura_ini_val= (g == ixg[-1]) + (g == ixg[-2]) + (g == ixg[-3])     # Asigno como válidos a los tres grupos

        elif (n[ixg[-2]] > n[ixg[-1]] / 5) and (np.abs(m2 - m1) < 3 * PLEU_INI_TOL): #Sólo cumple el segundo
            pleura_ini_val = (g == ixg[-1]) + (g == ixg[-2]) # Asigno como válidos a los dos grupos

        else: #Si son grupos muy aislados o el segundo es muy pequeño asigno sólo el más grande
            pleura_ini_val = (g == ixg[-1])

    elif n.size == 3:  # hay 2 grupos

        ixg = np.argsort(n[1:]) + 1 #Ordeno los grupos de menor a mayor (el primero no cuenta porque es el de no válidos)

        # El segundo conjunto tiene que ser al menos la tercera parte del primero. Para evitar grupúsculos aislados
        # La separación vertical entre intervalos tiene que ser baja para usar el segundo (3 veces la tolerancia para definir grupo)
        m1 = np.mean(pleura_ini[ix[0, ixg[-1]]:ix[1, ixg[-1]]]) # Valor medio del primer grupo
        m2 = np.mean(pleura_ini[ix[0, ixg[-2]]:ix[1, ixg[-2]]])   # Valor medio del segundo grupo
        if (n[ixg[-2]] > n[ixg[-1]] / 3) and (np.abs(m1 - m2) < 3 * PLEU_INI_TOL):  # Cumple todos los criterios
            pleura_ini_val= (g == ixg[-1]) + (g == ixg[-2])     # Asigno como válidos a los dos grupos
        else: #Si son grupos muy aislados o el segundo es muy pequeño asigno sólo el más grande
            pleura_ini_val = (g == ixg[-1])

    elif n.size == 2:  # hay un sólo grupo. Lo asigno.

        pleura_ini_val = (g == 1)

    else: #Ninguno cumple el critero

        raise Exception('No se encontró la pleura')

    # Verifico tener el mínimo número de líneas válidas
    if np.sum(pleura_ini_val) < nlin * PLEU_MIN_VAL:

        raise Exception('No se encontró la pleura')

    # NO VOY A PONER EL FILTRO POR AHORA. TENDRÍA QUE BASTAR CON EL AJUSTE
    # #Filtro de media movil para suavizar la pleura
    # PLEU_MED_MOV = 5#20#10#20
    # #PLEU_MED_MOV = np.minimum(PLEU_MED_MOV,np.sum(pelu_ini_valid==1)-1)
    # if pelu_ini[pelu_ini_valid==1].size > 2*PLEU_MED_MOV+1:
    #     pelu_ini[pelu_ini_valid==1] = fn.MovMed(pelu_ini[pelu_ini_valid==1],PLEU_MED_MOV)
    # #actualizo las coordenadas de la pleura
    # for i in range(nlin):
    #     pelu_ini_x[i] = b_scans_x[pelu_ini[i].astype('int'), i, 0]
    #     pelu_ini_y[i] = b_scans_y[pelu_ini[i].astype('int'), i, 0]

    # Ajusto los puntos a una función de segundo o primer orden
    coef = np.polyfit(lines[pleura_ini_val], pleura_ini[pleura_ini_val], PLEU_ORDER)
    #if np.sum(pleura_ini_val) < nlin * PLEU_MIN_VAL_2ND:
    if (np.sum(pleura_ini_val) < nlin * PLEU_MIN_VAL_2ND) or (coef[0]<0):
        #Si tengo muy pocos puntos también puede fallar, mejor lineal
        #Si la concavidad es positiva, también lineal
        PLEU_ORDER = 1
        coef = np.polyfit(lines[pleura_ini_val], pleura_ini[pleura_ini_val], PLEU_ORDER)
    pleura_ini_fit = np.polyval(coef,lines).astype('int')

    return pleura_ini, pleura_ini_x, pleura_ini_y, pleura_ini_val, pleura_ini_fit

# def detecta_pleura_intervalo_ge(b_scans_dif_mean, b_scans_val,  b_scans_x, b_scans_y, nlin, lines, mm2px,
#                              PLEU_INI_MED_FILT = None, PLEU_INI_PA_FILT = None, PLEU_INI_OFFSET_1 = None, PLEU_INI_OFFSET_2 = None,
#                              PLEU_INI_MED_TOL_mm = None, PLEU_INI_TOL_mm = None, PLEU_INI_MAX_mm = None, PLEU_INI_MIN_mm = None,
#                              PLEU_INI_AMP = None, PLEU_ORDER = None, PLEU_MIN_VAL_2ND = None, PLEU_MIN_VAL = None, PLEU_SHD_MIN_LINES = None):
#     """Initial estimation of pleura from the time-averaged differential image at a valid interval.
#
#     .. warning::This function is not used in the final implementation
#     """
#     # Estimación inicial de la pleura a partir de la imagen diferencial promediada en el tiempo en un intervalo válido
#
#     # Constantes
#     if PLEU_INI_MED_FILT == None: PLEU_INI_MED_FILT = 101 #Filtro de mediana movil para suavizar la imagen diferencial
#     if PLEU_INI_PA_FILT == None:  PLEU_INI_PA_FILT  = 10  #Filtro paso-alto (resta media en ventana) para detectar el escalón en la pleura
#     if PLEU_INI_OFFSET_1 == None: PLEU_INI_OFFSET_1 = 200#25  #Offset a partir del cual se busca la pleura
#     if PLEU_INI_OFFSET_2 == None: PLEU_INI_OFFSET_2 = 50  #Offset hasta el cual se busca la pleura
#
#     if PLEU_INI_MED_TOL_mm == None: PLEU_INI_MED_TOL_mm = 15 # Distancia máxima a la mediana para considerar un punto válido
#     if PLEU_INI_TOL_mm == None:     PLEU_INI_TOL_mm  = 7     # Tolerancia entre puntos consecutivos para considerarlos en un mismo intervalo (mm)
#     if PLEU_INI_MAX_mm == None:     PLEU_INI_MAX_mm  = 100    # Distancia máxima para buscar la pleura (mm)
#     if PLEU_INI_MIN_mm == None:     PLEU_INI_MIN_mm  = 30#5     # Distancia mínima para buscar la pleura (mm)
#     if PLEU_INI_AMP == None:        PLEU_INI_AMP     = 0.25  # Valor medio mínimo de la línea para ser considerada válida (descarto líneas oscuras)
#
#     if PLEU_ORDER == None:          PLEU_ORDER   = 2       #Orden para el ajuste de la pleura
#     if PLEU_MIN_VAL_2ND == None:    PLEU_MIN_VAL_2ND = 0.3 #porcentaje de líneas válidas para usar segundo orden
#     if PLEU_MIN_VAL == None:        PLEU_MIN_VAL = 0.15    # porcentaje de líneas válidas para considerar que detecté bien
#
#
#     # Reservo memoria
#     pleura_ini    = np.zeros(nlin) #Coordenada 'r' de la estimación inicial de la pleura
#     pleura_ini_y  = np.zeros(nlin) #Coordenada 'y' de la estimación inicial de la pleura
#     pleura_ini_x  = np.zeros(nlin) #Coordenada 'x' de la estimación inicial de la pleura
#     for i in range(nlin): #Recorro los Ascan buscando el flanco en la pleura
#
#         # Filtro de mediana para quitar el ruido y después un paso-alto para detectar el flanco
#         s = moving_substract(signal.medfilt(b_scans_dif_mean[b_scans_val[:,i],i],PLEU_INI_MED_FILT),PLEU_INI_PA_FILT) #Filtro
#
#         # El máximo del filtro paso-alto se da en la posición del flanco
#         pleura_ini[i]   = np.argmax(np.abs(s[PLEU_INI_OFFSET_1:-PLEU_INI_OFFSET_2])) + PLEU_INI_OFFSET_1
#
#         # Asigno las coordenadas x e y
#         pleura_ini_x[i] = b_scans_x[pleura_ini[i].astype('int'), i]
#         pleura_ini_y[i] = b_scans_y[pleura_ini[i].astype('int'), i]
#
#     #primera eliminación de outliers: marco como no validos los que se alejan mucho de la mediana
#     PLEU_INI_MED_TOL  = int(PLEU_INI_MED_TOL_mm * mm2px)
#     PLEU_INI_TOL  = int(PLEU_INI_TOL_mm * mm2px)
#     PLEU_INI_MAX  = int(PLEU_INI_MAX_mm * mm2px)
#     PLEU_INI_MIN  = int(PLEU_INI_MIN_mm * mm2px)
#
#     # no considero para la mediana los puntos fuera de rango
#     pleu_median = np.median(pleura_ini[(pleura_ini > PLEU_INI_MIN) * (pleura_ini < PLEU_INI_MAX)])
#
#     mean_amp = np.mean(b_scans_dif_mean,0)  #Valor medio de cada línea
#     ref_amp  = np.max(mean_amp)             #Valor medio más alto de toda la imagen
#
#     # marco como válidos los que están dentro de los rangos
#     pleura_ini_val =  (pleura_ini < PLEU_INI_MAX) * (pleura_ini > PLEU_INI_MIN) * (np.abs(pleura_ini - pleu_median) < PLEU_INI_MED_TOL) * (mean_amp > PLEU_INI_AMP * ref_amp)
#
#     #Busco grupos de puntos próximos entre ellos. Uso sólo los puntos válidos
#     g, n, ix = busca_grupos(pleura_ini[pleura_ini_val], PLEU_INI_TOL, 2, 0)
#     #Mapeo los puntos encontrados en un vector del tamaño de la pleura para mantener siempre los mismos tamaños de variable
#     tmp = np.zeros(nlin)
#     tmp[pleura_ini_val] = g
#     g = tmp.copy()
#     #Analizo el resultado del agrupamiento
#     if n.size > 3:  #hay al menos 3 grupos
#
#         ixg = np.argsort(n[1:]) + 1 #Ordeno los grupos de menor a mayor (el primero no cuenta porque es el de no válidos)
#
#         # Cada conjunto tiene que ser al menos la quinta parte del primero. Para evitar grupúsculos aislados
#         # La separación vertical entre intervalos tiene que ser baja para usar el segundo (3 veces la tolerancia para definir grupo)
#         m1 = np.mean(pleura_ini[ix[0, ixg[-1]]:ix[1, ixg[-1]]]) # Valor medio del primer grupo
#         m2 = np.mean(pleura_ini[ix[0, ixg[-2]]:ix[1, ixg[-2]]]) # Valor medio del segundo grupo
#         m3 = np.mean(pleura_ini[ix[0, ixg[-3]]:ix[1, ixg[-3]]]) # Valor medio del tercer grupo
#
#         if (n[ixg[-2]] > n[ixg[-1]] / 5) and (np.abs(m2 - m1) < 3 * PLEU_INI_TOL)\
#                 and (n[ixg[-3]] > n[ixg[-1]] / 5) and (np.abs(m3 - m1) < 3 * PLEU_INI_TOL):  # Cumple todos los criterios
#             pleura_ini_val= (g == ixg[-1]) + (g == ixg[-2]) + (g == ixg[-3])     # Asigno como válidos a los tres grupos
#
#         elif (n[ixg[-2]] > n[ixg[-1]] / 5) and (np.abs(m2 - m1) < 3 * PLEU_INI_TOL): #Sólo cumple el segundo
#             pleura_ini_val = (g == ixg[-1]) + (g == ixg[-2]) # Asigno como válidos a los dos grupos
#
#         else: #Si son grupos muy aislados o el segundo es muy pequeño asigno sólo el más grande
#             pleura_ini_val = (g == ixg[-1])
#
#     elif n.size == 3:  # hay 2 grupos
#
#         ixg = np.argsort(n[1:]) + 1 #Ordeno los grupos de menor a mayor (el primero no cuenta porque es el de no válidos)
#
#         # El segundo conjunto tiene que ser al menos la tercera parte del primero. Para evitar grupúsculos aislados
#         # La separación vertical entre intervalos tiene que ser baja para usar el segundo (3 veces la tolerancia para definir grupo)
#         m1 = np.mean(pleura_ini[ix[0, ixg[-1]]:ix[1, ixg[-1]]]) # Valor medio del primer grupo
#         m2 = np.mean(pleura_ini[ix[0, ixg[-2]]:ix[1, ixg[-2]]])   # Valor medio del segundo grupo
#         if (n[ixg[-2]] > n[ixg[-1]] / 3) and (np.abs(m1 - m2) < 3 * PLEU_INI_TOL):  # Cumple todos los criterios
#             pleura_ini_val= (g == ixg[-1]) + (g == ixg[-2])     # Asigno como válidos a los dos grupos
#         else: #Si son grupos muy aislados o el segundo es muy pequeño asigno sólo el más grande
#             pleura_ini_val = (g == ixg[-1])
#
#     elif n.size == 2:  # hay un sólo grupo. Lo asigno.
#
#         pleura_ini_val = (g == 1)
#
#     else: #Ninguno cumple el critero
#
#         raise Exception('No se encontró la pleura')
#
#     # Verifico tener el mínimo número de líneas válidas
#     if np.sum(pleura_ini_val) < nlin * PLEU_MIN_VAL:
#
#         raise Exception('No se encontró la pleura')
#
#     # NO VOY A PONER EL FILTRO POR AHORA. TENDRÍA QUE BASTAR CON EL AJUSTE
#     # #Filtro de media movil para suavizar la pleura
#     # PLEU_MED_MOV = 5#20#10#20
#     # #PLEU_MED_MOV = np.minimum(PLEU_MED_MOV,np.sum(pelu_ini_valid==1)-1)
#     # if pelu_ini[pelu_ini_valid==1].size > 2*PLEU_MED_MOV+1:
#     #     pelu_ini[pelu_ini_valid==1] = fn.MovMed(pelu_ini[pelu_ini_valid==1],PLEU_MED_MOV)
#     # #actualizo las coordenadas de la pleura
#     # for i in range(nlin):
#     #     pelu_ini_x[i] = b_scans_x[pelu_ini[i].astype('int'), i, 0]
#     #     pelu_ini_y[i] = b_scans_y[pelu_ini[i].astype('int'), i, 0]
#
#     # Ajusto los puntos a una función de segundo o primer orden
#     coef = np.polyfit(lines[pleura_ini_val], pleura_ini[pleura_ini_val], PLEU_ORDER)
#     if np.sum(pleura_ini_val) < nlin * PLEU_MIN_VAL_2ND:
#         #Si tengo muy pocos puntos también puede fallar, mejor lineal
#         PLEU_ORDER = 1
#         coef = np.polyfit(lines[pleura_ini_val], pleura_ini[pleura_ini_val], PLEU_ORDER)
#     pleura_ini_fit = np.polyval(coef,lines).astype('int')
#
#     return pleura_ini, pleura_ini_x, pleura_ini_y, pleura_ini_val, pleura_ini_fit
#

# def detecta_pleura_intervalo_amplitude(b_scans, b_scans_val,  b_scans_x, b_scans_y, nlin, lines, mm2px,
#                              PLEU_INI_MED_FILT = None, PLEU_INI_PA_FILT = None, PLEU_INI_OFFSET_1 = None, PLEU_INI_OFFSET_2 = None,
#                              PLEU_INI_MED_TOL_mm = None, PLEU_INI_TOL_mm = None, PLEU_INI_MAX_mm = None, PLEU_INI_MIN_mm = None,
#                              PLEU_INI_AMP = None, PLEU_ORDER = None, PLEU_MIN_VAL_2ND = None, PLEU_MIN_VAL = None, PLEU_SHD_MIN_LINES = None):
#     """Initial estimation of pleura from the time-averaged differential image at a valid interval.
#
#         .. warning::This function is not used in the final implementation
#     """
#     # Estimación inicial de la pleura a partir de la imagen diferencial promediada en el tiempo en un intervalo válido
#
#     # Constantes
#     if PLEU_INI_MED_FILT == None: PLEU_INI_MED_FILT = 101 #Filtro de mediana movil para suavizar la imagen diferencial
#     if PLEU_INI_PA_FILT == None:  PLEU_INI_PA_FILT  = 10  #Filtro paso-alto (resta media en ventana) para detectar el escalón en la pleura
#     if PLEU_INI_OFFSET_1 == None: PLEU_INI_OFFSET_1 = 75#25  #Offset a partir del cual se busca la pleura
#     if PLEU_INI_OFFSET_2 == None: PLEU_INI_OFFSET_2 = 50  #Offset hasta el cual se busca la pleura
#
#     if PLEU_INI_MED_TOL_mm == None: PLEU_INI_MED_TOL_mm = 15 # Distancia máxima a la mediana para considerar un punto válido
#     if PLEU_INI_TOL_mm == None:     PLEU_INI_TOL_mm  = 7     # Tolerancia entre puntos consecutivos para considerarlos en un mismo intervalo (mm)
#     if PLEU_INI_MAX_mm == None:     PLEU_INI_MAX_mm  = 80    # Distancia máxima para buscar la pleura (mm)
#     if PLEU_INI_MIN_mm == None:     PLEU_INI_MIN_mm  = 10     # Distancia mínima para buscar la pleura (mm)
#     if PLEU_INI_AMP == None:        PLEU_INI_AMP     = 0.25  # Valor medio mínimo de la línea para ser considerada válida (descarto líneas oscuras)
#
#     if PLEU_ORDER == None:          PLEU_ORDER   = 3       #Orden para el ajuste de la pleura
#     if PLEU_MIN_VAL_2ND == None:    PLEU_MIN_VAL_2ND = 0.3 #porcentaje de líneas válidas para usar segundo orden
#     if PLEU_MIN_VAL == None:        PLEU_MIN_VAL = 0.15    # porcentaje de líneas válidas para considerar que detecté bien
#
#
#     # Reservo memoria
#     pleura_ini    = np.zeros(nlin) #Coordenada 'r' de la estimación inicial de la pleura
#     pleura_ini_y  = np.zeros(nlin) #Coordenada 'y' de la estimación inicial de la pleura
#     pleura_ini_x  = np.zeros(nlin) #Coordenada 'x' de la estimación inicial de la pleura
#     for i in range(nlin): #Recorro los Ascan buscando el flanco en la pleura
#
#         # Busco el máximo sin más
#         pleura_ini[i]   = np.argmax(np.abs(b_scans[PLEU_INI_OFFSET_1:-PLEU_INI_OFFSET_2, i])) + PLEU_INI_OFFSET_1
#         # Asigno las coordenadas x e y
#         pleura_ini_x[i] = b_scans_x[pleura_ini[i].astype('int'), i]
#         pleura_ini_y[i] = b_scans_y[pleura_ini[i].astype('int'), i]
#
#     #primera eliminación de outliers: marco como no validos los que se alejan mucho de la mediana
#     PLEU_INI_MED_TOL  = int(PLEU_INI_MED_TOL_mm * mm2px)
#     PLEU_INI_TOL  = int(PLEU_INI_TOL_mm * mm2px)
#     PLEU_INI_MAX  = int(PLEU_INI_MAX_mm * mm2px)
#     PLEU_INI_MIN  = int(PLEU_INI_MIN_mm * mm2px)
#
#     # no considero para la mediana los puntos fuera de rango
#     pleu_median = np.median(pleura_ini[(pleura_ini > PLEU_INI_MIN) * (pleura_ini < PLEU_INI_MAX)])
#
#     mean_amp = np.mean(b_scans,0)  #Valor medio de cada línea
#     ref_amp  = np.max(mean_amp)             #Valor medio más alto de toda la imagen
#
#     # marco como válidos los que están dentro de los rangos
#     pleura_ini_val =  (pleura_ini < PLEU_INI_MAX) * (pleura_ini > PLEU_INI_MIN) * (np.abs(pleura_ini - pleu_median) < PLEU_INI_MED_TOL) * (mean_amp > PLEU_INI_AMP * ref_amp)
#
#     #Busco grupos de puntos próximos entre ellos. Uso sólo los puntos válidos
#     g, n, ix = busca_grupos(pleura_ini[pleura_ini_val], PLEU_INI_TOL, 2, 0)
#     #Mapeo los puntos encontrados en un vector del tamaño de la pleura para mantener siempre los mismos tamaños de variable
#     tmp = np.zeros(nlin)
#     tmp[pleura_ini_val] = g
#     g = tmp.copy()
#     #Analizo el resultado del agrupamiento
#     if n.size > 3:  #hay al menos 3 grupos
#
#         ixg = np.argsort(n[1:]) + 1 #Ordeno los grupos de menor a mayor (el primero no cuenta porque es el de no válidos)
#
#         # Cada conjunto tiene que ser al menos la quinta parte del primero. Para evitar grupúsculos aislados
#         # La separación vertical entre intervalos tiene que ser baja para usar el segundo (3 veces la tolerancia para definir grupo)
#         m1 = np.mean(pleura_ini[ix[0, ixg[-1]]:ix[1, ixg[-1]]]) # Valor medio del primer grupo
#         m2 = np.mean(pleura_ini[ix[0, ixg[-2]]:ix[1, ixg[-2]]]) # Valor medio del segundo grupo
#         m3 = np.mean(pleura_ini[ix[0, ixg[-3]]:ix[1, ixg[-3]]]) # Valor medio del tercer grupo
#
#         if (n[ixg[-2]] > n[ixg[-1]] / 5) and (np.abs(m2 - m1) < 3 * PLEU_INI_TOL)\
#                 and (n[ixg[-3]] > n[ixg[-1]] / 5) and (np.abs(m3 - m1) < 3 * PLEU_INI_TOL):  # Cumple todos los criterios
#             pleura_ini_val= (g == ixg[-1]) + (g == ixg[-2]) + (g == ixg[-3])     # Asigno como válidos a los tres grupos
#
#         elif (n[ixg[-2]] > n[ixg[-1]] / 5) and (np.abs(m2 - m1) < 3 * PLEU_INI_TOL): #Sólo cumple el segundo
#             pleura_ini_val = (g == ixg[-1]) + (g == ixg[-2]) # Asigno como válidos a los dos grupos
#
#         else: #Si son grupos muy aislados o el segundo es muy pequeño asigno sólo el más grande
#             pleura_ini_val = (g == ixg[-1])
#
#     elif n.size == 3:  # hay 2 grupos
#
#         ixg = np.argsort(n[1:]) + 1 #Ordeno los grupos de menor a mayor (el primero no cuenta porque es el de no válidos)
#
#         # El segundo conjunto tiene que ser al menos la tercera parte del primero. Para evitar grupúsculos aislados
#         # La separación vertical entre intervalos tiene que ser baja para usar el segundo (3 veces la tolerancia para definir grupo)
#         m1 = np.mean(pleura_ini[ix[0, ixg[-1]]:ix[1, ixg[-1]]]) # Valor medio del primer grupo
#         m2 = np.mean(pleura_ini[ix[0, ixg[-2]]:ix[1, ixg[-2]]])   # Valor medio del segundo grupo
#         if (n[ixg[-2]] > n[ixg[-1]] / 3) and (np.abs(m1 - m2) < 3 * PLEU_INI_TOL):  # Cumple todos los criterios
#             pleura_ini_val= (g == ixg[-1]) + (g == ixg[-2])     # Asigno como válidos a los dos grupos
#         else: #Si son grupos muy aislados o el segundo es muy pequeño asigno sólo el más grande
#             pleura_ini_val = (g == ixg[-1])
#
#     elif n.size == 2:  # hay un sólo grupo. Lo asigno.
#
#         pleura_ini_val = (g == 1)
#
#     else: #Ninguno cumple el critero
#
#         raise Exception('No se encontró la pleura')
#
#     # Verifico tener el mínimo número de líneas válidas
#     if np.sum(pleura_ini_val) < nlin * PLEU_MIN_VAL:
#
#         raise Exception('No se encontró la pleura')
#
#     # NO VOY A PONER EL FILTRO POR AHORA. TENDRÍA QUE BASTAR CON EL AJUSTE
#     # #Filtro de media movil para suavizar la pleura
#     # PLEU_MED_MOV = 5#20#10#20
#     # #PLEU_MED_MOV = np.minimum(PLEU_MED_MOV,np.sum(pelu_ini_valid==1)-1)
#     # if pelu_ini[pelu_ini_valid==1].size > 2*PLEU_MED_MOV+1:
#     #     pelu_ini[pelu_ini_valid==1] = fn.MovMed(pelu_ini[pelu_ini_valid==1],PLEU_MED_MOV)
#     # #actualizo las coordenadas de la pleura
#     # for i in range(nlin):
#     #     pelu_ini_x[i] = b_scans_x[pelu_ini[i].astype('int'), i, 0]
#     #     pelu_ini_y[i] = b_scans_y[pelu_ini[i].astype('int'), i, 0]
#
#     # Ajusto los puntos a una función de segundo o primer orden
#     coef = np.polyfit(lines[pleura_ini_val], pleura_ini[pleura_ini_val], PLEU_ORDER)
#     if np.sum(pleura_ini_val) < nlin * PLEU_MIN_VAL_2ND:
#         #Si tengo muy pocos puntos también puede fallar, mejor lineal
#         PLEU_ORDER = 1
#         coef = np.polyfit(lines[pleura_ini_val], pleura_ini[pleura_ini_val], PLEU_ORDER)
#     pleura_ini_fit = np.polyval(coef,lines).astype('int')
#
#     return pleura_ini, pleura_ini_x, pleura_ini_y, pleura_ini_val, pleura_ini_fit
def detecta_pleura_frame_ai(b_scan, mask, config,PLEU_UMB_AMP = None, PLEU_RANGE = None,
                         PLEU_MED_MOV = None, PLEU_AMP_THR = None, PLEU_RANGE_SHDW = None, PLEU_SHD_MIN_LINES = None,
                         PLEU_CLOSE_FILTER = None, PLEU_MIN_WIDTH = None, PLEU_SMOOTH_FILTER = None, PLEU_MAX_SECTIONS = None):
    """Detects pleura in each image from the initial interval estimation.

    .. tabularcolumns:: |\Y{0.3}|\Y{0.7}|

    =====================   ==============================================================
    **Parameters**

    PLEU_UMB_AMP            Threshold to consider a pleura section as valid
                            (absolute value 0-255, compared with mean pleura value)
    PLEU_RANGE              Pleural search range around the initial estimate (mm)
    PLEU_MED_MOV            Number of median filter lines to remove outliers (2n+1)
    PLEU_AMP_THR            Threshold for defining pleural continuity (relative to maximum)
    PLEU_RANGE_SHDW         Range in mm from the pleura to measure amplitude and determine if it is a shadow
    PLEU_SHD_MIN_LINES      Minimum number of dark lines to define a shadow (2n+1)
    PLEU_CLOSE_FILTER       Closing filter size when measuring pleural continuity
    PLEU_MIN_WIDTH          Minimum horizontal size of pleura to be considered valid (mm)
    PLEU_SMOOTH_FILTER      Moving average filter size for pleural smoothing
    PLEU_MAX_SECTIONS       Maximum number of pleural sub-intervals I'm looking for
    =====================   ==============================================================

    """
    # Detecta la pleura en cada imagen a partir de la estimación inicial del intervalo
    # todo: esta función se podría intentar cambiar por una de procesamiento de imagen que busque una línea horizontal en la sub-imagen de la pleura entorno a la detección inicial

    #if PLEU_UMB_AMP == None: PLEU_UMB_AMP = 0.35#0.35#0.25  # Umbral para considerar una linea como válida
    if PLEU_UMB_AMP == None:        PLEU_UMB_AMP = 0.5     # Umbral para considerar una sección de pleura como válida (valor entre 0-1
    PLEU_UMB_AMP_BSCAN = 80  # Umbral para considerar una sección de pleura como válida (valor entre 0-1

    if PLEU_RANGE == None:          PLEU_RANGE   = np.array([1.5, 6, 0.5])  #4#3   # Rango de búsqueda de la pleura alrededor de la estimación inicial (mm)
    if PLEU_MED_MOV == None:        PLEU_MED_MOV = 15#5                     # nº de líneas del filtro de mediana para quitar outliers (2n+1)
    if PLEU_AMP_THR == None:        PLEU_AMP_THR = 0.6                      # Umbral para definir continuidad de la pleura (relativo al máximo)
    if PLEU_RANGE_SHDW == None:     PLEU_RANGE_SHDW = np.array([15, 30])    # Rango en mm desde la pleura para medir amplitud y determinar si es sombra
    if PLEU_SHD_MIN_LINES == None:  PLEU_SHD_MIN_LINES = 4  #5              # número mínimo de líneas oscuras para definir una sombra (2n+1)
    if PLEU_CLOSE_FILTER == None:   PLEU_CLOSE_FILTER = 3#1                 # tamaño del filtro de closing cuando mido la continudidad de la pleura
    if PLEU_MIN_WIDTH == None:      PLEU_MIN_WIDTH = 6#7#8#10                     # Tamaño horizontal mínimo de la pleura para considerarla válida (num lineas)
    if PLEU_SMOOTH_FILTER == None:  PLEU_SMOOTH_FILTER = 4#5                  # Tamaño del filtro de media móvil para suavizar la pleura
    if PLEU_MAX_SECTIONS == None:   PLEU_MAX_SECTIONS = 3                   # Número máximo de sub-intervalos de pleura que busco

    # Elimino las líneas con poca amplitud que en general son la sombra de las costilla
    # line_med = np.mean(b_scan[int(np.mean(pleura_ini_fit)):, :], 0)  # Valor medio de la imagen a partir de la pleura
    # line_max = np.max(line_med)                        # Máximo valor medio
    # line_valid = line_med > PLEU_UMB_AMP * line_max    # Lineas válidas si superan el umbral

    # #Cambio a valor absoluto para determinar si es sombra, porque sino las líneas B que son más brillantes acortan la pleura
    # w = (PLEU_RANGE_SHDW * mm2px).astype('int') # Ventana de búsque de sombra en muestras
    # line_med = np.mean(b_scan[int(np.mean(pleura_ini_fit)) + np.arange(w[0],w[1]), :], 0)  # Valor medio de la imagen a partir de la pleura en la zona por debajo de la costilla pero no pegado
    # line_valid = line_med > PLEU_UMB_AMP #Cambio a un umbral fijo porque sino las lineas B me acortan la pleura. Uso solo la primera parte

    # pleura_mask=np.zeros_like(mask)
    pleura_mask=np.where(mask>PLEU_UMB_AMP,mask,0)

    # Umbrales de muestras donde considerar pleura valida
    PLEU_MIN_IDX = 50
    PLEU_MAX_IDX = 350 #amplio el rango por los videos con zoom
    # Pleura inicial devuelta por el modelo de inteligencia artificial
    pleura_ini = np.argmax(pleura_mask, axis=0)
    pleura_ini_fit = np.where(((PLEU_MAX_IDX > pleura_ini) & (pleura_ini > PLEU_MIN_IDX)), pleura_ini, 0)

    pleura_ini_fit = refine_pleura_vector(pleura_ini_fit, b_scan, jump_threshold=15, min_lines=PLEU_MIN_WIDTH)

    #pleura_ini_fit = review_pleura_ini(pleura_ini_fit, pleura_mask, PLEU_UMB_AMP)#primero sobre AI mask
    #TODO:COMENTO PARA EJECUTAR BATCH SIN AMPLIACION PLEURA
    # PLEU_UMB= np.max(b_scan[pleura_ini_fit, np.arange(len(pleura_ini_fit))])*0.7 #70% de la amplitud maxima de la pleura detectada
    # pleura_ini_fit = review_pleura_ini(pleura_ini_fit, b_scan, 120)#reajuste sobre bscan
    b_scan_nmu = np.ones(config['nlin']) * config['nr']


    #Cambio a valor absoluto pero línea a línea
    #todo: se podría hacer una máscara para no tener que calcular los intervalos aquí
    line_valid = np.zeros(config['nlin'], dtype='bool')
    # line_med = np.zeros(config['nlin'])
    # for j in range(config['nlin']):
    #     w = pleura_ini_fit[j] + (PLEU_RANGE_SHDW * config.mm2px).astype('int')  # Ventana de búsque de sombra en muestras
    #     w[0] = np.maximum(np.minimum(w[0], b_scan_nmu[j] - 100), pleura_ini_fit[j])
    #     w[1] = np.maximum(np.minimum(w[1], b_scan_nmu[j]), pleura_ini_fit[j] + 1)
    #     line_med[j] = np.mean(b_scan[np.arange(w[0], w[1]), j])  # Valor medio de la imagen a partir de la pleura en la zona por debajo de la costilla pero no pegado


    line_valid = pleura_ini_fit > 0

    #TODO: el closing filter hace meterme ceros en la pleura
    #line_valid = closing_filter(line_valid,PLEU_SHD_MIN_LINES) #No es sombra si no afecta a varias líneas consecutivas

    # #todo: NEW: elimino los extremos porque tienden a dar falsos positivos de líneas B. Sacar como parámetro
    nlin_off = 3
    line_valid[0:nlin_off] = False
    line_valid[-nlin_off:] = False


    if line_valid.all == 0:
        raise Exception('No se detectó la pleura por baja amplitud')

    # Analizo los intervalos entre líneas oscuras (costillas en general)
    gLabels, gSize, gIndex = busca_grupos(line_valid, 1, 0, 0)

    ix_ordered = np.flip(np.argsort(gSize[1:])) + 1       # Ordeno el vector de tamaños de intervalo en orden descendente
                                                          # Quito el  0 para exluir el grupo 0 que es el de los grupos que no cumplen
    # Variables de salida
    pleura_amp_out = np.zeros(config['nlin'])
    pleura_ix_out = np.zeros(config['nlin'], 'int')
    pleura_ix_nofilt_out = np.zeros(config['nlin'], 'int')
    line_valid_out = np.zeros(config['nlin'], 'bool')
    lim_valid_out  = np.zeros([2, PLEU_MAX_SECTIONS], 'int')
    valid_sections = 0  # Número se secciones encontradas de la pleura
    pleura_ix_raw = np.zeros(config['nlin'])
    pleura_amp_raw = np.zeros(config['nlin'])

    for i in range(np.minimum(PLEU_MAX_SECTIONS, len(gSize)-1)):

        group = ix_ordered[i]             # Sumo 1 para exluir el grupo 0 que es el de los grupos que no cumplen
        line_valid = (gLabels == group)   # Sobrescribo las líneas válidas
        lim_valid  = gIndex[:, group]     # Indices a las líneas extremas del intervalo


        K = (PLEU_RANGE * (1/config['px2mm'])).astype('int')  # Tamaño de la ventana de búsqueda de la pleura en muestras
        # Busco la pleura como la máxima amplitud en una banda centrada en la estimación inicial
        pleura_ix = np.zeros(config['nlin'], dtype='int')  # índice a la pleura
        pleura_amp = np.zeros(config['nlin'])  # amplitud de la pleura

        # pleu_section_median=int(np.median(pleura_ini_fit[lim_valid[0]: lim_valid[1]]))
        #
        #
        # w1=pleu_section_median-K[0]
        # w2=pleu_section_median+K[1]
        for j in range(lim_valid[0], lim_valid[1] + 1):
            # Indices a los extremos de la ventana
            #TODO ESTO NO HACE FALTA  porque estoy dentro de los limites validos if not pleura_ini_fit[j]:
            w1 = np.maximum(0, pleura_ini_fit[j] - K[0])
            w2 = np.minimum(b_scan.shape[0] - 1, pleura_ini_fit[j] + K[1])  # Hacia adelante doy más margen porque la estimación inicial suele estar más arriba de la pleura

            if w2 > w1:

                pleura_ix[j] = np.argmax(b_scan[w1:w2, j]) + w1  # Indice al máximo en la ventana
                pleura_amp[j] = np.max(b_scan[w1:w2, j])  # Valor del máximo
            # else:
            #     pleura_ix[j] = pleura_ini_fit[j]  # Indice al máximo en la ventana
            #     pleura_amp[j] = b_scan[pleura_ix[j], j]         # Valor del máximo




        # Filto el perfil de la pleura para suavizarlo
        #pleura_ix[line_valid] = moving_average(pleura_ix[line_valid], PLEU_MED_MOV).astype('int')
        if gSize[group] > 2 * PLEU_MED_MOV + 1:
            pleura_ix[line_valid] = moving_median(pleura_ix[line_valid], PLEU_MED_MOV) # Filtro de mediana para eliminar outliers

        # Reduzco la pleura a la región continua con amplitud mayor que un umbral
        #gLabels, gSize, gIndex = busca_grupos(pleura_amp, PLEU_AMP_THR * np.max(pleura_amp, 0), 0, 0)
        #NUEVO: cierro los huecos para evitar acortar la pleura por bajadas puntuales de amplitud
        tmp = closing_filter((pleura_amp * line_valid) > PLEU_AMP_THR * np.max(pleura_amp * line_valid, 0), PLEU_CLOSE_FILTER)


        gLabels_2, gSize_2, gIndex_2 = busca_grupos(tmp, 1, 0, 0)
        group = np.argmax(gSize_2[1:]) + 1  # Grupo más grande entre los que cumplen
        line_valid = (gLabels_2 == group) * line_valid   # Sobrescribo las líneas válidas
        lim_valid = gIndex_2[:, group]      # Indices a los extremos del intervalo



        #todo: aquí podría hacer un nuevo ajuste cuadrático con el intervalo mayor, y después buscar en un intervalo pequeño para evitar saltos a líneas A
        #Vuelvo a detectar la pleura como el máximo en una ventana muy pequeña en torno al máximo anterior. Esto es necesario
        #porque los filtros de mediana y media mueven el máximo
        # for j in range(lim_valid[0], lim_valid[1] + 1):
        #     w1 = pleura_ix[j] - int(PLEU_RANGE[2] * config.mm2px)  # inicio de la ventana en muestras
        #     w2 = pleura_ix[j] + int(PLEU_RANGE[2] * config.mm2px)  # fin de la ventana en muestras
        #     pleura_ix[j]  = np.argmax(b_scan[w1:w2+1, j]) + w1  # Indice al máximo en la ventana
        #     pleura_amp[j] = np.max(b_scan[w1:w2+1, j])          # Valor del máximo
        #     #Calculo también sobre el B-Scan sin filtrar para analizar la pleura
        #     w1_raw = pleura_ix[j] - int(PLEU_RANGE[2] * config.mm2px )  # inicio de la ventana en muestras todo: permito más tolerancia para engancharme realmente al máximo
        #     w2_raw = pleura_ix[j] + int(PLEU_RANGE[2] * config.mm2px * 4)  # fin de la ventana en muestras
        #     # pleura_ix_raw[j] = np.argmax(b_scan_raw[w1_raw:w2_raw + 1, j]) + w1_raw  # Indice al máximo en la ventana
        #     # pleura_amp_raw[j] = np.max(b_scan_raw[w1_raw:w2_raw + 1, j])  # Valor del máximo


        pleura_ix_nofilt = pleura_ix.copy() # Indices a la pleura sin filtrar. Son necesarios para la detección de derrames

        # Filtro para suavizar la pleura pero no recalculo el valor del máximo. Lo hago así para conseguir una representación
        # más suave de la pleura sin falsear la medida de amplitud.
        if gSize_2[group] > 2 * PLEU_SMOOTH_FILTER+ 1:
            pleura_ix[line_valid] = moving_average(pleura_ix[line_valid], PLEU_SMOOTH_FILTER) # Filtro de media móvil para suavizar la pleura

        #verifico el tamaño de la pleura detectada y doy error si es muy pequeña
        if (lim_valid[1] - lim_valid[0]) > (PLEU_MIN_WIDTH):# and np.mean(pleura_amp[lim_valid[0]:lim_valid[1]]) > PLEU_UMB_AMP:
            # La sección cumple con el tamaño mínimo. Actualizo las variables de salida
            pleura_amp_out = pleura_amp_out + pleura_amp
            pleura_ix_out  = pleura_ix_out + pleura_ix
            pleura_ix_nofilt_out = pleura_ix_nofilt_out + pleura_ix_nofilt
            line_valid_out = np.logical_or(line_valid_out, line_valid)
            lim_valid_out[:,valid_sections] = lim_valid
            valid_sections = valid_sections + 1
        else:
            # La sección no es válida por tamaño
            pass

    if valid_sections == 0:
        print('No se detectó la pleura en el intervalo')

    return pleura_amp_out, pleura_ix_out, pleura_ix_nofilt_out, line_valid_out, lim_valid_out, valid_sections, pleura_amp_raw, pleura_ix_raw, pleura_ini_fit

from scipy.ndimage import label
def refine_pleura_vector(pleura_vector, bscan_data, jump_threshold=15, min_lines=5):
    '''
    refine_pleura_vector: Limpia el vector de índices de pleura.

    - jump_threshold: Máximo salto de píxeles permitido entre líneas seguidas.
    - energy_threshold: Valor de intensidad media debajo del cual consideramos que hay sombra.
    '''
    refined = pleura_vector.copy()


    # 1. Eliminar outliers por salto brusco (Continuidad)
    # Calculamos la diferencia entre muestras consecutivas
    diffs = np.abs(np.diff(refined, prepend=refined[0]))
    refined[diffs > jump_threshold] = 0

    # 2. Etiquetar las islas de detección
    structure = np.ones(3)
    labeled_array, num_features = label(refined > 0, structure=structure)

    if num_features == 0:
        return refined

    # 3. Analizar profundidad y longitud de cada isla
    segment_info = []  # Guardaremos (id, longitud, profundidad_media)

    for i in range(1, num_features + 1):
        mask = (labeled_array == i)
        length = np.sum(mask)

        # Filtro inicial: Si el segmento es ridículamente corto (ej. < 5 líneas), ni lo miramos
        if length < 5:
            refined[mask] = 0
            continue

        avg_depth = np.mean(refined[mask])
        segment_info.append({
            'id': i,
            'len': length,
            'depth': avg_depth
        })

    if not segment_info:
        return refined

    # 4. CRITERIO MAESTRO: Buscamos el segmento con MAYOR profundidad media
    # Ordenamos por profundidad de mayor a menor
    segment_info.sort(key=lambda x: x['depth'], reverse=True)

    # El primero de la lista es el más profundo (potencial pleura)
    maestro = segment_info[0]
    depth_reference = maestro['depth']

    # 5. Limpieza final
    for seg in segment_info:
        mask = (labeled_array == seg['id'])

        # A. Si es demasiado corto, se elimina (ruido)
        if seg['len'] < min_lines:
            refined[mask] = 0
            continue

        # B. Si el segmento está significativamente más arriba que el maestro
        # (Brillo muscular o fascia superficial)
        if (depth_reference - seg['depth']) > jump_threshold * 3.5:
            refined[mask] = 0

    return refined

    # 2. Discriminación por Sombra de Costilla
    # Analizamos una pequeña ventana debajo de la pleura detectada (p.ej. 20 píxeles)
    window_depth = 20

    # for i in range(n_lines):
    #     idx = int(refined_pleura[i])
    #     if idx > 0:
    #         # Extraemos la columna de datos debajo de la supuesta pleura
    #         # Aseguramos no salirnos del B-scan
    #         end_idx = min(idx + window_depth, bscan_data.shape[0])
    #         sub_pleura_region = bscan_data[idx + 2: end_idx, i]  # +2 para saltar el brillo de la pleura
    #
    #         if sub_pleura_region.size > 0:
    #             mean_energy = np.mean(sub_pleura_region)
    #
    #             # Si hay "sombra" (muy poca amplitud), es probable que sea una costilla
    #             if mean_energy < amp_threshold:
    #                 refined_pleura[i] = 0

    # # 3. Rellenar huecos pequeños y suavizar
    # # Aplicamos un filtro de mediana para eliminar espigas aisladas
    # refined_pleura = median_filter(refined_pleura, size=5)

    return refined_pleura


def review_pleura_ini(pleura_ini, mask, PLEU_UMB):
    start_point=True
    n_lin_gap=0
    GAP=5 #numero de muestras limite de salto para considera misma pleura entre una lina y la siguiente
    final_section = -1 #variable que parca el final de la seccion de la pleura
    last_line=len(pleura_ini)
    for i in range(len(pleura_ini)):
        if pleura_ini[i]!=0 and start_point: #entramos al caso de que sea pleura y estemos al comiento de un tramo
            start_point=False
            n_lin_gap = 0
            if i!=0:#comprobamos llegar a la primera linea
                for j in reversed(range(i)):#miramos hacia atras
                    #compruebo no entra en una seccion anterior de pleura
                    #section_dist=j-final_section
                    if j!=final_section:
                        pleu_ix_dif=pleura_ini[j+1]-pleura_ini[j]
                        if abs(pleu_ix_dif)>GAP and n_lin_gap<3: #si la diferencia es superior tenemos dos casos
                            if np.any(mask[pleura_ini[j+1]-5:pleura_ini[j+1]+5, j]>PLEU_UMB):#compruebo que el vecino en un rango de -5 +5 muestras tiene un valor de umbral valido
                                pleura_ini[j]=np.argmax(mask[pleura_ini[j+1]-5:pleura_ini[j+1]+5,j])+pleura_ini[j+1]-5
                                # n_lin_gap = 0
                            else:
                                pleura_ini[j]=0
                                # n_lin_gap += 1
        elif pleura_ini[i]!=0 and not start_point and i!=last_line-1: #caso de que estemos en una linea intermedia de la pleura
            n_lin_gap = 0
            pleu_ix_dif = pleura_ini[i + 1] - pleura_ini[i]
            if abs(pleu_ix_dif) > GAP and n_lin_gap<3:#si la diferencia es superior tenemos dos casos
                if np.any(mask[pleura_ini[i] - 5:pleura_ini[i] + 5, i+1] > PLEU_UMB):  # compruebo que el vecino en un rango de -5 +5 muestras tiene un valor de umbral valido
                    pleura_ini[i+1] = np.argmax(mask[pleura_ini[i] - 5:pleura_ini[i] + 5, i+1]) + pleura_ini[i] - 5
                    # n_lin_gap = 0
                else:
                    pleura_ini[i+1] = 0 #significa que la pleura se ha acabado por la derecha
                    final_section=i
                    # n_lin_gap += 1
                    start_point = True
        else:
            n_lin_gap += 1


    return pleura_ini
def detecta_pleura_frame(b_scan, b_scan_raw, b_scan_x, b_scan_nmu, pleura_ini_fit, nlin, mm2px,PLEU_UMB_AMP = None, PLEU_RANGE = None,
                         PLEU_MED_MOV = None, PLEU_AMP_THR = None, PLEU_RANGE_SHDW = None, PLEU_SHD_MIN_LINES = None,
                         PLEU_CLOSE_FILTER = None, PLEU_MIN_WIDTH = None, PLEU_SMOOTH_FILTER = None, PLEU_MAX_SECTIONS = None,prev_pleu=False,  PLEU_DZ_MAX = None):
    """Detects pleura in each image from the initial interval estimation.

    .. tabularcolumns:: |\Y{0.3}|\Y{0.7}|

    =====================   ==============================================================
    **Parameters**

    PLEU_UMB_AMP            Threshold to consider a pleura section as valid
                            (absolute value 0-255, compared with mean pleura value)
    PLEU_RANGE              Pleural search range around the initial estimate (mm)
    PLEU_MED_MOV            Number of median filter lines to remove outliers (2n+1)
    PLEU_AMP_THR            Threshold for defining pleural continuity (relative to maximum)
    PLEU_RANGE_SHDW         Range in mm from the pleura to measure amplitude and determine if it is a shadow
    PLEU_SHD_MIN_LINES      Minimum number of dark lines to define a shadow (2n+1)
    PLEU_CLOSE_FILTER       Closing filter size when measuring pleural continuity
    PLEU_MIN_WIDTH          Minimum horizontal size of pleura to be considered valid (mm)
    PLEU_SMOOTH_FILTER      Moving average filter size for pleural smoothing
    PLEU_MAX_SECTIONS       Maximum number of pleural sub-intervals I'm looking for
    =====================   ==============================================================

    """
    # Detecta la pleura en cada imagen a partir de la estimación inicial del intervalo
    # todo: esta función se podría intentar cambiar por una de procesamiento de imagen que busque una línea horizontal en la sub-imagen de la pleura entorno a la detección inicial

    #if PLEU_UMB_AMP == None: PLEU_UMB_AMP = 0.35#0.35#0.25  # Umbral para considerar una linea como válida
    if PLEU_UMB_AMP == None:        PLEU_UMB_AMP = 100     # Umbral para considerar una sección de pleura como válida (valor absuluto 0-255, se compara con valor medio de pleura)
    if PLEU_RANGE.all == None:      PLEU_RANGE   = np.array([1.5, 6, 0.5])  #4#3   # Rango de búsqueda de la pleura alrededor de la estimación inicial (mm)
    if PLEU_MED_MOV == None:        PLEU_MED_MOV = 15#5                     # nº de líneas del filtro de mediana para quitar outliers (2n+1)
    if PLEU_AMP_THR == None:        PLEU_AMP_THR = 0.6                      # Umbral para definir continuidad de la pleura (relativo al máximo)
    if PLEU_RANGE_SHDW.all == None: PLEU_RANGE_SHDW = np.array([15, 30])    # Rango en mm desde la pleura para medir amplitud y determinar si es sombra
    if PLEU_SHD_MIN_LINES == None:  PLEU_SHD_MIN_LINES = 5                  # número mínimo de líneas oscuras para definir una sombra (2n+1)
    if PLEU_CLOSE_FILTER == None:   PLEU_CLOSE_FILTER = 3#1                 # tamaño del filtro de closing cuando mido la continudidad de la pleura
    if PLEU_MIN_WIDTH == None:      PLEU_MIN_WIDTH = 30#10                     # Tamaño horizontal mínimo de la pleura para considerarla válida (mm)
    if PLEU_SMOOTH_FILTER == None:  PLEU_SMOOTH_FILTER = 5                  # Tamaño del filtro de media móvil para suavizar la pleura
    if PLEU_MAX_SECTIONS == None:   PLEU_MAX_SECTIONS = 3                   # Número máximo de sub-intervalos de pleura que busco
    if PLEU_DZ_MAX == None:         PLEU_DZ_MAX = 20                        # Salto máximo en muestras entre puntos consecutivos de la pleura

    # Elimino las líneas con poca amplitud que en general son la sombra de las costilla
    # line_med = np.mean(b_scan[int(np.mean(pleura_ini_fit)):, :], 0)  # Valor medio de la imagen a partir de la pleura
    # line_max = np.max(line_med)                        # Máximo valor medio
    # line_valid = line_med > PLEU_UMB_AMP * line_max    # Lineas válidas si superan el umbral

    # #Cambio a valor absoluto para determinar si es sombra, porque sino las líneas B que son más brillantes acortan la pleura
    # w = (PLEU_RANGE_SHDW * mm2px).astype('int') # Ventana de búsque de sombra en muestras
    # line_med = np.mean(b_scan[int(np.mean(pleura_ini_fit)) + np.arange(w[0],w[1]), :], 0)  # Valor medio de la imagen a partir de la pleura en la zona por debajo de la costilla pero no pegado
    # line_valid = line_med > PLEU_UMB_AMP #Cambio a un umbral fijo porque sino las lineas B me acortan la pleura. Uso solo la primera parte

    #Cambio a valor absoluto pero línea a línea
    #todo: se podría hacer una máscara para no tener que calcular los intervalos aquí
    line_valid = np.zeros(nlin, dtype='bool')
    line_med = np.zeros(nlin)
    if prev_pleu:
        line_valid=pleura_ini_fit>0
    else:
        for j in range(nlin):
        # print('OJO: Chapuza, pleura_functions, linea 430')
        # for j in range(80,400):
            w = pleura_ini_fit[j] + (PLEU_RANGE_SHDW * mm2px).astype('int') # Ventana de búsque de sombra en muestras
            w[0] = np.maximum(np.minimum(w[0], b_scan_nmu[j] - 100), pleura_ini_fit[j])
            w[1] = np.maximum(np.minimum(w[1], b_scan_nmu[j]), pleura_ini_fit[j] + 1)
            line_med[j] = np.mean(b_scan[np.arange(w[0],w[1]), j])  # Valor medio de la imagen a partir de la pleura en la zona por debajo de la costilla pero no pegado
            #line_valid[j] = line_med > PLEU_UMB_AMP #Cambio a un umbral fijo porque sino las lineas B me acortan la pleura. Uso solo la primera parte

        if PLEU_UMB_AMP == 0:
            line_valid = line_med > (np.mean(line_med)) # UMBRAL VARIABLE
        else:
            line_valid = line_med > PLEU_UMB_AMP

    line_valid = closing_filter(line_valid,PLEU_SHD_MIN_LINES) #No es sombra si no afecta a varias líneas consecutivas

    # #todo: NEW: elimino los extremos porque tienden a dar falsos positivos de líneas B. Sacar como parámetro
    #TODO: Comentar para poder etiquetar la pleura completa
    nlin_off = 9
    line_valid[0:nlin_off] = False
    line_valid[-nlin_off:] = False


    if line_valid.all == 0:
        raise Exception('No se detectó la pleura por baja amplitud')

    # Analizo los intervalos entre líneas oscuras (costillas en general)
    gLabels, gSize, gIndex = busca_grupos(line_valid, 1, 0, 0)

    ix_ordered = np.flip(np.argsort(gSize[1:])) + 1       # Ordeno el vector de tamaños de intervalo en orden descendente
                                                          # Quito el  0 para exluir el grupo 0 que es el de los grupos que no cumplen
    # Variables de salida
    pleura_amp_out = np.zeros(nlin)
    pleura_ix_out = np.zeros(nlin, 'int')
    pleura_ix_nofilt_out = np.zeros(nlin, 'int')
    line_valid_out = np.zeros(nlin, 'bool')
    lim_valid_out  = np.zeros([2, PLEU_MAX_SECTIONS])
    valid_sections = 0  # Número se secciones encontradas de la pleura
    pleura_ix_raw = np.zeros(nlin)
    pleura_amp_raw = np.zeros(nlin)

    for i in range(np.minimum(PLEU_MAX_SECTIONS, len(gSize)-1)):

        group = ix_ordered[i]             # Sumo 1 para exluir el grupo 0 que es el de los grupos que no cumplen
        line_valid = (gLabels == group)   # Sobrescribo las líneas válidas
        lim_valid  = gIndex[:, group]     # Indices a las líneas extremas del intervalo

        K = (PLEU_RANGE * mm2px).astype('int')  # Tamaño de la ventana de búsqueda de la pleura en muestras
        # Busco la pleura como la máxima amplitud en una banda centrada en la estimación inicial
        pleura_ix = np.zeros(nlin, dtype='int')      # índice a la pleura
        pleura_amp = np.zeros(nlin)     # amplitud de la pleura
        for j in range(lim_valid[0], lim_valid[1] + 1):
            #Indices a los extremos de la ventana
            w1 = np.maximum(0, pleura_ini_fit[j] - K[0])
            w2 = np.minimum(b_scan.shape[0] - 1, pleura_ini_fit[j] + K[1]) #Hacia adelante doy más margen porque la estimación inicial suele estar más arriba de la pleura
            if w2 > w1:
                pleura_ix[j]  = np.argmax(b_scan[w1:w2, j]) + w1 # Indice al máximo en la ventana
                pleura_amp[j] = np.max(b_scan[w1:w2, j])         # Valor del máximo

        # Filto el perfil de la pleura para suavizarlo
        #pleura_ix[line_valid] = moving_average(pleura_ix[line_valid], PLEU_MED_MOV).astype('int')
        if gSize[group] > 2 * PLEU_MED_MOV + 1:
            pleura_ix[line_valid] = moving_median(pleura_ix[line_valid], PLEU_MED_MOV) # Filtro de mediana para eliminar outliers

        # Reduzco la pleura a la región continua con amplitud mayor que un umbral
        #gLabels, gSize, gIndex = busca_grupos(pleura_amp, PLEU_AMP_THR * np.max(pleura_amp, 0), 0, 0)
        #NUEVO: cierro los huecos para evitar acortar la pleura por bajadas puntuales de amplitud
        tmp = closing_filter((pleura_amp * line_valid) > PLEU_AMP_THR * np.max(pleura_amp * line_valid, 0), PLEU_CLOSE_FILTER)
        #

        gLabels_2, gSize_2, gIndex_2 = busca_grupos(tmp, 1, 0, 0)
        group = np.argmax(gSize_2[1:]) + 1  # Grupo más grande entre los que cumplen
        line_valid = (gLabels_2 == group) * line_valid   # Sobrescribo las líneas válidas
        lim_valid = gIndex_2[:, group]      # Indices a los extremos del intervalo



        #todo: aquí podría hacer un nuevo ajuste cuadrático con el intervalo mayor, y después buscar en un intervalo pequeño para evitar saltos a líneas A
        #Vuelvo a detectar la pleura como el máximo en una ventana muy pequeña en torno al máximo anterior. Esto es necesario
        #porque los filtros de mediana y media mueven el máximo
        for j in range(lim_valid[0], lim_valid[1] + 1):
            w1 = pleura_ix[j] - int(PLEU_RANGE[2] * mm2px)  # inicio de la ventana en muestras
            #AÑADO ESTE CAMBIO PORQUE A VECES w1 es negativo y explota al calcular argmax
            if w1<0: w1=0
            w2 = pleura_ix[j] + int(PLEU_RANGE[2] * mm2px)  # fin de la ventana en muestras
            pleura_ix[j]  = np.argmax(b_scan[w1:w2+1, j]) + w1  # Indice al máximo en la ventana
            pleura_amp[j] = np.max(b_scan[w1:w2+1, j])          # Valor del máximo
            #Calculo también sobre el B-Scan sin filtrar para analizar la pleura
            w1_raw = pleura_ix[j] - int(PLEU_RANGE[2] * mm2px )  # inicio de la ventana en muestras todo: permito más tolerancia para engancharme realmente al máximo
            w2_raw = pleura_ix[j] + int(PLEU_RANGE[2] * mm2px * 4)  # fin de la ventana en muestras
            pleura_ix_raw[j] = np.argmax(b_scan_raw[w1_raw:w2_raw + 1, j]) + w1_raw  # Indice al máximo en la ventana
            pleura_amp_raw[j] = np.max(b_scan_raw[w1_raw:w2_raw + 1, j])  # Valor del máximo

        # Me quedo con el intervalo más grande cuyos puntos no salten demasiado de uno a otro
        # todo: puede que esto no sirva para nada
        tmp_3 = pleura_ix_raw * line_valid
        gLabels_3, gSize_3, gIndex_3 = busca_grupos(tmp_3, 50, 2, 1) #todo: sacar fuera este parámetro (el 30)
        # tmp_3 = closing_filter(gLabels_3 > 0,1)
        # gLabels_3, gSize_3, gIndex_3 = busca_grupos(tmp_3, 1, 0, 0) #todo: intento de cerrar huecos
        if len(gSize_3) > 1:
            group_3 = np.argmax(gSize_3[1:]) + 1  # Grupo más grande entre los que cumplen
            # line_valid = (gLabels_3 == group_3) * line_valid   # Sobrescribo las líneas válidas
            # lim_valid = gIndex_3[:, group_3]      # Indices a los extremos del intervalo

        pleura_ix_nofilt = pleura_ix.copy() # Indices a la pleura sin filtrar. Son necesarios para la detección de derrames

        # Filtro para suavizar la pleura pero no recalculo el valor del máximo. Lo hago así para conseguir una representación
        # más suave de la pleura sin falsear la medida de amplitud.
        if gSize_2[group] > 2 * PLEU_SMOOTH_FILTER+ 1:
            pleura_ix[line_valid] = moving_average(pleura_ix[line_valid], PLEU_SMOOTH_FILTER) # Filtro de media móvil para suavizar la pleura

        #verifico el tamaño de la pleura detectada y doy error si es muy pequeña
        if (b_scan_x[pleura_ix[lim_valid[1]], lim_valid[1]] - b_scan_x[pleura_ix[lim_valid[0]], lim_valid[0]]) > (PLEU_MIN_WIDTH) and np.mean(pleura_amp[lim_valid[0]:lim_valid[1]]) > PLEU_UMB_AMP:
            # La sección cumple con el tamaño mínimo. Actualizo las variables de salida
            pleura_amp_out = pleura_amp_out + pleura_amp
            pleura_ix_out  = pleura_ix_out + pleura_ix
            pleura_ix_nofilt_out = pleura_ix_nofilt_out + pleura_ix_nofilt
            line_valid_out = np.logical_or(line_valid_out, line_valid)
            lim_valid_out[:,valid_sections] = lim_valid
            valid_sections = valid_sections + 1
        else:
            # La sección no es válida por tamaño
            pass

    if valid_sections == 0:
        raise Exception('No se detectó la pleura en el intervalo')

    return pleura_amp_out, pleura_ix_out, pleura_ix_nofilt_out, line_valid_out, lim_valid_out, valid_sections, pleura_amp_raw, pleura_ix_raw


def detect_irregularity_frame(b_scan, pleura_amp, pleura_ix, pleura_lim_valid, pleura_sections, mm2px, nlin, IREG_R0 = None, IREG_UMB = None, IREG_WIDTH = None, BLINE_MORPH_FILTER = None):
    """Function detecting pleural irregularity by measuring the width of the pleural echo.

    =====================   ==============================================================
    **Parameters**

    IREG_R0                 Distance up to which I look for the drop to the threshold (mm)
    IREG_UMB                Threshold relative to the pleural maximum
    IREG_WIDTH              Maximum width to consider normal pleura
    BLINE_MORPH_FILTER      Size of open and close morphological filters (2m+1)
    =====================   ==============================================================

    """
    # Función que detecta la irregularidad pleural midiendo la anchura del eco de la pleura

    # todo: esta función falla cuando hay mucha ganancia, porque el eco de la pleura está saturado, tarda más en bajar y lo detecto como engrosado
    # Se podría medir el ancho de todas las líneas y marcar como irregulares aquellas que se alejan demasiado de la media o media. Sería una medida
    # relativa, para indicar las zonas engrosadas con respecto a la media. Se podría mantener como irregular también aquellas que superan un umbral
    # absoluto, pero éste bastante más alto (para detectar pleuras muy gruesas e irregulares en toda su longitud.

    if IREG_R0 == None:    IREG_R0  = 15     # Distancia hasta la que busco la caída al umbral (mm)
    if IREG_UMB == None:   IREG_UMB = 0.8    # Umbral relativo al máximo de la pleura
    if IREG_WIDTH == None: IREG_WIDTH = 4#3.5  # Ancho máximo para considerar la pleura normal
    if BLINE_MORPH_FILTER == None:  BLINE_MORPH_FILTER = 2  # Tamaño de los filtros morfológicos de open y close (2m+1)

    #Convierto las constantes a mm
    IREG_R0_int    = int(IREG_R0 * mm2px)
    IREG_WIDTH_int = int(IREG_WIDTH * mm2px)

    ireg_pleura_out = np.zeros(nlin, 'bool')

    for j in range(pleura_sections): # Analizo cada sub-pleura por separado
        ireg_pleura = np.zeros(nlin, dtype='bool')  # Bandera de irregularidad pleural
        for i in range(pleura_lim_valid[0,j], pleura_lim_valid[1,j]+1):
            ascan = b_scan[pleura_ix[i]:,i] # Copio la señal desde la pleura en adelante
            k = 0
            while (ascan[k] > IREG_UMB * pleura_amp[i]) and (k < IREG_R0_int):
                k = k + 1
            ireg_pleura[i] = k > IREG_WIDTH_int

        # Aplico dos filtros morfológicos: CLOSE para cerrar huecos entre líneas válidas y OPEN para eliminar puntos aislados
        ireg_pleura = closing_filter(ireg_pleura, BLINE_MORPH_FILTER)
        ireg_pleura = opening_filter(ireg_pleura, BLINE_MORPH_FILTER).astype('bool')

        ireg_pleura_out = np.logical_or(ireg_pleura_out, ireg_pleura)

    return ireg_pleura_out

def filter_ireg_sequence(ireg, IREG_CLOSE_FILTER = None, IREG_OPEN_FILTER = None):
    """Morphological filter to close gaps and eliminate outliers. Requires 3 frames to operate."""
    # Filtro morfológico para cerrar huecos y eliminar outliers. Necesita 3 frames para operar

    if IREG_CLOSE_FILTER == None: IREG_CLOSE_FILTER = np.ones([4,3],np.uint8)  # Filtro de "close"
    if IREG_OPEN_FILTER == None:  IREG_OPEN_FILTER  = np.ones([2,3],np.uint8)  # Filtro de "open"

    tmp         = cv2.morphologyEx(ireg.astype('uint8'), cv2.MORPH_CLOSE, IREG_CLOSE_FILTER)
    ireg[:,1]   = tmp[:,1] # Me quedo sólo con la línea central porque la anterior y la última están afectadas por el transitorio del filtro
    ireg_out    = cv2.morphologyEx(ireg.astype('uint8'), cv2.MORPH_OPEN, IREG_OPEN_FILTER).astype('bool')


    return ireg_out[:,1]