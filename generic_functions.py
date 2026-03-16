# -*- coding: utf-8 -*-
# """
# Created on Sun May  3 01:57:25 2020
#
# @author: jorge camacho
#
# rutinas genéricas como filtros, búsqueda de mínimos y máximos, etc.
# muchas de estas funciones están compiladas con jit para ganar velocidad
# """
"""Generic routines such as filters, minimum and maximum search, etc.
    Many of these functions are compiled with jit for speed."""
from   numba import jit
import numpy as np

@jit(nopython=True, parallel=False, cache=True)
def moving_substract (s,m):
    """
    Subtracts from each sample the average in a window of size 2m+1 centered on the sample.
    It is a high-pass filter. The larger the window, the lower the cutoff frequency.
    In the initial and final transients, a window of the largest possible size is used.

    **Inputs:**
        - s : signal to be filtered
        - m : window size 2m+1
    **Outputs:**
        - o : filtered signal

    """
    #Resta a cada muestra la media en una ventana de tamaño 2m+1 centrada en la muestra
    #Es un filtro paso-alto. Cuando mayor es la ventana, menor es la frecuencia de corte
    #en los transitorios inicial y final se utiliza una ventana del mayor tamaño posible
    #
    #Entradas:
    #         - s : señal a filtrar
    #         - m : Tamaño de la ventana 2m+1
    #Salidas:
    #         - o : señal filtrada

    o = np.zeros(s.size)                    #Reservo memoria
    for i in range(0,m):                    #Transitorio inicial
        o[i] = s[i] - np.mean(s[0:i+m+1])     #Se recorta la ventana por la izquierda

    for i in range(m,s.size-m):             #Región central de la señal
        o[i] = s[i] - np.mean(s[i-m:i+m+1])   #Se utiliza la ventana completa de tamaño 2m+1

    for i in range(s.size-m,s.size-1):          #Transitorio final
        o[i] = s[i] - np.mean(s[i-m:s.size-1])  #Se recorta la ventana por la derecha

    #todo Hay algún error con los índices en el transitorio final, por eso fitro hasta s.size-1 y asigno o[-1] = o[-2] REVISAR Y CORREGIR
    o[-1] = o[-2]
    return o

@jit(nopython=True, parallel=False, cache=True)
def moving_average(s,m):
    """Moving average (low-pass) filter size 2m + 1.

        **Inputs:**
            - s : signal to be filtered
            - m : window size 2m+1
        **Outputs:**
            - o : filtered signal"""
    #Filtro de media móvil (paso-bajo) de tamaño 2m + 1
    #
    #Entradas:
    #         - s : señal a filtrar
    #         - m : Tamaño de la ventana 2m+1
    #Salidas:
    #         - o : señal filtrada

    o = np.zeros(s.size)
    for i in range(0,m):
        o[i] = np.mean(s[0:i+m+1])
        
    for i in range(m,s.size-m):
        o[i] = np.mean(s[i-m:i+m+1])
        
    for i in range(s.size-m,s.size):
        #o[i] = np.mean(s[i:s.size - 1])
        o[i] = np.mean(s[i-m:s.size])  #OJO: lo cambio pero no se que efecto tiene
    # o[-1] = s[-1]
    return o


@jit(nopython=True, parallel=False, cache=True)
def moving_median(s, m):
    """Moving average (low-pass) filter size 2m + 1.

            **Inputs:**
                - s : signal to be filtered
                - m : window size 2m+1
            **Outputs:**
                - o : filtered signal"""
    # Filtro de media móvil (paso-bajo) de tamaño 2m + 1
    #
    # Entradas:
    #         - s : señal a filtrar
    #         - m : Tamaño de la ventana 2m+1
    # Salidas:
    #         - o : señal filtrada

    o = np.zeros(s.size)
    for i in range(0, m):
        o[i] = np.median(s[0:i+m+1])

    for i in range(m, s.size - m):
        o[i] = np.median(s[i - m:i+m+1])

    for i in range(s.size - m, s.size):
        # o[i] = np.mean(s[i:s.size - 1])
        o[i] = np.median(s[i - m:s.size])  # OJO: lo cambio pero no se que efecto tiene
    # o[-1] = s[-1]
    return o

@jit(nopython=True, parallel=False, cache=True)
def closing_filter(s, m):
    """Morphological "closing" type filter of size 2m + 1.

            **Inputs:**
                - s : signal to be filtered
                - m : window size 2m+1
            **Outputs:**
                - o : filtered signal"""
    # Filtro tipo morfológico de "closing"  de tamaño 2m + 1
    #
    # Entradas:
    #         - s : señal a filtrar
    #         - m : Tamaño de la ventana 2m+1
    # Salidas:
    #         - o : señal filtrada

    #Expand
    o = np.zeros(s.size)
    for i in range(0, m):
        o[i] = s[0:i + m + 1].any() == 1

    for i in range(m, s.size - m):
        o[i] = s[i - m:i + m + 1].any() == 1

    for i in range(s.size - m, s.size):
        o[i] = s[i - m:s.size].any() == 1

    #Erode
    s = o.copy()
    o = np.zeros(s.size)
    for i in range(0, m):
        o[i] = s[0:i + m + 1].all() == 1

    for i in range(m, s.size - m):
        o[i] = s[i - m:i + m + 1].all() == 1

    for i in range(s.size - m, s.size):
        o[i] = s[i - m:s.size].all() == 1

    return o

@jit(nopython=True, parallel=False, cache=True)
def opening_filter(s, m):
    """Morphological "opening" type filter of size 2m + 1.

                **Inputs:**
                    - s : signal to be filtered
                    - m : window size 2m+1
                **Outputs:**
                    - o : filtered signal"""
    # Filtro tipo morfológico de "opening"  de tamaño 2m + 1
    #
    # Entradas:
    #         - s : señal a filtrar
    #         - m : Tamaño de la ventana 2m+1
    # Salidas:
    #         - o : señal filtrada

    #Erode
    o = np.zeros(s.size)
    for i in range(0, m):
        o[i] = s[0:i + m + 1].all() == 1

    for i in range(m, s.size - m):
        o[i] = s[i - m:i + m + 1].all() == 1

    for i in range(s.size - m, s.size):
        o[i] = s[i - m:s.size].all() == 1

    #Expand
    s = o.copy()
    o = np.zeros(s.size)
    for i in range(0, m):
        o[i] = s[0:i + m + 1].any() == 1

    for i in range(m, s.size - m):
        o[i] = s[i - m:i + m + 1].any() == 1

    for i in range(s.size - m, s.size):
        o[i] = s[i - m:s.size].any() == 1

    return o

@jit(nopython=True, parallel=False, cache=True)
def busca_grupos(data, param, op, noZeros):
    """Searches for contiguous groups in a vector that meet the criteria (excluding 0 values):

            - op = 0 : data >= param
            - op = 1 : data < param
            - op = 2 : abs(data[i]-data[i-1]) < param
            - noZeros = 1 : disregard elements with value zero

            Returns:

            - g = vector of size data.size with the group each element belongs to group '0' means that the element does not meet the criterion and is not in any group

            - ng = number of elements in each group

            - ix = initial and final element of each group (size 2xn.size)
        """

    # Busca grupos contiguos en un vector que cumplan el criterio (excluyendo los valores 0):
    # op = 0 : data >= param
    # op = 1 : data < param
    # op = 2 : abs(data[i]-data[i-1]) < param
    # noZeros = 1 : no tienen en cuenta los elementos que valen cero
    # devuelve
    # g  = vector de tamaño data.size con el grupo al que pertenece cada elemento
    #      el grupo '0' significa que el elemento no cumple el criterio y no está en ningún grupo
    # ng = número de elementos de cada grupo
    # ix = elemento inicial y final de cada grupo (tamaño 2xn.size)

    #todo: agregar la opción de unir intervalos separados por menos de M puntos. La idea es que si dos grupos están separados por 1 sólo elemento que no cumple, es un outlier

    g = np.zeros(data.size) # Grupo al que pertenece cada elemento
    dentro = 0 # Bandera que indica si estoy dentro de un intervalo válido
    ixg    = 0 # Indice al grupo actual
    n0     = 0 # Número de elementos que no pertenecen a ningún grupo
    ng     = np.array([0]) # Número de elementos de cada grupo
    ix     = np.array([[0], [data.size - 1]]) # elemento inicial y final de cada intervalo
    for i in range(data.size): #para cada elemento del vector
        #Verifico si se cumple la condición según el operador 'op' y la bandera noZeros
        if (((data[i]>0) and (noZeros)) or not(noZeros)) and \
                (((data[i] >= param) and (op == 0))
                 or ((data[i] >= param) and (op == 1))
                 or ((np.abs(data[i] - data[i - 1]) < param) and (op == 2))):
            if dentro == 0:  # Cumple condición y estaba fuera: comienza intervalo nuevo
                dentro  = 1         # Bandera dentro de intervalo
                ixg     = ixg + 1   # Ingremento el número de grupos
                n       = 1         # Número de elementos del grupo actual
                g[i]    = ixg       # Etiqueta del grupo al que pertenece el elemento
                ng      = np.append(ng, 0) # Incremento el 1 el vector de nº de elementos
                ix      = np.append(ix, np.array([[i], [0]]), 1) # Incremento y marco el inicio del intervalo
            else:
                # Se cumple la condición y estoy dentro de un intevalo : sigo en el mismo grupo
                g[i] = ixg  # Etiqueto el elemento
                n = n + 1   # Incremento el número de elementos del grupo
        else: # El elemento no cumple con el criterio
            n0 = n0 + 1  # Incremento el núero de elementos que no cumplen el criterio
            if dentro == 1:  # Estoy dentro del intervalo y no cumple : se cierra el grupo
                dentro  = 0  # Bajo la bandera dentro de grupo
                g[i]    = 0  # Etiqueto el elemento en el grupo 0
                ng[ixg] = n  # Actualizo el número de elementos en el grupo que estoy cerrando
                ix[1, ixg] = i - 1 # Indice al último elemento del grupo que estoy cerrando
            else:
                # No cumple el criterio y está fuera de un intervalo : sigo fuera
                g[i] = 0 # Etiqueto el elemento en el grupo 0

    if dentro == 1:  # Terminé dentro de un intervalo. Lo cierro
        ng[ixg]     = n # Número de elementos del grupo
        ix[1, ixg]  = i # Índice al elemento final del grupo

    ng[0] = n0  # número de elementos que no cumplen el criterio

    return g, ng, ix