# -*- coding: utf-8 -*-
# """
# Created on 21/07/2020
# @author: Jorge Camacho
#
# Funciones relacionadas con el manejo de la imagen: Conversión de barrido, filtros morfológicos, etc.
# """
"""
Functions related to image handling: Sweep conversion, morphological filters, etc.
"""

from   numba import jit
import numpy as np
import cv2
from generic_functions import *
from scipy.signal import savgol_filter

#todo: compilar la función scan_convert
#@jit(nopython=True, parallel=False, cache=True)
def scan_convert(frames, xl, xr, cx, cy, nx, ny, frame_count):
    """Conversion from rectangular image scan (pixels) to sector scan (lines)"""
    #Conversión de barrido de imagen rectangular (píxeles) a barrido sectorial (líneas)

    #Conversión de barrido de rectangular a sectorial
    nlin        = int(xr-xl)                             #número de líneas del barrido angular
    nsamples    = int(np.sqrt((nx/2)**2+ny**2))     # número máximo posible de muestras (diagonal desde el pto. medio)
    b_scans     = np.zeros([nsamples, nlin, frame_count])  # buffer de imagenes en polares
    b_scans_dif = np.zeros([nsamples, nlin, frame_count])  # imagenes diferenciales en polares
    b_scans_x   = np.zeros([nsamples, nlin], dtype='int')  # Coordenadas x de las muestras
    b_scans_y   = np.zeros([nsamples, nlin], dtype='int')  # Coordenadas y de las muestras
    b_scans_val = np.zeros([nsamples, nlin], dtype='bool') # Muestras válidas (dentro de la imagen)
    b_scans_nmu = np.zeros(nlin)                           # Número de muestras válido de cada ascan
    r           = np.arange(0,nsamples)                    # Vector de rango en polares

    for i in range(frame_count):
        for j in range(xl,xr): #El número de líneas se define igual al numero de píxeles en la parte superior de la imagen

            if i == 0:  # Calculo las coordenadas y muestras válidas una sola vez
                p = np.array([j, 0])                              # punto de inicio del barrido
                D = np.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2)  # distancia al centro
                v = np.array([p[0] - cx, p[1] - cy]) / D          # vector director del a-scan
                #Calculo las coordenadas x e y de cada muestra del A-Scan
                b_scans_x[:,j-xl]   = np.round((p[0]+v[0]*r)).astype('int')
                b_scans_y[:,j-xl]   = np.round((p[1]+v[1]*r)).astype('int')
                #Marco las muestras válidas que están dentro de la imagen rectangular
                b_scans_val[:,j-xl] = (b_scans_x[:, j-xl] > 0) & \
                                        (b_scans_x[:, j-xl] < nx) & \
                                        (b_scans_y[:, j-xl] > 0) & \
                                        (b_scans_y[:,j-xl] < ny)
                #Guardo el número de muestras válidos buscando el úlmtimo válido del ascan
                b_scans_nmu[j-xl] = np.argwhere(b_scans_val[:,j-xl] == 1)[-1]
            #Asigno las muestras por vecino más próximo
            b_scans[b_scans_val[:,j-xl],j-xl,i] = frames[b_scans_y[b_scans_val[:,j-xl],j-xl], b_scans_x[b_scans_val[:,j-xl],j-xl], i]

    #Calculo la imagen diferencial en polares
    b_scans_dif[:,:,1:] = np.abs(b_scans[:,:,1:] - b_scans[:,:,0:-1])

    return nlin, b_scans, b_scans_dif, b_scans_x, b_scans_y, b_scans_val, b_scans_nmu


def scan_convert_single_image(frames, xl, xr, cx, cy, nx, ny):
    """Conversion from rectangular image scan (pixels) to sector scan (lines)"""
    #Conversión de barrido de imagen rectangular (píxeles) a barrido sectorial (líneas)

    #Conversión de barrido de rectangular a sectorial
    nlin        = int(xr-xl)                             #número de líneas del barrido angular
    nsamples    = int(np.sqrt((nx/2)**2+ny**2))     # número máximo posible de muestras (diagonal desde el pto. medio)
    b_scans     = np.zeros([nsamples, nlin])  # buffer de imagenes en polares
    b_scans_dif = np.zeros([nsamples, nlin])  # imagenes diferenciales en polares
    b_scans_x   = np.zeros([nsamples, nlin], dtype='int')  # Coordenadas x de las muestras
    b_scans_y   = np.zeros([nsamples, nlin], dtype='int')  # Coordenadas y de las muestras
    b_scans_val = np.zeros([nsamples, nlin], dtype='bool') # Muestras válidas (dentro de la imagen)
    b_scans_nmu = np.zeros(nlin)                           # Número de muestras válido de cada ascan
    r           = np.arange(0,nsamples)                    # Vector de rango en polares

    for j in range(xl,xr): #El número de líneas se define igual al numero de píxeles en la parte superior de la imagen

        p = np.array([j, 0])                              # punto de inicio del barrido
        D = np.sqrt((p[0] - cx) ** 2 + (p[1] - cy) ** 2)  # distancia al centro
        v = np.array([p[0] - cx, p[1] - cy]) / D          # vector director del a-scan
        #Calculo las coordenadas x e y de cada muestra del A-Scan
        b_scans_x[:,j-xl]   = np.round((p[0]+v[0]*r)).astype('int')
        b_scans_y[:,j-xl]   = np.round((p[1]+v[1]*r)).astype('int')
        #Marco las muestras válidas que están dentro de la imagen rectangular
        b_scans_val[:,j-xl] = (b_scans_x[:, j-xl] > 0) & \
                                (b_scans_x[:, j-xl] < nx) & \
                                (b_scans_y[:, j-xl] > 0) & \
                                (b_scans_y[:,j-xl] < ny)
        #Guardo el número de muestras válidos buscando el úlmtimo válido del ascan
        b_scans_nmu[j-xl] = np.argwhere(b_scans_val[:,j-xl] == 1)[-1]
        #Asigno las muestras por vecino más próximo
        b_scans[b_scans_val[:,j-xl],j-xl] = frames[b_scans_y[b_scans_val[:,j-xl],j-xl], b_scans_x[b_scans_val[:,j-xl],j-xl]]

    return nlin, b_scans, b_scans_x, b_scans_y, b_scans_val, b_scans_nmu

def get_valid_frames(b_scans_dif, frame_count, mm2px, fps, SIMILARITY_RANGE = None, SIMILARITY_MARGIN = None, SIMILARITY_FILTER = None,
                     SIMILARITY_MIN_VALID_TIME = None):
    """Determine the valid frames by analyzing the movement above the pleura. If the movement is low the frame is valid."""
    #Determina los frames válidos analizando el movimiento por encima de la pleura. Si el movimiento es bajo el frame es válido

    #Constantes por defecto
    if SIMILARITY_RANGE.all == None:  SIMILARITY_RANGE  = np.array([0,25]) #25#12      # Rango en mm en el que analizo el movimiento
    if SIMILARITY_MARGIN == None: SIMILARITY_MARGIN = 0.003  # Margen de variación que acepto en la función de similitud
    if SIMILARITY_FILTER == None: SIMILARITY_FILTER = 3      # Filtro de media movil para suavizar la función de similitud (2n+2)
    if SIMILARITY_MIN_VALID_TIME == None: SIMILARITY_MIN_VALID_TIME = 0.75 # Tiempo mínimo (en segundos) que tiene que durar un intervalo válido

    SIMILARITY_SAMPLE_RANGE  = (SIMILARITY_RANGE * mm2px).astype('int')    # Conversión de mm a muestras
    SIMILARITY_MIN_VALID = int(SIMILARITY_MIN_VALID_TIME * fps) # Conversión de segundos a frames

    frames_sim = np.zeros(frame_count)                       # Vector de similitud

    for i in range(1, frame_count): #Calculo la función de similitud
        frames_sim[i] = 1 - np.mean(b_scans_dif[SIMILARITY_SAMPLE_RANGE[0]:SIMILARITY_SAMPLE_RANGE[1],:,i])/255 #Índice de similitud entre imagenes consecutivas

    #Calculo frames válidos
    sim_median = np.median(frames_sim)                         #Valor de referencia de similitud (mediana)
    frames_sim = moving_average(frames_sim,SIMILARITY_FILTER)  #filtro de media movil para suavizar la función de similitud
    valid_frames = frames_sim > (sim_median-SIMILARITY_MARGIN) #Frames válidos si se mueve poco la sonda.

    #Busco intervalos válidos para estimar la pleura dentro de cada intervalo
    g, n, ix = busca_grupos(valid_frames, 1, 0, 0)

    if n.size == 1: #No hay intervalo válido
        raise Exception('No se encontró un intervalo de video válido')
    else:
        valid_intervals = np.sum(n[1:] > SIMILARITY_MIN_VALID) #nº de intervalos que cumplen con el criterio (quito el intervalo 0)

    if valid_intervals == 0:  # Si no hay ningún intervalo válido doy error
        raise Exception('No se encontró un intervalo de video válido')

    b_scans_dif_mean = np.zeros([b_scans_dif.shape[0], b_scans_dif.shape[1], valid_intervals])
    valid_intervals_ix = np.zeros([2, valid_intervals], dtype='int') #Indices a inicio y final de cada intevalo válido

    # Vector con el intervalo al que pertenece cada frame. -1 significa frame no válido
    frames_interval = -1 * np.ones(frame_count)

    #Recorro los grupos y calculo la imagen promedio de cada grupo
    current_interval = 0 #Indice al intervalo válido actual
    for j in range(1,n.size):
        if n[j] > SIMILARITY_MIN_VALID: #si el intervalo es grande
            b_scans_dif_mean[:, :, current_interval] = np.mean(b_scans_dif[:, :, ix[0, j]:ix[1, j]+1], 2)  # Promedio las imágenes diferenciales
            valid_intervals_ix[:, current_interval] = ix[:,j] # Indices inicial y final de los intervalos válidos
            frames_interval[ix[0, j]:ix[1, j]+1] = current_interval # Guardo el intervalo al que pertenecen los frames
            current_interval = current_interval + 1
        else: #el intervalo es muy pequeño
            valid_frames[ix[0, j]:ix[1, j]+1] = 0 #Marco los frames como no válidos

    return valid_frames, valid_intervals, valid_intervals_ix, b_scans_dif_mean, frames_interval

def get_cscan(b_scan, b_scan_val, b_scan_x, nx, pleura_ix, pleura_lim_val, pleura_sections, mm2px, CSCAN_INI = None, CSCAN_FIN = None, CSCAN_FILT = None):
    """Calculation of the C-Scan for the given image"""
    # Calculo el C-Scan para la imagen actual

    if CSCAN_INI == None:  CSCAN_INI = 15 # Rango inicial del C-Scan desde la pleura
    if CSCAN_FIN == None:  CSCAN_FIN = 30 # Rango final del C-Scan desde la pleura
    if CSCAN_FILT == None: CSCAN_FILT = 3 # Tamaño del filtro de media móvil para suavizar el C-Scan

    # Conversión a muestras
    CSCAN_FIN_n = int(CSCAN_FIN * mm2px)
    CSCAN_INI_n = int(CSCAN_INI * mm2px)

    # Recorro la imagen generando el C-SCan
    ns, nlin = b_scan.shape
    c_scan   = np.zeros(nlin) # C-Scan en coordenadas polares
    c_scan_x = np.zeros(nx)   # C-Scan en coordenadas rectangulares

    for k in range(pleura_sections):
        for i in range(pleura_lim_val[0,k], pleura_lim_val[1,k] + 1):

            ascan = b_scan[b_scan_val[:,i], i] # Copio la línea actual

            # Calculo los límites de la ventana y verifico que no me salgo de la imagen
            w1 = np.minimum(int(pleura_ix[i] + CSCAN_INI_n), ascan.size)
            w2 = np.minimum(int(pleura_ix[i] + CSCAN_FIN_n), ascan.size)

            if w2 > w1:
                c_scan[i] = np.mean(ascan[w1:w2]) # Valor medio de la imagen en la ventana

            # Genero el C-Scan en coordenadas rectangulares
            c_scan_x[np.minimum(b_scan_x[pleura_ix[i], i], nx-1)] = c_scan[i] # Asigno el valor del C-scan al pixel X que corresponde

        # Completo los huecos en el c_scan_x que deja la conversión de polar a rectangular
        ix0 = pleura_lim_val[0,k] # línea izquierda de la pleura
        ix1 = pleura_lim_val[1,k] # línea derecha de la pleura
        for i in range(b_scan_x[pleura_ix[ix0],ix0], np.minimum(b_scan_x[pleura_ix[ix1],ix1] + 1, nx-1)):
            # Si no hay valor asignado copio el de la izquierda
            if c_scan_x[i] == 0: c_scan_x[i] = c_scan_x[i-1]

    # Filtro de media móvil para suavizar el C-SCan
    c_scan = moving_average(c_scan, CSCAN_FILT)

    return c_scan, c_scan_x

def calculate_cumulative_statistics(a_lines_valid, valid_pleura, pleura_sections, pleura_lim, pleura_ireg, pleura_line_valid, b_lines_n, b_lines_val):
    """Calculates cumulative statistics up to the current image"""
    # Calcula las estadísticas acumuladas hasta la imagen actual

    # Las líneas A se calculan para todas las secciones de la pleura
    det_a_lines = np.sum(np.sum(a_lines_valid * valid_pleura, 0) > 0)
    if np.sum(valid_pleura) > 0:
        a_lines_perc = int(det_a_lines / np.sum(valid_pleura) * 100)
    else:
        # No hay frames válidos. Evito la división por cero
        a_lines_perc = 0

    if np.sum(pleura_line_valid * valid_pleura) > 0:
        ireg_perc = np.sum(pleura_ireg * valid_pleura) / np.sum(pleura_line_valid * valid_pleura) * 100
        #b_lines_perc = np.sum(b_lines_val * valid_pleura) / np.sum(pleura_line_valid * valid_pleura) * 100

        #todo: chapuza. Lento y se hace muchas veces
        val = [0]
        for i in range(b_lines_val.shape[1]):

            # Líneas B e iregularidad pleural se calculan como el máximo porcentaje en frames y secciones
            for k in range(pleura_sections[i]):
                # Cojo los intervalos de la sección actual de la pleura
                ix1 = pleura_lim[0, i, k]
                ix2 = pleura_lim[1, i, k]

                if b_lines_val[ix1:ix2,i].any() and valid_pleura[i]:
                    # Si hay líneas B calculo el porcentaje y lo agrego al vector
                    val.append(np.sum(b_lines_val[ix1:ix2,i]) / np.sum(pleura_line_valid[ix1:ix2,i]) * 100 / np.maximum(b_lines_n[0,i], 1)) # todo: dividir entre b_lines_n es una chapuza para intentar identificar las líneas aisladas. Hay que revisar todo

        if len(val) > 0:
            ix_ordered = np.flip(np.argsort(val))
            # Quito el más alto para reducir outliers
            if len(ix_ordered) > 1:
                b_lines_perc = val[ix_ordered[1]]
            else:
                # hay uno solo
                b_lines_perc = val
        else:
            b_lines_perc = 0

    else:
        # Evito la división por cero
        ireg_perc    = 0
        b_lines_perc = 0

    b_lines_max = int(np.max(b_lines_n[0,:]))

    return a_lines_perc, ireg_perc, b_lines_max, b_lines_perc

def calculate_cumulative_statistics_v2(a_lines_valid, valid_pleura, pleura_sections, pleura_lim, pleura_ireg, pleura_line_valid, b_lines_n, b_lines_val,pleura_effusion_valid, consol_sub, consol, n_sections , PLEURA_INDEPENDIENT=False):
    """Calculates cumulative statistics up to the current image"""
    # Calcula las estadísticas acumuladas hasta la imagen actual

    # Las líneas A se calculan para todas las secciones de la pleura
    det_a_lines = np.sum(np.sum(a_lines_valid * valid_pleura, 0) > 0)
    if np.sum(valid_pleura) > 0:
        a_lines_perc = int(det_a_lines / np.sum(valid_pleura) * 100)
    else:
        # No hay frames válidos. Evito la división por cero
        a_lines_perc = 0

    n_frames = b_lines_val.shape[1] # Número de frames a analizar

    # Armo un vector de centros válidos y guardo los indices a frame y sección
    b_lines_conf = 0
    sec_center = []
    sec_width = []
    sec_index = []
    sec_blin  = []
    sec_ireg  = []
    for i in range(n_frames):
        if valid_pleura[i]:
            for j in range(pleura_sections[i]):
                # Cojo los intervalos de la sección actual de la pleura
                ix1 = pleura_lim[0, i, j]
                ix2 = pleura_lim[1, i, j]
                w   = ix2 - ix1
                c   = (ix1 + ix2) / 2
                sec_center.append(c)
                sec_width.append(w)
                sec_index.append([i,j])
                # Aprovecho para calcular el nº de líneas B e irregularidad en cada intervalo
                sec_blin.append(np.sum(b_lines_val[ix1:ix2 + 1, i]))
                sec_ireg.append(np.sum(pleura_ireg[ix1:ix2 + 1, i]))

        # analizo el ancho de las líneas B para ver si son confluentes
        g, n, ix = busca_grupos(b_lines_val[:,i], 1, 0, 0)  # busco las zonas continuas válidas
        #print(n)
        if np.sum(n[1:] > 10):#todo: actualizo a 12 porque la red tiende a sobre estimar
            #Si alguna línea B tiene más de 10 líneas la marco como confluente
            b_lines_conf = 1

    sec_center = np.array(sec_center)
    sec_width = np.array(sec_width)
    sec_index = np.array(sec_index)
    sec_blin  = np.array(sec_blin)
    sec_ireg  = np.array(sec_ireg)

    # Ordeno los centros y guardo los índices
    ord_ix = np.argsort(sec_center)
    ord_c  = sec_center[ord_ix.astype(int)]
    bl_perc = []
    ir_perc = []

    # Busco grupos discontínuos
    g, n, ix = busca_grupos(ord_c, 20, 2, 0)  # busco las zonas continuas válidas


    n_sections_det = len(n)-1 # Número de regiones detectadas
    total_w = 0
    total_bl = 0
    total_ir = 0
    # if n_sections_det>1 and np.any(sec_blin):
    #     print('video con 2')
    for i in range(1,n_sections_det+1):
        # analizo cada sección
        w_sec  = sec_width[np.sort(ord_ix[g == i])] # Anchos de esta sección
        bl_sec = sec_blin[np.sort(ord_ix[g == i])]  # Líneas B de esta sección
        ir_sec = sec_ireg[np.sort(ord_ix[g == i])]  # Irregularidad de esta sección

        # Filtro de mediana para eliminar outilers
        w_sec  = moving_median(w_sec,1)
        bl_sec = moving_median(bl_sec,1)
        # ix_bl_max = np.argmax(bl_sec)
        # ix_ir_max = np.argmax(ir_sec)
        if PLEURA_INDEPENDIENT:
            # Calculo los porcentajes de cada sección #TODO: CREO QUE AQUI HAY UN FALLO; SE CALCULA PORCENTAJE CON EL VALOR MAXIMO de ancho
            #TODO en lugar de usar el indice de la seccion mas afectada
            bl_perc.append(np.max(bl_sec) / np.max(w_sec) * 100)
            ir_perc.append(np.max(ir_sec) / np.max(w_sec) * 100)
        else:

            total_w=total_w + np.max(w_sec)
            total_bl=total_bl + np.max(bl_sec)
            total_ir = total_ir + np.max(ir_sec)

    if not PLEURA_INDEPENDIENT and n_sections_det>0:  # Para es caso en que tratemos las pleuras como una sola
        bl_perc.append(total_bl / total_w * 100)
        ir_perc.append(total_ir / total_w * 100)





    if len(bl_perc) > 0:
        ireg_perc    = np.max(ir_perc)
        b_lines_perc = np.max(bl_perc)
        b_lines_max  = int(np.max(b_lines_n[0, :]))
        consol_sub_perc  = np.sum(np.max(consol_sub,1)) / np.sum(valid_pleura) * 100
        consol_perc = np.sum(np.max(consol, 1)) / np.sum(valid_pleura) * 100
        pleura_effusion_perc = np.sum(np.max(pleura_effusion_valid,1)) / np.sum(valid_pleura) * 100
    else:
        ireg_perc    = 0
        b_lines_perc = 0
        b_lines_max  = 0
        consol_sub_perc  = 0
        consol_perc = 0
        pleura_effusion_perc = 0

    b_lines_perc = b_lines_perc * 0.85 #AÑADO ESTO PARA LA VERSION 3
    # Reviso si son confluyentes en función del porcentaje
    if b_lines_conf:
        if b_lines_perc < 27.5:
            b_lines_conf = 0

    #b_lines_perc = b_lines_perc * 0.75 # Reduzco el porcentaje porque sobre-estima lo que ve el ojo todo: revisar, no sé si está bien.

    return a_lines_perc, ireg_perc, b_lines_max, b_lines_perc, pleura_effusion_perc, consol_sub_perc, consol_perc, b_lines_conf



def generate_normalized_frame(b_scans, b_scans_x, b_scans_y, pleura_ix, pleura_lim_valid, pleura_sections,
                              NORM_PRE_DISTANCE, NORM_POST_DISTANCE, mm2px, nlin, ns):
    """Generates a frame normalized to the position of the pleura."""
    # Genera un frame normalizado a la posición de la pleura

    ns_pre  = int(np.round(NORM_PRE_DISTANCE * mm2px))     # Número de muestras antes de la pleura
    ns_post = int(np.round(NORM_POST_DISTANCE * mm2px))    # Número de muestras después de la pleura

    frame_norm       = np.zeros([ns_pre + ns_post, nlin])                # Reservo memoria para la imagen
    frame_norm_valid = np.zeros([ns_pre + ns_post, nlin], dtype = 'bool')  # Reservo memoria para la imagen
    frame_norm_x     = np.zeros([ns_pre + ns_post, nlin])                # Reservo memoria para la imagen
    frame_norm_y     = np.zeros([ns_pre + ns_post, nlin])                # Reservo memoria para la imagen

    for k in range(pleura_sections):
        for i in range(pleura_lim_valid[0,k], pleura_lim_valid[1,k]):
            ixi = np.maximum(pleura_ix[i] - ns_pre, 0)        # indice a la muestra inicial
            ixf = np.minimum(pleura_ix[i] + ns_post, ns)      # indice a la muestra final
            ns_tot = ixf - ixi                                # número de muestras totales a copiar
            frame_norm[0:ns_tot, i]       = b_scans[ixi:ixf, i]   # asigno la amplitud
            frame_norm_valid[0:ns_tot, i] = True                  # asigno la validez
            frame_norm_x[0:ns_tot, i]     = b_scans_x[ixi:ixf, i] # asigno la amplitud
            frame_norm_y[0:ns_tot, i]     = b_scans_y[ixi:ixf, i] # asigno la amplitud

    return frame_norm, frame_norm_x, frame_norm_y, frame_norm_valid


def motion_detection(video_array,  meanlen, x1=0, x2=-1, z1=0, z2=-1):
    """Detects the movements throughout the adquisition"""
    # Numero de frames
    NIMG = np.shape(video_array)[2]

    # Parametros a la hora de localizar features (Se pueden optimizar) (Se buscan hasta 100 puntos en este caso)
    feature_params = dict(maxCorners=100, qualityLevel=0.3, minDistance=7, blockSize=7)

    # Parametros de lucas kanade optical flow
    lk_params = dict(winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    # Se analiza la primera frame para obtener puntos significativos a seguir
    old_gray = video_array[:, :, 0]

    # La Mascara (basada en las coordenadas introducidas) permite seleccionar la región donde buscar puntos (features)
    mask = np.zeros_like(old_gray)
    mask[z1:z2, x1:x2] = 255

    # Obtenemos los puntos
    p0 = cv2.goodFeaturesToTrack(old_gray, mask=mask, **feature_params)

    dxv = []
    dzv = []

    for i in range(1, NIMG):  # Empezamos en 1 porque el frame 0 lo tomamos de referencia

        # Seleccionamos frame a analizar
        frame_gray = video_array[:, :, i]

        # Calculo del flujo optico
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, frame_gray, p0, None, **lk_params)

        if st is not None:
            # Seleccionamos los puntos buenos (los que hemos podido seguir)
            good_old = p0[st == 1]
            good_new = p1[st == 1]
            [dx, dz] = np.mean((good_new - good_old),
                               axis=0)  # Calcula el desplazamiento medio de todos los puntos elegidos
            dxv.append([dx])  # Almacenar para analisis final
            dzv.append([dz])
        else:
            # Si no se encuentra correspondencia con el nuevo frame que permita seguir movimiento
            # Se vuelve a tomar esa frame como referencia y se buscan nuevos puntos a seguir
            old_gray = video_array[:, :, i]
            p0 = cv2.goodFeaturesToTrack(old_gray, mask=mask, **feature_params)
            continue

        # Actualizamos el frame y los puntos
        old_gray = frame_gray.copy()
        p0 = good_new.reshape(-1, 1, 2)

        # np.savetxt('motion.dat', dxv, delimiter=',',fmt='%f')
    # print("Motion Detection Completed")

    dxvf = (savgol_filter(np.squeeze(dxv), 5, 3)) * meanlen  # Filtro (opcional)

    return dxvf

# Determina los frames válidos analizando el movimiento por encima de la pleura con la función de la complutense.
def get_motion_frames(b_scans_dif, b_scans, frame_count, mm2px, fps, meanlen, SIMILARITY_MASK=None, VEL_THRESHOLD=None, SIMILARITY_FILTER=None,
                      SIMILARITY_MIN_VALID_TIME=None):  # Umbralizamos por velocidad. Función Flujo óptico.
    """Determines the valid frames by analyzing the movement above the pleura."""

    # Constantes por defecto
    if SIMILARITY_MASK.all == None:  SIMILARITY_MASK = np.array(
        [20, 60, 0, 20])  # 25#12      # Rango en mm en el que analizo el movimiento
    if VEL_THRESHOLD == None: VEL_THRESHOLD = 0.1  # Margen de variación que acepto en la función de similitud, en pixels/frame
    if SIMILARITY_FILTER == None: SIMILARITY_FILTER = 3  # Filtro de media movil para suavizar la función de similitud (2n+2)
    if SIMILARITY_MIN_VALID_TIME == None: SIMILARITY_MIN_VALID_TIME = 0.75  # Tiempo mínimo (en segundos) que tiene que durar un intervalo válido

    SIMILARITY_SAMPLE_RANGE = (SIMILARITY_MASK[2:4] * mm2px).astype('int')  # Conversión de mm a muestras
    SIMILARITY_MIN_VALID = int(SIMILARITY_MIN_VALID_TIME * fps)  # Conversión de segundos a frames

    frames_vel = np.zeros(b_scans.shape[2])  # Vector de similitud
    try:
        # Función de flujo óptico. Calculo la velocidad pixel/frame.
        frames_vel[1:] = np.abs(
            motion_detection(b_scans.astype('uint8'),  meanlen,
                             SIMILARITY_MASK[0], SIMILARITY_MASK[1],
                             SIMILARITY_SAMPLE_RANGE[0],
                             SIMILARITY_SAMPLE_RANGE[1]))
    except:
        print('Fallo al detectar movimiento entre frames')

    # Calculo frames válidos
    frames_vel = moving_average(frames_vel,
                                SIMILARITY_FILTER)  # filtro de media movil para suavizar la función de similitud
    valid_frames = frames_vel < VEL_THRESHOLD  # Frames válidos si se mueve poco la sonda.
    #valid_frames[0:5] = 0 # Pongo False en los primeros frames para evitar problemas mas adelante. TODO: Revisar esto. Por qué no falla cuando se invalidan los 5 primeros frames?. Palma en la función 'Cumulative Statistics'.


    # Busco intervalos válidos para estimar la pleura dentro de cada intervalo
    g, n, ix = busca_grupos(valid_frames, 1, 0, 0)

    if n.size == 1:  # No hay intervalo válido
        raise Exception('No se encontró un intervalo de video válido')
    else:
        valid_intervals = np.sum(
            n[1:] > SIMILARITY_MIN_VALID)  # nº de intervalos que cumplen con el criterio (quito el intervalo 0)

    if valid_intervals == 0:  # Si no hay ningún intervalo válido doy error
        raise Exception('No se encontró un intervalo de video válido')

    b_scans_dif_mean = np.zeros([b_scans_dif.shape[0], b_scans_dif.shape[1], valid_intervals])
    valid_intervals_ix = np.zeros([2, valid_intervals], dtype='int')  # Indices a inicio y final de cada intevalo válido

    frames_interval = -1 * np.ones(
        frame_count)  # Vector con el intervalo al que pertenece cada frame. -1 significa frame no válido

    # Recorro los grupos y calculo la imagen promedio de cada grupo
    current_interval = 0  # Indice al intervalo válido actual
    for j in range(1, n.size):
        if n[j] > SIMILARITY_MIN_VALID:  # si el intervalo es grande
            b_scans_dif_mean[:, :, current_interval] = np.mean(b_scans_dif[:, :, ix[0, j]:ix[1, j] + 1],
                                                               2)  # Promedio las imágenes diferenciales
            valid_intervals_ix[:, current_interval] = ix[:, j]  # Indices inicial y final de los intervalos válidos
            frames_interval[
            ix[0, j]:ix[1, j] + 1] = current_interval  # Guardo el intervalo al que pertenecen los frames
            current_interval = current_interval + 1
        else:  # el intervalo es muy pequeño
            valid_frames[ix[0, j]:ix[1, j] + 1] = 0  # Marco los frames como no válidos

    return valid_frames, valid_intervals, valid_intervals_ix, b_scans_dif_mean, frames_interval, frames_vel

def arcpx2mm(config, bottom_line, top_line):
    """Approximation of angular pixel to mm."""
    # Aproximación de pixel angular a mm

    center = int(np.round(config['nlin']/2))
    gap2center = -config['cy'] * config['px2mm']

    len_bot = (config['angles'][center + 1] - config['angles'][center]) * (bottom_line + gap2center)
    len_top = (config['angles'][center + 1] - config['angles'][center]) * (top_line + gap2center)


    mean_arc_length = (len_bot+len_top)/2

    return len_bot, len_top, mean_arc_length