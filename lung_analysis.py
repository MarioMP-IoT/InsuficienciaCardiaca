import numpy as np
import time
import cv2
import csv
import pandas as pd
import os
from    generic_functions import *
from image_functions    import *
from alines_functions import *
from pleura_functions import *
from blines_functions import *
from score_statistics import get_video_score

from skimage.transform import resize
from sklearn.cluster import KMeans
from scipy.cluster.vq import vq
import tensorflow as tf
from tensorflow.python.client import device_lib
import tensorflow.keras
from tensorflow.keras import backend as K

def load_models():
    # load model and make prediction
    # orientation_model_path =  ".\\models\\orientation_model.h5"
    # region_model_path =  ".\\models\\region_model.h5"
    # score_model_path = ".\\models\\score_model.h5"
    # pleura_sector_model_path='.\\pleura\\pleura_model.h5'
    # test_pleura_model_path='.\\pleura\\10+10_pleura_paralel.h5' #MODELO DE PRUEBA CON BSCAN
    # test_consol_model_path = '.\\consol\\consol_paralel_2.h5'  # MODELO DE PRUEBA CON BSCAN
    joined_model_path = '.\\models\\paperModel6-05_batch64NEW.h5'#paperModel6-05_batch64NEW.h5'#modelFitMindrayEncoder_N19+24_4e_32B.h5' #dataJoined_model_large_attention_key.h5'#rawModel6-05_batch64v1.h5'  # MODELO DE PRUEBA
    # orientation_model = tf.keras.models.load_model(orientation_model_path)
    # region_model = tf.keras.models.load_model(region_model_path)
    # pleura_sector_model = tf.keras.models.load_model(test_pleura_model_path)
    # consol_model = tf.keras.models.load_model(test_consol_model_path)
    joined_model=tf.keras.models.load_model(joined_model_path)

    #score_model = tf.keras.models.load_model(score_model_path)

    return  joined_model
# Evaluation metrics: dice coefficient
def dice_coef(y_true, y_pred, smooth = 1.):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)
def check_pleura(mask,config,bscan):
    PLEU_UMB_AMP =0.5#0.39#0.4  # Umbral para considerar una sección de pleura como válida (valor absuluto 0-1)


    # Constantes de procesamiento
    PLEU_MAX_SECTIONS = 3  # Número máximo de secciones de pleura que busco en cada imagen

    pleura_amp, pleura_ix, pleura_ix_nofilt, pleura_line_valid, pleura_lim_valid,\
        pleura_sections, pleura_amp_raw, pleura_ix_raw, pleura_ini_fit =detecta_pleura_frame_ai(bscan,mask,config,PLEU_UMB_AMP=PLEU_UMB_AMP, PLEU_MAX_SECTIONS=PLEU_MAX_SECTIONS)
    exist_pleura = np.any(pleura_ix)


    return exist_pleura, pleura_line_valid, pleura_sections, pleura_lim_valid, pleura_ix, pleura_amp, pleura_ini_fit
def check_consol(mask_consol, pleura_line_valid, blines):
    CONSOL_UMB_PRED=0.5

    mask_consol = np.where(mask_consol > CONSOL_UMB_PRED, mask_consol, 0)
    #para considerar consolidacion tiene que haber detectado pleura en esa linea y linea B

    consol_ini_pred=np.any(mask_consol, axis=0)
    if np.any(consol_ini_pred):
        consol_ini=np.where((consol_ini_pred * pleura_line_valid * blines),1,0).astype(bool)
    else:
        consol_ini=consol_ini_pred

    return consol_ini
def prepare_for_pleura_predict(input_image):
    """Convert image to proper format to be fed to segmentation model

    Parameters
    ----------
    input_image : array
        Image to make mask prediction of in either 'square' or 'sector' format.

    Returns
    -------
    prepared_image : array
        Processed image ready to be fed to predict()
    """

    # Resize (RES,RES)
    RES = 128
    resized_image = cv2.resize(input_image, (RES, RES*2))
    # Normalize to (-1,1) interval
    minimum = np.min(input_image)
    maximum = np.max(input_image)
    normalized_image =(resized_image - 0) / ((255- 0)/2)-1 #(resized_image - minimum) / ((maximum - minimum)/2)-1
    #normalized_image=resized_image/255
    # Expand dimensions to (1, RES, RES, 1)
    prepared_image = np.expand_dims(np.expand_dims(normalized_image, axis=0), axis=3)

    return prepared_image
def update_prediction(queue,queue_processed, control_flag):
    SIMILAR_THRESHOLD = 0.905  # 0.939 #valor entre 0 y 1 donde 1 es muy parecido y 0 nada
    SIMILAR_MEAN_THRESHOLD = 0.898  # 0.917  # valor entre 0 y 1 donde 1 es muy parecido y 0 nada
    COUNT_BLINES_MAX = 20  # Número máximo de líneas B que acepto contar en cada imagen
    BISENET = False

    # device_lib.list_local_devices()     ## this command list all the processing device GPU and CPU
    # Automatizamos la deteccion y uso de CPU y GPU
    device_name = [x.name for x in device_lib.list_local_devices() if x.device_type == 'GPU']
    if len(device_name) > 0 and device_name[0] == "/device:GPU:0":
        device_name = "/gpu:0"
        # print('GPU')
    else:
        print('CPU')
        device_name = "/cpu:0"

    joined_model = load_models()

    while True:
        if not queue.empty():
            [info2process, bscanParams] = queue.get()
            # info2process, bscanParams = real_time.getInfo2process()
            addzeros = bscanParams['addZeros']
            if addzeros:
                b_scan_prev = info2process['bscan']
                Nzeros = bscanParams['N_Zeros']
                # Usar np.pad para añadir ceros en el eje de las muestras (el primer eje)
                b_scan = np.pad(b_scan_prev, ((0, Nzeros), (0, 0)), mode='constant', constant_values=0)
            else:
                b_scan = info2process['bscan']
            maskForm = bscanParams['form']

            nlin = bscanParams['nlin']
            nr = b_scan.shape[0]#bscanParams['nr']
            if control_flag.value and not b_scan == []:

                # TESTEAMOS CON MODELOS IA
                prepared_image = prepare_for_pleura_predict(np.float32(b_scan))
                with tf.device(device_name):
                    prediction = joined_model.predict_on_batch(prepared_image)

                pred_pleura = prediction[0][:, :, 0] > 0.5

                pred_consol = prediction[0][:, :, 1] > 0.5
                pred_bline = prediction[0][:, :, 2] > 0.5
                pred_aline = prediction[0][:, :, 3] > 0.5
                # pred_consol = np.zeros_like(pred_pleura)
                # pred_bline = np.zeros_like(pred_pleura)
                # pred_aline = np.zeros_like(pred_pleura)
                # TODO MIRAR SI A QUI CONVIENE QUITAR LOS CEROS; SOLO ES PARA PINTAR
                # if addzeros:
                #     nr=b_scan.shape[0]-Nzeros
                # else:
                #     nr=b_scan.shape[0]
                pleura_mask_predicted = cv2.resize(np.float32(pred_pleura), (b_scan.shape[1], b_scan.shape[0])) > 0
                consol_mask_predicted = cv2.resize(np.float32(pred_consol), (b_scan.shape[1],b_scan.shape[0])) > 0
                bline_mask_predicted = cv2.resize(np.float32(pred_bline), (b_scan.shape[1], b_scan.shape[0])) > 0
                aline_mask_predicted = cv2.resize(np.float32(pred_aline), (b_scan.shape[1], b_scan.shape[0])) > 0
                #Aqui extraigo los ceros añadidos
                # if addzeros:
                #     nr=b_scan.shape[0]-Nzeros
                # else:
                #     nr=b_scan.shape[0]
                #pleura_mask_predicted

                if queue_processed.empty():
                    queue_processed.put(
                        [pleura_mask_predicted, consol_mask_predicted, bline_mask_predicted, aline_mask_predicted])
                    # mp_paint_flag.value=1
                    # trigger the paint event

                # prediction_dict={'pleura':pleura_mask_predicted, 'consol': consol_mask_predicted, 'bline': bline_mask_predicted}
                #
                # real_time.setInfo(True,b_scan,prediction_dict)
            else:
                # prediction_dict={'pleura':[], 'consol': [], 'bline': []}
                # real_time.setInfo(False, [], prediction_dict)

                time.sleep(0.1)


def processVideoAI(mainWin):


    # Automatizamos la deteccion y uso de CPU y GPU
    device_name = [x.name for x in device_lib.list_local_devices() if x.device_type == 'GPU']
    if len(device_name) > 0 and device_name[0] == "/device:GPU:0":
        device_name = "/gpu:0"
        # print('GPU')
    else:
        print('CPU')
        device_name = "/cpu:0"

    joined_model = load_models()
    #CHECKING IF ZEROS NEEDED AND MODIFYING BSCANS
    if mainWin.check_zeros.isChecked():

        b_scans_prev = mainWin.total_bscans
        Nzeros=mainWin.spin_zeros.value()
        # Usar np.pad para añadir ceros en el eje de las muestras (el primer eje)
        b_scans = np.pad(b_scans_prev, ((0, Nzeros), (0, 0), (0, 0)), mode='constant', constant_values=0)


    else:
        b_scans = mainWin.total_bscans
    file_path=mainWin.video_path
    filename=file_path.split("/")[-1].split('.')[0]
    path = r'C:\Users\Mario\Desktop\DEVELOPMENT\TRENTO\Dataset2'  # os.path.join(base_dir)
    output_base_path = r'C:\Users\Mario\Desktop\DEVELOPMENT\TRENTO\Output'

    # Construir la ruta de salida basada en la estructura de directorios de `path`
    # Obtener la ruta relativa a partir de `path`
    relative_path = os.path.relpath(file_path, path)
    # Eliminar el nombre del archivo del path para obtener solo el directorio
    relative_dir = os.path.dirname(relative_path)

    # Construir el directorio de salida correspondiente en `output_base_path`
    output_dir = os.path.join(output_base_path, relative_dir)
    os.makedirs(output_dir, exist_ok=True)  # Crear directorio si no existe

    #outputpath=mainWin.outputpath

    bscanParams=mainWin.bscanParams

    nlin = bscanParams['nlin']
    nr = b_scans.shape[0]#bscanParams['nr']

    px2mm = bscanParams['px2mm']
    mm2px = 1 / px2mm
    fps = bscanParams['FPS']
    frame_count = bscanParams['nimg']  # leo el número de frames
    nx = bscanParams['frame_nx']
    ny = bscanParams['frame_ny']

    b_scans_dif = b_scans.copy();
    # ***************** todo: chapuza ... hacer bien
    b_scans_dif[:, :, 1:] = np.abs(b_scans_dif[:, :, 1:] - b_scans_dif[:, :, 0:-1])
    b_scans_dif[:, :, 0] = b_scans_dif[:, :, 0] * 0
    b_scans_val = np.ones([nr, nlin], dtype='bool')

    # Declaramos vectores vacios
    lines = np.arange(nlin)  # Vector para usar de índice de líneas

    # En los estudios longitudinales analizo hasta dos espacios intercostales
    PLEU_MAX_SECTIONS = 3  # 2  # Número máximo de secciones de pleura que busco en cada imagen

    # Analizo cada uno de los intervalos válidos
    valid_pleura = np.zeros(frame_count, 'bool')  # Bandera que indica si se detectó la pleura en ese frame
    pleura_sections = np.zeros(frame_count,
                               dtype='int')  # Número de secciones de pleura válidos en cada frame

    # Variables relacionadas con la pleura
    pleura_amp = np.zeros([nlin, frame_count])  # Amplitud de la pleura
    pleura_amp_raw = np.zeros([nlin, frame_count])  # Amplitud de la pleura imagen raw
    pleura_ix = np.zeros([nlin, frame_count], dtype='int')  # Indice a la pleura
    pleura_ix_raw = np.zeros([nlin, frame_count], dtype='int')  # Indice a la pleura raw
    pleura_ix_nofilt = np.zeros([nlin, frame_count],
                                dtype='int')  # Indice a la pleura sin filtro de media móvil
    pleura_line_valid = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de línea válida
    pleura_lim_valid = np.zeros([2, frame_count, PLEU_MAX_SECTIONS],
                                dtype='int')  # Líneas extremas de los intervalos válidos de la pleura
    # pleura_ini = np.zeros([nlin, valid_intervals],dtype='int')  # Estimación inicial de la pleura (índice a la muestra del A-Scan, datos crudos)
    pleura_ini_fit = np.zeros([nlin, frame_count],
                              dtype='int')  # Estimación inicial de la pleura (índice a la muestra del A-Scan, después del ajuste)
    # pleura_ini_x = np.zeros([nlin, valid_intervals], dtype='int')  # Estimación inicial de la pleura (coordenada x)
    # pleura_ini_y = np.zeros([nlin, valid_intervals], dtype='int')  # Estimación inicial de la pleura (coordenada y)
    # pleura_ini_val = np.zeros([nlin, valid_intervals], dtype='bool')  # Estimación inicial de la pleura (línea válida)
    pleura_ireg = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de irregularidad pleural por línea
    pleura_ireg_out = np.zeros([nlin, frame_count],
                               dtype='bool')  # Bandera de irregularidad pleural por línea (después de filtrado, eliminación de outliers, etc)
    pleura_ireg_perc = np.zeros(
        frame_count)  # Porcentaje de la pleura afectado por irregularidad pleural (acumulado)
    pleura_effusion = np.zeros([nlin, frame_count])  # Muestras de distancia entre pleuras
    pleura_pks = np.zeros([nlin, frame_count])  # Muestras que definen la primera pleura
    pleura_thresh = np.zeros([nlin, frame_count])  # Numero de muestras por debajo del umbral de detección
    pleura_effusion_valid = np.zeros([nlin, frame_count],
                                     dtype='bool')  # Bandera de línea con derrame pleural
    pleura_effusion_perc = np.zeros(frame_count)  # Procentaje de frames con derrame pleural
    pleura_effusion_motion = np.zeros([4,
                                       frame_count])  # Movimiento pleural por derrame. Reserva espacio para 4 pleuras, pq a priori no puede saberse cuantas vamos a necesitar.
    pleura_locs = np.zeros([nlin, frame_count])

    # Variables relacionadas con las líneas B
    b_lines = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de línea B detectada
    b_lines_out = np.zeros([nlin, frame_count],
                           dtype='bool')  # Bandera de línea B (después de filtrado, eliminación de outliers, etc)
    COUNT_BLINES_MAX = 20  # Número máximo de líneas B que acepto contar en cada imagen
    b_lines_n = np.zeros([COUNT_BLINES_MAX + 1, frame_count],
                         dtype='int')  # Índice a las líneas B contabilizadas. El primer elemento es el número de líneas B detectadas
    b_lines_max = np.zeros(frame_count,
                           dtype='int')  # Número máximo de líneas B simultáneas detectadas (acumulado)
    b_lines_perc = np.zeros(frame_count)  # Porcentaje de la pleura afectado de líneas B (acumulado)
    b_lines_conf = np.zeros(frame_count, dtype='bool')  # Líneas B confluentes

    # Variables relacionadas con las líneas A
    a_lines_ix = np.zeros([nlin, frame_count], dtype='int')  # Índice a la posición de la línea A
    a_lines_ix_out = np.zeros([nlin, frame_count],
                              dtype='int')  # Índice a la posición de la línea A (después de filtrado, eliminación de outliers, etc)
    a_lines = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de línea A detectada
    a_lines_out = np.zeros([nlin, frame_count],
                           dtype='bool')  # Bandera de línea A final (después de filtrado, eliminación de outliers, etc)
    a_lines_perc = np.zeros(frame_count)  # porcentaje de frames con líneas A (acumulado)

    # Variables relacionadas con las consolidaciones
    consol_sub = np.zeros([nlin, frame_count], dtype='bool')  # Consolidación sub-pleural
    consol = np.zeros([nlin, frame_count], dtype='bool')  # Consolidación
    consol_sub_perc = np.zeros(frame_count)  # Porcentaje de frames con consolidación subpleural
    consol_perc = np.zeros(frame_count)  # Porcentaje de frames con consolidación
    consol_stats = np.zeros([2, frame_count])

    # Variables relacionadas con el C-SCAN
    c_scan = np.zeros([nlin, frame_count])  # Imagen C-Scan en polares
    c_scan_x = np.zeros([nx, frame_count])  # Imagen C-Scan en coordenadas rectangulares


    VEL_THRESHOLD = 0.2

    MASK = np.array([20, 60, 0, 20])

    lbot, ltop, meanlen = arcpx2mm(bscanParams, MASK[2], MASK[3])

    valid_frames, valid_intervals, valid_intervals_ix, \
    b_scans_dif_mean, frames_interval, frames_vel = get_motion_frames(b_scans_dif, b_scans, frame_count,
                                                                      mm2px, fps,
                                                                      meanlen, SIMILARITY_MASK=MASK,
                                                                      VEL_THRESHOLD=VEL_THRESHOLD)

    for ix in range(frame_count):
        if ix<b_scans.shape[2]: #no se por que da probemas en algunos videos de frame count es mayor que shape 2
            # TESTEAMOS CON MODELOS IA
            prepared_image = prepare_for_pleura_predict(np.float32(b_scans[:, :, ix]))
            if valid_frames[ix]:
                with tf.device(device_name):
                    prediction = joined_model.predict_on_batch(prepared_image)

                # Pleura
                pred_pleura = prediction[0][:, :, 0]
                pred_pleura_mask = cv2.resize(pred_pleura,
                                              (b_scans[:, :, ix].shape[1], b_scans[:, :, ix].shape[0]))

                exist_pleura, pleura_line_valid[:, ix], pleura_sections[ix], pleura_lim_valid[:, ix], pleura_ix[:,ix], pleura_amp[:,ix], pleura_ini_fit[:,ix] = check_pleura(
                    pred_pleura_mask, bscanParams, b_scans[:, :, ix])
                if exist_pleura:
                    valid_pleura[ix] = 1
                    # DETECCION DE IRREGULARIZAD DE PLEURA
                    pleura_ireg[:, ix] = detect_irregularity_frame(b_scans[:, :, ix], pleura_amp[:, ix],
                                                                   pleura_ix[:, ix],
                                                                   pleura_lim_valid[:, ix],
                                                                   pleura_sections[ix], mm2px, nlin)
                    # lineas B
                    BLINES_R0 = 25  # Rango inicial después de la pleura a partir del cual aplico la regresión lineal
                    BLINES_UMB_K = 0  # 0.72#0.75  # 0.8      # Umbral relativo a la media de la imagen
                    BLINES_SLOPE = -0.1  # -0.02  # Pendiente mínima para considerar línea B
                    BLINES_SLOPE_1 = -0.9
                    BLINES_SLOPE_2 = -0.05
                    BLINES_ASCAN_LENGTH = 1.45  # 1.15 #1.5  # Profundidad mínima de la imagen con respecto a la pleura
                    BLINES_STD = 130  # Desviación estándar máxima para considerar que es línea B
                    BLINES_N_UMB = 40000  # 75#400#450#30 # Número de muestras por debajo del umbral que tolero para ser línea B
                    BLINE_WIDTH_MIN = 3  # Anchura mínima de una línea B (mm)
                    try:

                        mask_blines = prediction[0][:, :, 2]
                        mask_blines = cv2.resize(mask_blines,(b_scans[:, :, ix].shape[1], b_scans[:, :, ix].shape[0]))
                        b_lines[:, ix] = check_blines_ai(b_scans[:, :, ix], mask_blines,
                                                         pleura_line_valid[:, ix],pleura_ix[:, ix], pleura_sections[ix], pleura_lim_valid[:, ix], pleura_amp[:,ix],
                                                         BLINE_MORPH_FILTER=2)

                    except Exception as e:
                        print('No se pudieron buscar líneas B en el frame')
                        print(e)

                        pass

                    # b_lines[:, ix] = detect_blines_v2(b_scans[:, :, ix],
                    #                                   b_scans[:, :, ix - 2:ix + 3],
                    #                                   b_scans_val, pleura_ix[:, ix],
                    #                                   pleura_line_valid[:, ix],
                    #                                   pleura_amp[:, ix],
                    #                                   pleura_lim_valid[:, ix],
                    #                                   pleura_sections[ix],
                    #                                   pleura_ireg[:, ix], mm2px, ix_frame=ix,
                    #                                   BLINES_R0=BLINES_R0, BLINES_UMB_K=BLINES_UMB_K,
                    #                                   BLINES_SLOPE=BLINES_SLOPE,
                    #                                   BLINES_ASCAN_LENGTH=BLINES_ASCAN_LENGTH,
                    #                                   BLINES_STD=BLINES_STD,
                    #                                   BLINES_N_UMB=BLINES_N_UMB,
                    #                                   BLINE_WIDTH_MIN=BLINE_WIDTH_MIN,
                    #                                   BLINES_SLOPE_1=BLINES_SLOPE_1,
                    #                                   BLINES_SLOPE_2=BLINES_SLOPE_2)

                    # DETECCIÓN DE LÍNEAS A
                    ALINE_Y_TOL = 6  # 6#4.5    # Tamaño de la ventana de búsqueda de las líneas en mm (pleura_ix * ALINE_FACT +- ALINE_TOL)
                    ALINE_FACT = 1.5  #1# 1.25 # Distancia a la que busco la línea A con respecto a la pleura
                    ALINE_Q1 = 12  # 5  # 12  # 8:nigun falso positivo en Blines  5:ningún falso negativo en Alines
                    ALINES_GROUP_TOL = 2.5  # 1.5   # Tolerancia de la posición del pico en Y para definir una línea A continua
                    ALINE_PEAK_WIDTH_MAX = 4  # Mitad del ancho del pico máximo para considerarlo A-line (mm)
                    ALINE_PEAK_WIDTH_MIN = 0.25

                    mask_alines = prediction[0][:, :, 3]
                    mask_alines = cv2.resize(mask_alines, (b_scans[:, :, ix].shape[1], b_scans[:, :, ix].shape[0]))
                    a_lines_ix[:, ix], a_lines[:, ix] = check_alines_ai(b_scans[:, :, ix], mask_alines,
                                                                        pleura_line_valid[:, ix], pleura_ix[:, ix],
                                                                        ALINE_MORPH_FILTER=2,
                                                                        ALINES_GROUP_TOL=ALINES_GROUP_TOL,
                                                                        ALINE_FACT=ALINE_FACT)


                    # GENERACIÓN DE IMAGEN C-SCAN
                    CSCAN_INI = 25  # 15  # Rango inicial del C-Scan desde la pleura
                    CSCAN_FIN = 45  # 30  # Rango final del C-Scan desde la pleura

                    #TODO: PARA ESTE CASO NO CALCULO CSCAN
                    # c_scan[:, ix], c_scan_x[:, ix] = get_cscan(b_scans[:, :, ix], b_scans_val, b_scans_x,
                    #                                            nx, pleura_ix[:, ix],
                    #                                            pleura_lim_valid[:, ix, :],
                    #                                            pleura_sections[ix], mm2px,
                    #                                            CSCAN_INI=CSCAN_INI, CSCAN_FIN=CSCAN_FIN)

                    # FILTRADO B LINES  EN FUNCION DE  A LINES
                    b_lines_out[:, ix] = eliminate_false_blines_ai(b_lines[:, ix], a_lines[:, ix], nlin)

                    # Elimino las líneas B de muy pocas líneas TODO: aqui igual habria que aplicar busca gruposporque no se tiene en cuenta cada linea
                    if np.sum(b_lines[:, ix]) < BLINE_WIDTH_MIN:
                        b_lines_out[:, ix] = 0
                    # # todo: prueba para reducir las líneas B y no sobre-estimar el ancho
                    # if np.sum(b_lines_out[:, ix]) > 0:
                    #     b_lines_out[:, ix] = np.bitwise_and(b_lines_out[:, ix],
                    #                                         c_scan[:, ix] > np.max(c_scan[b_lines_out[:, ix]]) * 0.6)

                    # Las líneas B por definición implican irregularidad pleural
                    pleura_ireg_out[:, ix] = pleura_ireg[:, ix] | b_lines_out[:, ix]

                    #b_lines_n[:, ix] = count_b_lines(c_scan[:, ix], b_lines_out[:, ix], COUNT_BLINES_MAX=COUNT_BLINES_MAX)

                    # CONSOLIDACIONES EN AI
                    pred_consol = prediction[0][:, :, 1] > 0.5
                    mask_consol = cv2.resize(np.float32(pred_consol),
                                             (b_scans[:, :, ix].shape[1], b_scans[:, :, ix].shape[0]))

                    consol[:, ix] = check_consol(mask_consol, pleura_ix[:, ix], b_lines_out[:, ix])
                    a_lines_ix_out[:, ix] = a_lines_ix[:, ix]
                    a_lines_out[:, ix] = a_lines[:, ix]

                    # compruebo que sea minimo 2 frames consecutivos si no elimino#TODO ESTO NO ES CORRECTO, ME CARGO SIEMPRE LA ULTIMA LINEA DE CONSOLIDACION
                    if ix > 2 and np.any(consol[:, ix - 1]) and not np.any(consol[:, ix]):
                        consol[:, ix - 1] = np.zeros(nlin)
                        print('>>>>> Elimino falsa consolidación 1 frame <<<<<<')

                    # TODO HAY COSAs QUE NO USO PERO POR RAPIDEZ NO MODIFICO
                    a_lines_perc[ix - 1:ix + 1], pleura_ireg_perc[ix - 1:ix + 1], b_lines_max[ix - 1:ix + 1], \
                    b_lines_perc[ix - 1:ix + 1], pleura_effusion_perc[ix - 1:ix + 1], consol_sub_perc[ix - 1:ix + 1], \
                    consol_perc[ix - 1:ix + 1], b_lines_conf[ix - 1:ix + 1] = \
                        calculate_cumulative_statistics_v2(a_lines_out[:, 0:ix], valid_pleura[0:ix],
                                                           pleura_sections[0:ix], pleura_lim_valid[:, 0:ix, :],
                                                           pleura_ireg_out[:, 0:ix],
                                                           pleura_line_valid[:, 0:ix], b_lines_n[:, 0:ix],
                                                           b_lines_out[:, 0:ix], pleura_effusion_valid[:, 0:ix],
                                                           consol_sub[:, 0:ix], consol[:, 0:ix],
                                                           PLEU_MAX_SECTIONS, PLEURA_INDEPENDIENT=True)

                    # Asigno al último valor del vector de estadísticas el valor actual. Con esto me aseguro que la última
                    # posición de los vectores tiene el valor actualizado
                    a_lines_perc[-1] = a_lines_perc[ix]
                    pleura_ireg_perc[-1] = pleura_ireg_perc[ix]
                    b_lines_max[-1] = b_lines_max[ix]
                    b_lines_perc[-1] = b_lines_perc[ix]

    # ************** Si la consolidación se ven en un sólo frame consecutivo, la elimino *****************


    # nframe_consol = np.sum(np.sum(consol, 0) > 0)
    # if nframe_consol < 2:
    #     consol = consol * False
    #     consol_perc = consol_perc * 0


    pleura_motion_valid = np.zeros([5], dtype='bool') #ESTO NO LO USO PERO ES PARA AHORRAR TIEMPO Y NO MODIFICAR FUNCIONES ES PARA DERRAME



    # Creo csv con estadisticas
    create_csv(file_path, frame_count - 1, a_lines_perc, b_lines_perc, b_lines_conf,
                                 pleura_effusion_perc, consol_sub_perc, consol_perc, pleura_motion_valid,
                                 path=None)
    create_csv_score_frameLevel(output_dir, filename, a_lines_out, b_lines_out, consol, valid_pleura, pleura_sections,
                                pleura_lim_valid)

def create_csv(output_path,filename, last_frame, a_lines_perc, b_lines_perc, b_lines_conf, pleura_effusion_perc, consol_sub_perc, consol_perc, pleura_motion_valid, path=None):
    """
    This function is able to crate a csv with adquisition results in order to create a database for later studies.
    """
    if path==None:
        path='.\\process_output'

    # path= r"C:\Users\Mario\Desktop\ULTRACOVproject\ULTRACOV\process_output"

    # path = r'C:\Users\jorge\PycharmProjects\ultracov\process_output'

    filename=filename[0:-4] #TODO COMENTO ESTO PARA EJECUTAR BATCH

    titles=['alines', 'blines',	'confluent -',	'confluent +',	'effusion',	'consolidation -',	'consolidation +']
    statistics=np.zeros(len(titles), dtype=int)
    # results = np.zeros(len(titles)+2, dtype=int)
    results=[0,0,0,0,0,0,0,0,0] #trabajo con lista porque numpy da problema en mysql

    #Lineas A
    if a_lines_perc[last_frame]>0:
        statistics[0]=1
        results[0] = 1
    # Lineas B Isolated
    if b_lines_perc[last_frame]>0 and not b_lines_conf.any():
        statistics[1] = 1
        results[1] = 1
    # Lineas B confluente - (> 50%)
    if b_lines_perc[last_frame]>0 and b_lines_perc[last_frame]<50 and b_lines_conf.any():
        statistics[2] = 1
        results[2] = 1
    # Lineas B confluente + (< 50%)
    if b_lines_perc[last_frame]>=50  and b_lines_conf.any():
        statistics[3] = 1
        results[3] = 1
    # # Pleura effusion
    # if pleura_effusion_perc[last_frame]>0:
    #     statistics[4] = 1

    # Pleura motion effusion test
    if pleura_motion_valid.any() > 0:
        statistics[4] = 1
        results[4] = 1
    # Consolidacion subpleural (cons -)
    if consol_sub_perc[last_frame]>0:
        statistics[5] = 1
        results[5] = 1
    # Consolidacion
    if consol_perc[last_frame]>0:
        statistics[6] = 1
        results[6] = 1

    # Añado campos de simplificacion blin y consol TODO podria simplificarse si se añaden estas columnas en la creación del csv auto individual
    if int(statistics[1]) or int(statistics[2]) or int(statistics[3]):
        # blin = 1
        results[7] = 1
    if int(statistics[5]) or int(statistics[6]):
        # consol = 1
        results[8] = 1



    res=[titles,statistics]

    print(output_path+'\\'+filename + '_auto.csv')
    with open(output_path+'\\'+filename+'_auto.csv', "w", newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerows(res)
    return tuple(results)


def create_csv_score_frameLevel(output_path,file_name, a_lines_out, b_lines_out, consol,  valid_pleura,pleura_sections, pleura_lim_valid):
    titles = ['Frame', 'Score']
    n_frames=a_lines_out.shape[1]
    n_valid=np.sum(valid_pleura>0)
    results = np.zeros((n_valid,2), dtype=int)
    i_val=0
    for ix in range(n_frames):
        if valid_pleura[ix]:


            score_frame= calculate_score_frame(ix,a_lines_out[:,ix], b_lines_out[:,ix], consol[:,ix],  valid_pleura[ix],pleura_sections[ix], pleura_lim_valid[:,ix,:], PLEURA_INDEPENDIENT=False)
            results[i_val,:]=score_frame
            i_val+=1
    # Convertimos resultados a un DataFrame de pandas, usando titles como columnas
    df = pd.DataFrame(results, columns=titles)
    #df['Score'] = df['Score'].astype(str)
    #df = df.astype(str)
    # Guardar el DataFrame en un archivo CSV
    df.to_csv(output_path+'\\'+file_name[8:] + '.csv', sep=',',index=False)

    # res = [titles, results]
    # print(output_path+file_name+'\\' + '_scores.csv')
    # with open(output_path+'\\'+file_name[7:] + '.csv', "w", newline='') as f:
    #     writer = csv.writer(f, delimiter=';')
    #     writer.writerows(res)

def calculate_score_frame(index,a_lines, b_lines, consol,valid_pleura,pleura_sections, pleura_lim, PLEURA_INDEPENDIENT=False):
    al=0
    bl=0
    bl_conf_minus=0
    bl_conf_plus=0
    cnsl=0

    # Armo un vector de centros válidos y guardo los indices a frame y sección
    b_lines_conf = 0
    sec_center = []
    sec_width = []
    sec_index = []
    sec_blin = []
    #sec_ireg = []

    if valid_pleura:

        if np.any(a_lines):
            al=1
        if np.any(consol):
            cnsl = 1



        if np.any(b_lines):
            for j in range(pleura_sections):
                # Cojo los intervalos de la sección actual de la pleura
                ix1 = pleura_lim[0, j]
                ix2 = pleura_lim[1, j]
                w = ix2 - ix1
                c = (ix1 + ix2) / 2
                sec_center.append(c)
                sec_width.append(w)
                sec_index.append([j])
                # Aprovecho para calcular el nº de líneas B e irregularidad en cada intervalo
                sec_blin.append(np.sum(b_lines[ix1:ix2 + 1]))
                #sec_ireg.append(np.sum(pleura_ireg[ix1:ix2 + 1]))

            # analizo el ancho de las líneas B para ver si son confluentes
            g, n, ix = busca_grupos(b_lines, 1, 0, 0)  # busco las zonas continuas válidas
            if np.sum(n[1:] > 14):  #10 todo: actualizo a 12 porque la red tiende a sobre estimar
                # Si alguna línea B tiene más de 10 líneas la marco como confluente
                b_lines_conf = 1

            sec_center = np.array(sec_center)
            sec_width = np.array(sec_width)
            sec_index = np.array(sec_index)
            sec_blin = np.array(sec_blin)
            #sec_ireg = np.array(sec_ireg)

            # Ordeno los centros y guardo los índices
            ord_ix = np.argsort(sec_center)
            ord_c = sec_center[ord_ix.astype(int)]

            #g, n, ix = busca_grupos(ord_c, 20, 2, 0)  # busco las zonas continuas válidas TODO COMENTO ESTO PORQUE NO TIENE SENTIDO CUANDO TRABAJAMOS CON UN FRAME

            bl_perc = []
            ir_perc = []
            n_sections_det = len(ord_ix)  # Número de regiones detectadas
            #***********_________************
            #TENER EN CUENTA QUE ESTE ALGORITMO ESTUDIA CADA PLEURA POR SEPARADO, SE DEBE ADAPTAR SI SE TRATA COMO UNA UNICA PLEURA
            total_w = 0
            total_bl = 0
            for i in range(n_sections_det):
                # analizo cada sección
                w_sec = sec_width[ord_ix[i]]  # Anchos de esta sección
                bl_sec = sec_blin[ord_ix[i]]  # Líneas B de esta sección
                #ir_sec = sec_ireg[np.sort(ord_ix[g == i])]  # Irregularidad de esta sección

                # Filtro de mediana para eliminar outilers #TODO COMENTO ESTO PORQUE NO TIENE SENTIDO CUANDO SE TRABAJA CON UN FRAME
                # w_sec = moving_median(w_sec, 1)
                # bl_sec = moving_median(bl_sec, 1)
                if PLEURA_INDEPENDIENT:
                    # Calculo los porcentajes de cada sección
                    bl_perc.append(np.max(bl_sec) / np.max(w_sec) * 100)
                else:
                    total_w=total_w+w_sec
                    total_bl = total_bl + bl_sec
                #ir_perc.append(np.max(ir_sec) / np.max(w_sec) * 100)

            if not PLEURA_INDEPENDIENT and n_sections_det>0: #Para es caso en que tratemos las pleuras como una sola
                bl_perc.append(total_bl / total_w * 100)

            if len(bl_perc) > 0:
                #ireg_perc = np.max(ir_perc)
                b_lines_perc = np.max(bl_perc)
            else:
                #ireg_perc    = 0
                b_lines_perc = 0

            b_lines_perc = b_lines_perc * 0.75 #AÑADO ESTO PARA LA VESION 3
            # I check if confluyent based on the perfectage afected
            if b_lines_conf:
                if b_lines_perc < 27.5:
                    b_lines_conf = 0

            #USO MISMO CRITERIO CON EL QUE SE HA APRENDIDO LA RED
            #b_lines_perc = b_lines_perc * 0.75  # Reduzco el porcentaje porque sobre-estima lo que ve el ojo

            if b_lines_perc>0:
                if b_lines_conf==0:
                    bl=1
                elif b_lines_perc<=50 and b_lines_conf:
                    bl_conf_minus=1
                elif b_lines_perc>50 and b_lines_conf:
                    bl_conf_plus=1


    #Now I compute the score
    # Estructura de data row -> 'alines', 'blines', 'confluent -', 'confluent +', 'effusion', 'consolidation -', 'consolidation +'

        score= get_video_score([al,bl,bl_conf_minus,bl_conf_plus, 0,0,cnsl])

        res=[index, score]

    return np.array(res)


