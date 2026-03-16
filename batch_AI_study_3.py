# """
# batch_AI_study.py
# Description: Script que permite el pocesamiento masivo de los datos adquiridos
# Created on 21-06-23
# Author: Mario Muñoz
# """

"""
.. note:: File only used for development ends

It contains functions needed for a massive AI procesing of adquisitions. It is used to generate reports of study results.
"""
import importlib
import os
import numpy as np
import csv
import glob
import pandas as pd
import traceback
from datetime import date

import jinja2
from xhtml2pdf import pisa


from image_functions    import *
from pleura_functions   import *
from blines_functions   import *
from alines_functions   import *

#from mysql_functions import check_database_connection, create_general_data, insert_update_database
from lung_analysis import *

PRINT_VIDEO=0
PRINT_ONLY_RAW=0 #Bandera que permite la generacion de videos sin el procesado pintado
SAVE_VIDEO=0 #para guardar video imprescindible pintar video
SAVE_CSCAN=0

#REPORT VARIABLE
FILE_SUMMARY=1 #Bandera para generar o no la tabla resumen por archivo

MYSQL_FUNCTION=0 #Crea reportes usando mysql o csv
NEW_PROCESS=1 #Permite la ejecucion o no de la funcion batch process. da la posibilidad de ahorrar tiempo si ya tengo generados los datos a comparar
USE_JOINED=1

from tensorflow.keras import backend as K
@tf.keras.utils.register_keras_serializable(name='Dice coef')
def dice_coef(y_true, y_pred, smooth = 1.):
    y_true_f = K.flatten(y_true)
    y_pred_f = K.flatten(y_pred)
    intersection = K.sum(y_true_f * y_pred_f)
    return (2. * intersection + smooth) / (K.sum(y_true_f) + K.sum(y_pred_f) + smooth)
def create_csv_score_frameLevel(output_path,file_name, a_lines_out, b_lines_out, consol,  valid_pleura,pleura_sections, pleura_lim_valid):
    titles = ['Frame', 'Score']
    n_frames=a_lines_out.shape[1]
    n_valid=np.sum(valid_pleura>0)
    results = np.zeros((n_valid,2), dtype=int)
    i_val=0
    for ix in range(n_frames):
        if valid_pleura[ix]:


            score_frame= calculate_score_frame(ix,a_lines_out[:,ix], b_lines_out[:,ix], consol[:,ix],  valid_pleura[ix],pleura_sections[ix], pleura_lim_valid[:,ix,:], PLEURA_INDEPENDIENT=True)
            results[i_val,:]=score_frame
            i_val+=1
    # Convertimos resultados a un DataFrame de pandas, usando titles como columnas
    df = pd.DataFrame(results, columns=titles)
    #df['Score'] = df['Score'].astype(str)
    #df = df.astype(str)
    # Guardar el DataFrame en un archivo CSV
    df.to_csv(output_path+'\\'+file_name[:-4] + '.csv', sep=',',index=False)


from generic_functions import busca_grupos

def calculate_score_frame(index,a_lines, b_lines, consol,valid_pleura,pleura_sections, pleura_lim, PLEURA_INDEPENDIENT=True):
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
            if np.sum(n[1:] > 9):  #10 todo: actualizo a 12 porque la red tiende a sobre estimar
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

            #b_lines_perc = b_lines_perc * 0.75 #AÑADO ESTO PARA LA VESION 3
            # I check if confluyent based on the perfectage afected
            if b_lines_conf:
                if b_lines_perc < 25:
                    b_lines_conf = 0

            #USO MISMO CRITERIO CON EL QUE SE HA APRENDIDO LA RED
            b_lines_perc = b_lines_perc * 0.85 # Reduzco el porcentaje porque sobre-estima lo que ve el ojo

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


# def batch_process_AI(SAVE_VIDEO, PRINT_VIDEO, SAVE_CSCAN,PRINT_ONLY_RAW, outputpath,NEW_LABELS=0, software_version = None, run_id=None, mydb=None, exam=-1):
#     """Main function of massive processing."""
#
#
#     app = QtGui.QApplication([])
#     view = customWindow(app, SHOW_MOTION=0, DEBUG_MODE=0, PRINT_ONLY_RAW=0)
#     if PRINT_ONLY_RAW:
#         view_raw=customWindow(app, SHOW_MOTION=0, DEBUG_MODE=0, PRINT_ONLY_RAW=PRINT_ONLY_RAW)
#
#     else:
#         view_raw=None
#
#
#     if not PRINT_VIDEO:
#         view.hide()
#
#
#
#     targetPattern = r"C:\ULTRACOV_STUDY_DATA\*\*.npy"
#
#     files_list = glob.glob(targetPattern)
#
#
#
#         for file_directory in files_list:
#             directory, filename = os.path.split(file_directory)
#
#             # Procesamiento de todos los videos
#
#             if exam == -1:
#
#                 try:
#                     mainProcess_AI_v2(joined_model, directory=directory, file_name=filename, outputpath=outputpath,
#                                                  app=app, view=view, view_raw=view_raw, MYSQL_FUNCTIONS=MYSQL_FUNCTION,
#                                                  SAVE_VIDEO=SAVE_VIDEO, SAVE_CSCAN=SAVE_CSCAN, CSCAN_WINDOW=1,
#                                                  PRINT_VIDEO=PRINT_VIDEO, PRINT_ONLY_RAW=PRINT_ONLY_RAW, BATCH=1,
#                                                  NEW_LABELS=0, software_version=software_version, run_id=run_id,
#                                                  mydb=mydb)#, USE_JOINED=USE_JOINED)
#                 except:
#                     traceback.print_exc()
#
#             # procesamiento de un paciente concreto
#
#             elif filename.split('_')[0] == str(exam):
#                 try:
#                     mainProcess_AI_v2(joined_model, directory=directory, file_name=filename, outputpath=outputpath,
#                                                  app=app, view=view, view_raw=view_raw, MYSQL_FUNCTIONS=MYSQL_FUNCTION,
#                                                  SAVE_VIDEO=SAVE_VIDEO, SAVE_CSCAN=SAVE_CSCAN, CSCAN_WINDOW=1,
#                                                  PRINT_VIDEO=PRINT_VIDEO, PRINT_ONLY_RAW=PRINT_ONLY_RAW, BATCH=1,
#                                                  NEW_LABELS=0, software_version=software_version, run_id=run_id,
#                                                  )#, USE_JOINED=USE_JOINED)
#                 except:
#                     traceback.print_exc()
#
#             #view.clearValues()


# def Process_AI(model, bscanParams, directory=None, file_name=None, newDset=None,outputpath=None, app=None, view=None, view_raw=None,
#                 MYSQL_FUNCTIONS = 0, SAVE_VIDEO  = 0, SAVE_CSCAN=0, SHOW_MOTION=0, VEL_THRESHOLD=0.1, CSCAN_WINDOW=0,
#                 PRINT_VIDEO=0 , PRINT_ONLY_RAW=0, BATCH=0, NEW_LABELS=0, software_version=None, run_id=None):
#
#     SIMILAR_THRESHOLD = 0.905  # 0.939 #valor entre 0 y 1 donde 1 es muy parecido y 0 nada
#     SIMILAR_MEAN_THRESHOLD = 0.898  # 0.917  # valor entre 0 y 1 donde 1 es muy parecido y 0 nada
#     COUNT_BLINES_MAX = 20  # Número máximo de líneas B que acepto contar en cada imagen
#
#     # Rangos necesarios para el procesamiento del cscan
#     CSCAN_INI = 25  # 15  # Rango inicial del C-Scan desde la pleura
#     CSCAN_FIN = 45  # 30  # Rango final del C-Scan desde la pleura
#
#     t0process = ptime.time()
#
#     # TODO: Añadir comprobacion de que se introduce parámetro app, view y view scan. Si no se cumple debemos lanzar un Error
#
#     if newDset:
#         dset = newDset
#         file_name = dset.filename
#     else:
#         try:
#             if PRINT_VIDEO:
#                 view.progress.show()
#                 view.progress.setValue(0)
#             # Leo el archivo y genero un objeto 'BinFile' que contiene los datos crudos tal cual se leen del archivo
#             bfile = BinFile(directory + '\\' + file_name)
#             if PRINT_VIDEO:
#                 view.progress.setValue(10)
#                 app.processEvents()
#
#             # A partir del objeto 'BinFile' genero un objeto 'Dataset' que ya tiene los datos en formato 'cubo de datos'
#             # y contiene las matrices de coordenadas de los píxeles para poder pintar
#             dset = Dataset(bfile)
#             if PRINT_VIDEO:
#                 view.progress.setValue(20)
#                 app.processEvents()  # Force update
#
#         except:
#             print(directory + '\\' + file_name)
#             raise Exception("No se pudo abrir el archivo de video")
#
#     if file_name is not None:
#         str_punto = file_name.split(sep='.')
#         str_guion = str_punto[0].split(sep='_')
#         examen = str_guion[0]
#         zona = str_guion[1]
#
#         print(examen + '_' + zona)
#     else:
#         examen = '0'
#         zona = '0'
#
#         print(examen + '_' + zona )
#
#     # Leo las propiedades del video
#     frame_count = dset.nimg  # leo el número de frames
#     fps = dset.fps  # leo las imágenes por segundo
#
#     t0 = ptime.time()
#     # Genero las imágenes rectangulares
#     dset.ScanConvert()
#
#     # Copio variables por compatibilidad
#     nx = dset.frame_nx
#     ny = dset.frame_ny
#     frames = dset.frames
#
#     xl = dset.xl
#     xr = dset.xr
#     yl = dset.yl
#     yr = dset.yr
#     cx = dset.cx
#     cy = dset.cy
#
#     # Cálcuo de variables auxiliares
#
#
#     x = np.arange(0, nx)  # vector eje horizontal
#     y = np.arange(0, ny)  # vector eje vertical
#     xx, yy = np.meshgrid(x, y)  # rejillas x e y
#
#     px2mm = dset.px2mm
#     mm2px = 1 / px2mm
#
#     # Conversión de barrido de rectangular a sectorial
#     # NOTA: ya no hay conversión de barrido porque los datos vienen en sectorial. Por ahora
#     #       copio las variables para mantener los nombres
#
#     nlin = dset.nlin
#     b_scans = (dset.bscan.astype(
#         float) + dset.dB_range) / dset.dB_range * 255  # todo: por compatibilidad convierto a 255
#     b_scans_raw = (dset.raw_bscan.astype(float) + dset.dB_range) / dset.dB_range * 255
#     # b_scans    = dset.bscan
#     b_scans_dif = b_scans.copy();
#     # ***************** todo: chapuza ... hacer bien
#     b_scans_dif[:, :, 1:] = np.abs(b_scans_dif[:, :, 1:] - b_scans_dif[:, :, 0:-1])
#     b_scans_dif[:, :, 0] = b_scans_dif[:, :, 0] * 0
#     # *****************
#     b_scans_x = dset.x_px
#     b_scans_y = dset.y_px
#     b_scans_val = np.ones([dset.nr, dset.nlin], dtype='bool')
#     b_scans_nmu = np.ones(nlin) * dset.nr
#     ns = dset.nr
#     lines = np.arange(nlin)  # Vector para usar de índice de líneas
#     t_scan_convert = ptime.time() - t0
#
#
#         # En los estudios longitudinales analizo hasta dos espacios intercostales
#     PLEU_MAX_SECTIONS = 4  # 2  # Número máximo de secciones de pleura que busco en cada imagen
#
#     # Analizo cada uno de los intervalos válidos
#     valid_pleura = np.zeros(frame_count, 'bool')  # Bandera que indica si se detectó la pleura en ese frame
#     pleura_sections = np.zeros(frame_count, dtype='int')  # Número de secciones de pleura válidos en cada frame
#
#     # Variables relacionadas con la pleura
#     pleura_amp = np.zeros([nlin, frame_count])  # Amplitud de la pleura
#     pleura_amp_raw = np.zeros([nlin, frame_count])  # Amplitud de la pleura imagen raw
#     pleura_ix = np.zeros([nlin, frame_count], dtype='int')  # Indice a la pleura
#     pleura_ix_raw = np.zeros([nlin, frame_count], dtype='int')  # Indice a la pleura raw
#     pleura_ix_nofilt = np.zeros([nlin, frame_count], dtype='int')  # Indice a la pleura sin filtro de media móvil
#     pleura_line_valid = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de línea válida
#     pleura_lim_valid = np.zeros([2, frame_count, PLEU_MAX_SECTIONS],
#                                 dtype='int')  # Líneas extremas de los intervalos válidos de la pleura
#     # pleura_ini = np.zeros([nlin, valid_intervals],dtype='int')  # Estimación inicial de la pleura (índice a la muestra del A-Scan, datos crudos)
#     pleura_ini_fit = np.zeros([nlin, frame_count], dtype='int')  # Estimación inicial de la pleura (índice a la muestra del A-Scan, después del ajuste)
#     # pleura_ini_x = np.zeros([nlin, valid_intervals], dtype='int')  # Estimación inicial de la pleura (coordenada x)
#     # pleura_ini_y = np.zeros([nlin, valid_intervals], dtype='int')  # Estimación inicial de la pleura (coordenada y)
#     # pleura_ini_val = np.zeros([nlin, valid_intervals], dtype='bool')  # Estimación inicial de la pleura (línea válida)
#     pleura_ireg = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de irregularidad pleural por línea
#     pleura_ireg_out = np.zeros([nlin, frame_count],
#                                dtype='bool')  # Bandera de irregularidad pleural por línea (después de filtrado, eliminación de outliers, etc)
#     pleura_ireg_perc = np.zeros(frame_count)  # Porcentaje de la pleura afectado por irregularidad pleural (acumulado)
#     pleura_effusion = np.zeros([nlin, frame_count])  # Muestras de distancia entre pleuras
#     pleura_pks = np.zeros([nlin, frame_count])  # Muestras que definen la primera pleura
#     pleura_thresh = np.zeros([nlin, frame_count])  # Numero de muestras por debajo del umbral de detección
#     pleura_effusion_valid = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de línea con derrame pleural
#     pleura_effusion_perc = np.zeros(frame_count)  # Procentaje de frames con derrame pleural
#     pleura_effusion_motion = np.zeros([4,
#                                        frame_count])  # Movimiento pleural por derrame. Reserva espacio para 4 pleuras, pq a priori no puede saberse cuantas vamos a necesitar.
#     pleura_locs = np.zeros([nlin, frame_count])
#
#     # Variables relacionadas con las líneas B
#     b_lines = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de línea B detectada
#     b_lines_out = np.zeros([nlin, frame_count],
#                            dtype='bool')  # Bandera de línea B (después de filtrado, eliminación de outliers, etc)
#     COUNT_BLINES_MAX = 20  # Número máximo de líneas B que acepto contar en cada imagen
#     b_lines_n = np.zeros([COUNT_BLINES_MAX + 1, frame_count],
#                          dtype='int')  # Índice a las líneas B contabilizadas. El primer elemento es el número de líneas B detectadas
#     b_lines_max = np.zeros(frame_count, dtype='int')  # Número máximo de líneas B simultáneas detectadas (acumulado)
#     b_lines_perc = np.zeros(frame_count)  # Porcentaje de la pleura afectado de líneas B (acumulado)
#     b_lines_conf = np.zeros(frame_count, dtype='bool')  # Líneas B confluentes
#
#     # Variables relacionadas con las líneas A
#     a_lines_ix = np.zeros([nlin, frame_count], dtype='int')  # Índice a la posición de la línea A
#     a_lines_ix_out = np.zeros([nlin, frame_count],
#                               dtype='int')  # Índice a la posición de la línea A (después de filtrado, eliminación de outliers, etc)
#     a_lines = np.zeros([nlin, frame_count], dtype='bool')  # Bandera de línea A detectada
#     a_lines_out = np.zeros([nlin, frame_count],
#                            dtype='bool')  # Bandera de línea A final (después de filtrado, eliminación de outliers, etc)
#     a_lines_perc = np.zeros(frame_count)  # porcentaje de frames con líneas A (acumulado)
#
#     # Variables relacionadas con las consolidaciones
#     consol_sub = np.zeros([nlin, frame_count], dtype='bool')  # Consolidación sub-pleural
#     consol = np.zeros([nlin, frame_count], dtype='bool')  # Consolidación
#     consol_sub_perc = np.zeros(frame_count)  # Porcentaje de frames con consolidación subpleural
#     consol_perc = np.zeros(frame_count)  # Porcentaje de frames con consolidación
#     consol_stats = np.zeros([2, frame_count])
#
#     # Variables relacionadas con el C-SCAN
#     c_scan = np.zeros([nlin, frame_count])  # Imagen C-Scan en polares
#     c_scan_x = np.zeros([nx, frame_count])  # Imagen C-Scan en coordenadas rectangulares
#
#
#
#     VEL_THRESHOLD = 0.2
#
#     MASK = np.array([20, 60, 0, 20])
#
#     lbot, ltop, meanlen = arcpx2mm(dset, MASK[2], MASK[3])
#
#     valid_frames, valid_intervals, valid_intervals_ix, \
#     b_scans_dif_mean, frames_interval, frames_vel = get_motion_frames(b_scans_dif, b_scans, frame_count, mm2px, fps,
#                                                                       meanlen, SIMILARITY_MASK=MASK,
#                                                                       VEL_THRESHOLD=VEL_THRESHOLD)
#
#     for ix in range(frame_count):
#         key_frame = normalize_img([b_scans[:,:,ix]])
#
#         # Comprobamos similarity para seguir procesando
#         prepared_image = prepare_for_pleura_predict(b_scans_raw[:,:,ix]) #todo RAW version
#
#
#         if valid_frames[ix]:
#             # real_time.set_similarity(1)
#             similarity = 1
#
#             pred = joined_model.predict_on_batch(prepared_image)
#             pred_pleura=pred[0][:, :, 0]
#             #pred_consol = pred[0][:, :, 1] > 0.3
#             mask = cv2.resize(pred_pleura, (b_scans[:, :, ix].shape[1], b_scans[:, :, ix].shape[0]))
#             #mask_consol = cv2.resize(np.float32(pred_consol), (b_scans[:, :, ix].shape[1], b_scans[:, :, ix].shape[0]))
#
#
#
#             exist_pleura, pleura_line_valid[:,ix], pleura_sections[ix], pleura_lim_valid[:,ix], pleura_ix[:,ix], pleura_amp[:,ix], pleura_ini_fit[:,ix] = check_pleura(
#                 mask, dset, tipo_examen, zona, b_scans[:,:,ix])
#
#
#             if exist_pleura:
#                 valid_pleura[ix] = 1
#                 # DETECCION DE IRREGULARIZAD DE PLEURA
#                 pleura_ireg[:,ix] = detect_irregularity_frame(b_scans[:,:,ix], pleura_amp[:,ix],
#                                                         pleura_ix[:,ix],
#                                                         pleura_lim_valid[:,ix],
#                                                         pleura_sections[ix], mm2px, nlin)
#
#                 BLINES_R0 = 25  # Rango inicial después de la pleura a partir del cual aplico la regresión lineal
#                 BLINES_UMB_K = 0  # 0.72#0.75  # 0.8      # Umbral relativo a la media de la imagen
#                 BLINES_SLOPE = -0.1  # -0.02  # Pendiente mínima para considerar línea B
#                 BLINES_SLOPE_1 = -0.9
#                 BLINES_SLOPE_2 = -0.05
#                 BLINES_ASCAN_LENGTH = 1.45  # 1.15 #1.5  # Profundidad mínima de la imagen con respecto a la pleura
#                 BLINES_STD = 130  # Desviación estándar máxima para considerar que es línea B
#                 BLINES_N_UMB = 40000  # 75#400#450#30 # Número de muestras por debajo del umbral que tolero para ser línea B
#                 BLINE_WIDTH_MIN = 2#3  # Anchura mínima de una línea B (mm)
#                 try:
#
#                     mask_blines = pred[0][:, :, 2]
#                     mask_blines = cv2.resize(mask_blines, (b_scans[:, :, ix].shape[1], b_scans[:, :, ix].shape[0]))
#                     #TODO: AÑADIR V2 DEL PROCESAMIENTO Y VER RESULTADOS
#                     b_lines[:,ix] = check_blines_ai_v2(b_scans[:, :, ix], mask_blines, pleura_line_valid[:,ix],pleura_ix[:,ix],pleura_sections[ix], pleura_lim_valid[:,ix],pleura_amp[:,ix], BLINE_MORPH_FILTER=2)
#
#                 except Exception as e:
#                     print('No se pudieron buscar líneas B en el frame')
#                     print(e)
#
#                     pass
#
#
#
#                 # DETECCIÓN DE LÍNEAS A
#                 ALINE_Y_TOL = 6  # 6#4.5    # Tamaño de la ventana de búsqueda de las líneas en mm (pleura_ix * ALINE_FACT +- ALINE_TOL)
#                 ALINE_FACT = 1  # 1.25 # Distancia a la que busco la línea A con respecto a la pleura
#                 ALINE_Q1 = 12  # 5  # 12  # 8:nigun falso positivo en Blines  5:ningún falso negativo en Alines
#                 ALINES_GROUP_TOL = 2.5  # 1.5   # Tolerancia de la posición del pico en Y para definir una línea A continua
#                 ALINE_PEAK_WIDTH_MAX = 4  # Mitad del ancho del pico máximo para considerarlo A-line (mm)
#                 ALINE_PEAK_WIDTH_MIN = 0.25
#
#                 mask_alines = pred[0][:, :, 3]
#                 mask_alines = cv2.resize(mask_alines, (b_scans[:, :, ix].shape[1], b_scans[:, :, ix].shape[0]))
#                 #TODO: AÑADIR AQUI V2 DEL PROCESAMIENTO
#                 a_lines_ix[:, ix], a_lines[:, ix] = check_alines_ai_v2(b_scans[:, :, ix], mask_alines, pleura_line_valid[:, ix], pleura_ix[:, ix],
#                                                       ALINE_MORPH_FILTER=2, ALINES_GROUP_TOL=ALINES_GROUP_TOL,
#                                                       ALINE_FACT=ALINE_FACT)
#
#                 # GENERACIÓN DE IMAGEN C-SCAN
#                 CSCAN_INI = 25  # 15  # Rango inicial del C-Scan desde la pleura
#                 CSCAN_FIN = 45  # 30  # Rango final del C-Scan desde la pleura
#
#                 c_scan[:, ix], c_scan_x[:, ix] = get_cscan(b_scans[:, :, ix], b_scans_val, b_scans_x,
#                                                                        nx, pleura_ix[:, ix],
#                                                                        pleura_lim_valid[:, ix, :],
#                                                                        pleura_sections[ix], mm2px,
#                                                                        CSCAN_INI=CSCAN_INI, CSCAN_FIN=CSCAN_FIN)
#
#                 # FILTRADO B LINES  EN FUNCION DE  A LINES
#                 b_lines_out[:, ix] = eliminate_false_blines_ai(b_lines[:, ix], a_lines[:, ix], nlin)
#
#                 # Elimino las líneas B de muy pocas líneas
#                 if np.sum(b_lines_out[:, ix]) < BLINE_WIDTH_MIN:
#                     b_lines_out[:, ix] = 0
#                 # todo: prueba para reducir las líneas B y no sobre-estimar el ancho
#                 # if np.sum(b_lines_out[:, ix]) > 0:
#                 #     b_lines_out[:, ix] = np.bitwise_and(b_lines_out[:, ix], c_scan[:, ix] > np.max(c_scan[b_lines_out[:, ix]]) * 0.6)
#
#                 # Las líneas B por definición implican irregularidad pleural
#                 pleura_ireg_out[:, ix] = pleura_ireg[:, ix] | b_lines_out[:, ix]
#
#
#
#                 # # Filtros de secuencia (necesitan al menos un frame anterior y uno posterior, por tanto, uso los dos frames anteriores al actual
#                 # # y la salida se asigna al frame anterior)
#                 # if ix > 1 and ix < frame_count - 2:
#                 #
#                 #     # Los tres frames tienen que tener pleura válida para procesar
#                 #     if valid_pleura[ix - 2: ix + 1].all() == True:
#                 #         # Filtro morfológico en líneas A para cerrar huecos y eliminar outliers
#                 #         a_lines_ix_out[:, ix - 1], a_lines_out[:, ix - 1] = filter_alines_sequence(
#                 #             a_lines_ix[:, ix - 1], a_lines[:, ix - 2: ix + 1], nlin)
#                 #         # Filtro morfológico en irregularidad pleural para cerrar huecos y eliminar outliers
#                 #         pleura_ireg_out[:, ix - 1] = filter_ireg_sequence(pleura_ireg[:, ix - 2: ix + 1])
#                 #         # Elimino las líneas B que no borran líneas A o que se ven en un sólo frame
#                 #         b_lines_out[:, ix - 1] = eliminate_false_blines(b_lines[:, ix - 2: ix + 1], a_lines_out[:, ix - 2: ix + 1], nlin)
#                 #
#                 #         # Elimino las líneas B de muy pocas líneas
#                 #         if np.sum(b_lines_out[:, ix-1]) < BLINE_WIDTH_MIN:
#                 #             b_lines_out[:, ix-1] = 0
#                 #         # todo: prueba para reducir las líneas B y no sobre-estimar el ancho
#                 #         if np.sum(b_lines_out[:, ix]) > 0:
#                 #             b_lines_out[:, ix-1] = np.bitwise_and(b_lines_out[:, ix-1],c_scan[:, ix-1] > np.max(c_scan[b_lines_out[:, ix-1], ix-1]) * 0.6)
#                 #
#                 # # Las líneas B por definición implican irregularidad pleural
#                 # pleura_ireg_out[:, ix-1] = pleura_ireg_out[:, ix-1] | b_lines_out[:, ix-1]
#
#                 # # FILTRADO B LINES  EN FUNCION DE  A LINES
#                 # b_lines[:, ix] = eliminate_false_blines_ai(b_lines[:, ix], a_lines[:, ix], nlin)
#
#                 b_lines_n[:,ix] = count_b_lines(c_scan[:, ix], b_lines_out[:, ix], COUNT_BLINES_MAX=COUNT_BLINES_MAX)
#
#                 # CONSOLIDACIONES EN AI
#
#                 mask_consol = pred[0][:, :, 1]
#                 mask_consol = cv2.resize(mask_consol, (b_scans[:,:,ix] .shape[1], b_scans[:,:, ix] .shape[0]))
#                 consol[:, ix]  = check_consol(mask_consol, pleura_ix[:, ix] , b_lines_out[:, ix])
#
#                 a_lines_ix_out[:, ix] = a_lines_ix[:, ix]
#                 a_lines_out[:, ix] = a_lines[:, ix]
#
#
#
#
#                 #compruebo que sea minimo 2 frames consecutivos si no elimino
#                 if ix > 2 and  np.any(consol[:, ix-1] ) and not np.any(consol[:, ix]):
#                     consol[:, ix - 1]=np.zeros(nlin)
#                     print('>>>>> Elimino falsa consolidación 1 frame <<<<<<')
#
#                 #TODO HAY COSAs QUE NO USO PERO POR RAPIDEZ NO MODIFICO
#                 a_lines_perc[ix - 1:ix + 1], pleura_ireg_perc[ix - 1:ix + 1], b_lines_max[ix - 1:ix + 1], \
#                 b_lines_perc[ix - 1:ix + 1], pleura_effusion_perc[ix - 1:ix + 1], consol_sub_perc[ix - 1:ix + 1],\
#                 consol_perc[ix - 1:ix + 1], b_lines_conf[ix - 1:ix + 1] = \
#                     calculate_cumulative_statistics_v2(a_lines_out[:, 0:ix], valid_pleura[0:ix],
#                                                        pleura_sections[0:ix], pleura_lim_valid[:, 0:ix, :],
#                                                        pleura_ireg_out[:, 0:ix],
#                                                        pleura_line_valid[:, 0:ix], b_lines_n[:, 0:ix],
#                                                        b_lines_out[:, 0:ix], pleura_effusion_valid[:, 0:ix],
#                                                        consol_sub[:, 0:ix], consol[:, 0:ix],
#                                                        PLEU_MAX_SECTIONS)
#
#                 # Asigno al último valor del vector de estadísticas el valor actual. Con esto me aseguro que la última
#                 # posición de los vectores tiene el valor actualizado
#                 a_lines_perc[-1] = a_lines_perc[ix]
#                 pleura_ireg_perc[-1] = pleura_ireg_perc[ix]
#                 b_lines_max[-1] = b_lines_max[ix]
#                 b_lines_perc[-1] = b_lines_perc[ix]
#
#     # ************** Si la consolidación se ven en un sólo frame, la elimino *****************
#     nframe_consol = np.sum(np.sum(consol, 0) > 0)
#     if nframe_consol < 2:
#         consol = consol * False
#         consol_perc = consol_perc * 0
#
#
#     pleura_motion_valid = np.zeros([5], dtype='bool') #ESTO NO LO USO PERO ES PARA AHORRAR TIEMPO Y NO MODIFICAR FUNCIONES ES PARA DERRAME
#
#
#
#
#
#     # guardo resultados del procesamiento TODO tener en cuenta que guardo parametros que estan en otros struct para tener todo unificado REVISAR
#
#     results = process_results(nx, ny, xl, xr, yr, yl, px2mm, frame_count, fps, frames, valid_frames, b_scans,
#                               b_scans_x, b_scans_y, pleura_ix, pleura_line_valid, pleura_ireg_out, b_lines_out,
#                               b_lines_n,
#                               a_lines_out, a_lines_ix_out, a_lines_perc, pleura_ireg_perc, b_lines_max,
#                               b_lines_perc, b_lines_conf, c_scan,
#                               pleura_effusion, pleura_pks, pleura_thresh, pleura_effusion_valid,
#                               pleura_effusion_perc,
#                               consol, consol_sub_perc, consol_perc, lines, CSCAN_INI, CSCAN_FIN, frames_vel)
#
#     # Creo csv con estadisticas
#     results_process = create_csv(file_name, frame_count - 1, a_lines_perc, b_lines_perc, b_lines_conf,
#                                  pleura_effusion_perc, consol_sub_perc, consol_perc, pleura_motion_valid,
#                                  path=outputpath)
#     output_path=outputpath + '\\'+'frame_level'
#     os.makedirs(output_path, exist_ok=True)  # Crear directorio si no existe
#     create_csv_score_frameLevel(output_path, file_name, a_lines_out, b_lines_out, consol, valid_pleura, pleura_sections,
#                                 pleura_lim_valid)
#     if NEW_LABELS:
#         bscans_labeled, labels = create_labels_csv(file_name, results, path=outputpath)
#
#     # Actualizamos la base de datos en funcion del modo de ejecucion
#     if MYSQL_FUNCTIONS:
#         insert_update_database(results_process, file_name, software_version, run_id, BATCH, mydb)
#
#     if NEW_LABELS:
#
#         return bscans_labeled, labels

def processVideoAI(bscans_path,filename, bscans, bscanParams, joined_model,device_name, output_path,output_base_path):




    b_scans = bscans

    file_name=filename
    #outputpath=mainWin.outputpath



    nlin = bscanParams['nlin']
    nr = bscanParams['nr']
    px2mm = bscanParams['px2mm']
    mm2px = 1 / px2mm
    fps = bscanParams['FPS']
    frame_count = bscans.shape[2]  # leo el número de frames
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
    PLEU_MAX_SECTIONS = 3 # 2  # Número máximo de secciones de pleura que busco en cada imagen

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
            b_scan_full = b_scans[:, :, ix]
            b_scan_1 = b_scan_full[:, 0:82]  # 23:105]
            b_scan_2 = b_scan_full[:, 46:]
            b_scan_3 = b_scan_full[:, 23:105]
            prepared_image_1 = prepare_for_pleura_predict(np.float32(b_scan_1))
            prepared_image_2 = prepare_for_pleura_predict(np.float32(b_scan_2))
            prepared_image_3 = prepare_for_pleura_predict(np.float32(b_scan_3))
            batch_imagenes = np.array([prepared_image_1, prepared_image_2,  prepared_image_3])
            batch_corregido = np.squeeze(batch_imagenes, axis=1)
            if valid_frames[ix]:
                with tf.device(device_name):
                    prediction = joined_model.predict_on_batch(batch_corregido)

                # Pleura
                pred_pleura = prediction[0][:, :, 0]
                pred_pleura_2 = prediction[1][:, :, 0]
                pred_pleura_3 = prediction[2][:, :, 0]
                pleura_mask_predicted = cv2.resize(pred_pleura,
                                              (b_scan_1.shape[1], b_scan_1.shape[0]))
                pleura_mask_predicted_2 = cv2.resize(pred_pleura_2, (b_scan_1.shape[1], b_scan_1.shape[0]))
                pleura_mask_predicted_3 = cv2.resize(pred_pleura_3, (b_scan_1.shape[1], b_scan_1.shape[0]))

                pleura_mask_predicted_full = np.zeros_like(b_scan_full, dtype=np.float32)
                pleura_mask_predicted_full_2 = np.zeros_like(b_scan_full, dtype=np.float32)
                pleura_mask_predicted_full_3 = np.zeros_like(b_scan_full, dtype=np.float32)
                pleura_mask_predicted_full[:, 0:82] = pleura_mask_predicted
                pleura_mask_predicted_full_2[:, 46:] = pleura_mask_predicted_2
                pleura_mask_predicted_full_3[:, 23:105] = pleura_mask_predicted_3

                pred_pleura_mask_full=np.maximum(pleura_mask_predicted_full, pleura_mask_predicted_full_2)
                pred_pleura_mask_full= np.maximum(pred_pleura_mask_full, pleura_mask_predicted_full_3)

                exist_pleura, pleura_line_valid[:, ix], pleura_sections[ix], pleura_lim_valid[:, ix], pleura_ix[:,ix], pleura_amp[:,ix], pleura_ini_fit[:,ix] = check_pleura(
                    pred_pleura_mask_full, bscanParams, b_scans[:, :, ix])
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
                        mask_blines = cv2.resize(mask_blines,(b_scan_1.shape[1], b_scan_1.shape[0]))
                        mask_blines_2 = prediction[1][:, :, 2]
                        mask_blines_2 = cv2.resize(mask_blines_2, (b_scan_1.shape[1], b_scan_1.shape[0]))
                        mask_blines_3 = prediction[2][:, :, 2]
                        mask_blines_3 = cv2.resize(mask_blines_3, (b_scan_1.shape[1], b_scan_1.shape[0]))

                        blines_mask_predicted_full = np.zeros_like(b_scan_full,  dtype=np.float32)
                        blines_mask_predicted_full_2 = np.zeros_like(b_scan_full,  dtype=np.float32)
                        blines_mask_predicted_full_3 = np.zeros_like(b_scan_full, dtype=np.float32)
                        blines_mask_predicted_full[:, 0:82] = mask_blines
                        blines_mask_predicted_full_2[:, 46:] = mask_blines_2
                        blines_mask_predicted_full_3[:, 23:105] = mask_blines_3

                        pred_blines_mask_full = np.maximum(blines_mask_predicted_full, blines_mask_predicted_full_2)
                        pred_blines_mask_full = np.maximum(pred_blines_mask_full, blines_mask_predicted_full_3)

                        b_lines[:, ix] = check_blines_ai(b_scans[:, :, ix], pred_blines_mask_full,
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
                    ALINE_FACT = 1  # 1.25 # Distancia a la que busco la línea A con respecto a la pleura
                    ALINE_Q1 = 12  # 5  # 12  # 8:nigun falso positivo en Blines  5:ningún falso negativo en Alines
                    ALINES_GROUP_TOL = 2.5  # 1.5   # Tolerancia de la posición del pico en Y para definir una línea A continua
                    ALINE_PEAK_WIDTH_MAX = 4  # Mitad del ancho del pico máximo para considerarlo A-line (mm)
                    ALINE_PEAK_WIDTH_MIN = 0.25

                    mask_alines = prediction[0][:, :, 3]
                    mask_alines = cv2.resize(mask_alines, (b_scan_1.shape[1], b_scan_1.shape[0]))
                    mask_alines_2 = prediction[1][:, :, 3]
                    mask_alines_2 = cv2.resize(mask_alines_2, (b_scan_1.shape[1], b_scan_1.shape[0]))
                    mask_alines_3 = prediction[2][:, :, 3]
                    mask_alines_3 = cv2.resize(mask_alines_3, (b_scan_1.shape[1], b_scan_1.shape[0]))

                    alines_mask_predicted_full = np.zeros_like(b_scan_full,  dtype=np.float32)
                    alines_mask_predicted_full_2 = np.zeros_like(b_scan_full,  dtype=np.float32)
                    alines_mask_predicted_full_3 = np.zeros_like(b_scan_full, dtype=np.float32)
                    alines_mask_predicted_full[:, 0:82] = mask_alines
                    alines_mask_predicted_full_2[:, 46:] = mask_alines_2
                    alines_mask_predicted_full_3[:, 23:105] = mask_alines_3

                    pred_alines_mask_full = np.maximum(alines_mask_predicted_full, alines_mask_predicted_full_2)
                    pred_alines_mask_full = np.maximum(pred_alines_mask_full, alines_mask_predicted_full_3)


                    a_lines_ix[:, ix], a_lines[:, ix] = check_alines_ai(b_scans[:, :, ix], pred_alines_mask_full,
                                                                        pleura_line_valid[:, ix], pleura_ix[:, ix],
                                                                        ALINE_MORPH_FILTER=2,
                                                                        ALINES_GROUP_TOL=ALINES_GROUP_TOL,
                                                                        ALINE_FACT=ALINE_FACT)
                    # a_lines_ix[:, ix], a_lines[:, ix] = detect_alines(b_scans[:, :, ix], b_scans_val,
                    #                                                   pleura_ix[:, ix],
                    #                                                   pleura_amp[:, ix],
                    #                                                   pleura_lim_valid[:, ix],
                    #                                                   pleura_sections[ix], mm2px, nlin,
                    #                                                   ALINE_Y_TOL=ALINE_Y_TOL,
                    #                                                   ALINE_FACT=ALINE_FACT,
                    #                                                   ALINE_Q1=ALINE_Q1,
                    #                                                   ALINES_GROUP_TOL=ALINES_GROUP_TOL,
                    #                                                   ALINE_PEAK_WIDTH_MAX=ALINE_PEAK_WIDTH_MAX,
                    #                                                   ALINE_PEAK_WIDTH_MIN=ALINE_PEAK_WIDTH_MIN)
                    #
                    # ALINE_FACT = 1.4  # 1.25 # Distancia a la que busco la línea A con respecto a la pleura
                    # tmp_ix, tmp_flag = detect_alines(b_scans[:, :, ix], b_scans_val, pleura_ix[:, ix],
                    #                                  pleura_amp[:, ix],
                    #                                  pleura_lim_valid[:, ix],
                    #                                  pleura_sections[ix], mm2px, nlin, ALINE_Y_TOL=ALINE_Y_TOL,
                    #                                  ALINE_FACT=ALINE_FACT,
                    #                                  ALINE_Q1=ALINE_Q1,
                    #                                  ALINES_GROUP_TOL=ALINES_GROUP_TOL,
                    #                                  ALINE_PEAK_WIDTH_MAX=ALINE_PEAK_WIDTH_MAX,
                    #                                  ALINE_PEAK_WIDTH_MIN=ALINE_PEAK_WIDTH_MIN)
                    #
                    # a_lines[:, ix] = np.bitwise_or(a_lines[:, ix], tmp_flag)
                    # a_lines_ix[:, ix] = np.maximum(a_lines_ix[:, ix] * a_lines[:, ix], tmp_ix * tmp_flag)
                    # ALINE_FACT = 2  # 1.25 # Distancia a la que busco la línea A con respecto a la pleura
                    # tmp_ix, tmp_flag = detect_alines(b_scans[:, :, ix], b_scans_val, pleura_ix[:, ix],
                    #                                  pleura_amp[:, ix],
                    #                                  pleura_lim_valid[:, ix],
                    #                                  pleura_sections[ix], mm2px, nlin, ALINE_Y_TOL=ALINE_Y_TOL,
                    #                                  ALINE_FACT=ALINE_FACT,
                    #                                  ALINE_Q1=ALINE_Q1,
                    #                                  ALINES_GROUP_TOL=ALINES_GROUP_TOL,
                    #                                  ALINE_PEAK_WIDTH_MAX=ALINE_PEAK_WIDTH_MAX,
                    #                                  ALINE_PEAK_WIDTH_MIN=ALINE_PEAK_WIDTH_MIN)
                    #
                    # a_lines[:, ix] = np.bitwise_or(a_lines[:, ix], tmp_flag)
                    # a_lines_ix[:, ix] = np.maximum(a_lines_ix[:, ix] * a_lines[:, ix], tmp_ix * tmp_flag)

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

                    # Elimino las líneas B de muy pocas líneas TODO: aqui igual habria que apicar busca gruposporque no se tiene en cuenta cada linea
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
                                             (b_scan_1.shape[1], b_scan_1.shape[0]))

                    pred_consol_2 = prediction[1][:, :, 1]>0.5
                    mask_consol_2 = cv2.resize(np.float32(pred_consol_2), (b_scan_1.shape[1], b_scan_1.shape[0]))
                    pred_consol_3 = prediction[2][:, :, 1] > 0.5
                    mask_consol_3 = cv2.resize(np.float32(pred_consol_3), (b_scan_1.shape[1], b_scan_1.shape[0]))

                    consol_mask_predicted_full = np.zeros_like(b_scan_full,  dtype=np.float32)
                    consol_mask_predicted_full_2 = np.zeros_like(b_scan_full,  dtype=np.float32)
                    consol_mask_predicted_full_3 = np.zeros_like(b_scan_full, dtype=np.float32)
                    consol_mask_predicted_full[:, 0:82] = mask_consol
                    consol_mask_predicted_full_2[:, 46:] = mask_consol_2
                    consol_mask_predicted_full_3[:, 23:105] = mask_consol_3

                    pred_consol_mask_full = np.maximum(consol_mask_predicted_full, consol_mask_predicted_full_2)
                    pred_consol_mask_full = np.maximum(pred_consol_mask_full, consol_mask_predicted_full_3)

                    consol[:, ix] = check_consol(pred_consol_mask_full, pleura_ix[:, ix], b_lines_out[:, ix])
                    a_lines_ix_out[:, ix] = a_lines_ix[:, ix]
                    a_lines_out[:, ix] = a_lines[:, ix]

                    # compruebo que sea minimo 2 frames consecutivos si no elimino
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
                                                           PLEU_MAX_SECTIONS, PLEURA_INDEPENDIENT=False)

                    # Asigno al último valor del vector de estadísticas el valor actual. Con esto me aseguro que la última
                    # posición de los vectores tiene el valor actualizado
                    a_lines_perc[-1] = a_lines_perc[ix]
                    pleura_ireg_perc[-1] = pleura_ireg_perc[ix]
                    b_lines_max[-1] = b_lines_max[ix]
                    b_lines_perc[-1] = b_lines_perc[ix]

    # ************** Si la consolidación se ven en un sólo frame, la elimino *****************
    # nframe_consol = np.sum(np.sum(consol, 0) > 0)
    # if nframe_consol < 2:
    #     consol = consol * False
    #     consol_perc = consol_perc * 0


    pleura_motion_valid = np.zeros([5], dtype='bool') #ESTO NO LO USO PERO ES PARA AHORRAR TIEMPO Y NO MODIFICAR FUNCIONES ES PARA DERRAME
    output_path_video=output_base_path +'\\video_results_Mindray_3pred'
    os.makedirs(output_path_video, exist_ok=True)  # Crear directorio si no existe

    #outputpath para procesamiento por video

    # Creo csv con estadisticas
    create_csv(output_path_video,file_name, frame_count - 1, a_lines_perc, b_lines_perc, b_lines_conf,
                                 pleura_effusion_perc, consol_sub_perc, consol_perc, pleura_motion_valid,
                                 path=None)

    #create_csv_score_frameLevel(output_path,file_name, a_lines_out, b_lines_out, consol,  valid_pleura,pleura_sections, pleura_lim_valid)


if __name__=='__main__':
    path = r'C:\Compartida admin\Clinical_Trial_2025\Pacientes'  # os.path.join(base_dir)
    output_base_path = r'C:\Users\Mario\Desktop\DEVELOPMENT\InsuficienciaCardiaca\batch\output_test'

    # Buscar recursivamente archivos .mp4 en las subcarpetas
    bscans_paths = glob.glob(os.path.join(path, '**', '*.npy'), recursive=True)


    anglespath=r"C:\Users\Mario\Desktop\DEVELOPMENT\InsuficienciaCardiaca\angles_mindray.npy"
    angles = np.load(anglespath)

    bscansParams = {'nlin': 128, 'nr': 866, 'px2mm': 0.2269, 'cx': 447.28, 'cy': -231.2, 'angles': angles,
                    'FPS': 30, 'frame_nx': 896, 'frame_ny': 655}

    # Automatizamos la deteccion y uso de CPU y GPU
    device_name = [x.name for x in device_lib.list_local_devices() if x.device_type == 'GPU']
    if len(device_name) > 0 and device_name[0] == "/device:GPU:0":
        device_name = "/gpu:0"
        # print('GPU')
    else:
        print('CPU')
        device_name = "/cpu:0"

    joined_model = load_models()
    videos_NP = []
    for bscansfile in bscans_paths:

        filename = bscansfile.split('\\')[-1]
        b_scans = np.load(bscansfile)
        # Construir la ruta de salida basada en la estructura de directorios de `path`
        # Obtener la ruta relativa a partir de `path`
        relative_path = os.path.relpath(bscansfile, path)
        # Eliminar el nombre del archivo del path para obtener solo el directorio
        relative_dir = os.path.dirname(relative_path)

        # Construir el directorio de salida correspondiente en `output_base_path`
        output_dir = os.path.join(output_base_path, relative_dir)
        os.makedirs(output_dir, exist_ok=True)  # Crear directorio si no existe

        try:
            processVideoAI(bscansfile, filename, b_scans, bscansParams, joined_model, device_name, output_dir,
                           output_base_path)

        except Exception as e:
            print(' Video no procesado: ' + bscansfile)
            videos_NP.append([bscansfile, e])

            print(e)

    print('Videos no procesados: ')
    for j in range(len(videos_NP)):
        print(videos_NP[j][0])
        print(videos_NP[j][1])


