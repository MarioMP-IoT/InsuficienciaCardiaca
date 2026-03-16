import os
import pandas as pd
import scipy.io as sio
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, precision_score, recall_score, f1_score, accuracy_score, cohen_kappa_score
from scipy.stats import spearmanr
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sn

def get_video_score(data_row):
    """It calculates the score of an adquisition based on the defined Italian Covid-19 protocol.
        - 3 points: Consolidation with Blines > 50% of the pleura.
        - 2 points: Confluent B lines < 50% of the pleura or isolated with small consolitation.
        - 1 point: Isolated B lines."""
    score=0
    #Estructura de data row -> 'alines', 'blines', 'confluent -', 'confluent +', 'effusion', 'consolidation -', 'consolidation +'

    #3 ptos
    if  int(data_row[3]) or (int(data_row[6]) and int(data_row[3])):
        score=3
    #2 ptos
    elif int(data_row[2]) or (int(data_row[1])and int(data_row[6])):
        score=2
    #1 pto linea B aislada
    elif int(data_row[1]):
        score=1

    return score


# Función para cargar los archivos CSV y calcular los puntajes
def load_algorithm_scores(base_dir):
    scores = []
    # Recorrer todas las subcarpetas
    for root, dirs, files in os.walk(base_dir):
        i=0
        #print(root)

        for file in files:
            if file.endswith('_auto.csv'):
                exist_bscan=0
                file_bscan=file.split('.')[0][:-4]+'bscans.npy'
                if os.path.exists(root+'\\'+file_bscan):
                    exist_bscan=1
                i+=1
                # Parsear la ruta para obtener patient_id, analysis_id y file_area_code
                path_parts = root.split(os.sep)
                #patient_id = int(path_parts[-2])  # 1325 en batch no existe
                analysis_id = int(file.split('_')[0])#path_parts[-1])
                file_area_code = int(file.split('_')[1])  # 2 cambio a 1 para batch results

                # # Construir el video_id a partir de los identificadores
                # video_id = f"{patient_id}_{analysis_id}_{file_area_code}"
                #
                # # Comprobar si existe un archivo _bscans.npy correspondiente en el directorio de bscans
                # if not exist_bscan:
                #     print(f"El archivo '_bscans.npy' está ausente para video_id: {video_id}")

                # Leer el CSV
                file_path = os.path.join(root, file)
                df = pd.read_csv(file_path , delimiter=';')

                # Calcular el score del video usando tu función
                video_score = get_video_score(df.iloc[0])  # Suponiendo que cada CSV tiene una fila

                # Almacenar el resultado
                scores.append({
                    #'patient_id': patient_id,
                    'analysis_id': analysis_id,
                    'file_area_code': file_area_code,
                    'score': video_score
                })
        #print('csv files: ', i)

    return pd.DataFrame(scores)
# Función para imprimir matriz de confusión
def plot_confusion_matrix(cm, labels, title='Confusion Matrix'):
    plt.figure(figsize=(6, 4))
    sn.heatmap(np.float32(cm), annot=True, fmt='.2%', cmap='Blues', xticklabels=labels, yticklabels=labels,vmin=0, vmax=1)
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()


# y_true será el score del médico (valores reales) y y_pred el score del algoritmo

# def calcular_metricas(y_true, y_pred):
#     # Precisión
#     precision = precision_score(y_true, y_pred,
#                                 average='macro')  # Se puede ajustar el tipo de 'average' según el tipo de problema
#
#     # Recall (Sensibilidad)
#     recall = recall_score(y_true, y_pred, average='macro')
#
#     # F1-Score
#     f1 = f1_score(y_true, y_pred, average='macro')
#
#     # Accuracy
#     acc = accuracy_score(y_true, y_pred)
#
#     kappa=cohen_kappa_score(y_true, y_pred, weights="quadratic")
#
#     # Correlación de Spearman
#     rho, p_value = spearmanr(y_true, y_pred)
#
#     # Imprimir los resultados
#     print(f"Accuracy: {acc:.2f}")
#     print(f"Precision: {precision:.2f}")
#     print(f"Recall (Sensibility): {recall:.2f}")
#     print(f"F1-Score: {f1:.2f}")
#     print(f"Weighted kappa: {kappa:.2f}")
#     print(f"Spearman's correlation: {rho:.2f}")
#
#     return precision, recall, f1, acc
def bootstrap_metric_std(y_true, y_pred, metric_func, n_bootstrap=100):
    """Calcula la desviación estándar de una métrica usando bootstrap."""
    boot_metrics = []
    # Convert to NumPy arrays for consistent indexing
    y_true = y_true#.to_numpy()
    y_pred = y_pred#.to_numpy()
    for _ in range(n_bootstrap):
        indices = resample(range(len(y_true)), replace=True)  # Muestra con reemplazo
        boot_y_true = [y_true[i] for i in indices]
        boot_y_pred = [y_pred[i] for i in indices]
        boot_metrics.append(metric_func(boot_y_true, boot_y_pred))
    return np.std(boot_metrics), np.mean(boot_metrics)

def calcular_metricas(y_true, y_pred, n_bootstrap=100):
    # Calcular métricas principales
    precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
    recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred, weights="quadratic")
    rho, _ = spearmanr(y_true, y_pred)


    precision_std, precision_mean = bootstrap_metric_std(y_true, y_pred, lambda y_t, y_p:precision_score(y_t, y_p, average='macro', zero_division=0), n_bootstrap)
    recall_std, recall_mean = bootstrap_metric_std(y_true, y_pred, lambda y_t, y_p:recall_score(y_t, y_p, average='macro', zero_division=0), n_bootstrap)
    f1_std,  f1_mean= bootstrap_metric_std(y_true, y_pred, lambda y_t, y_p:f1_score(y_t, y_p, average='macro', zero_division=0), n_bootstrap)

    # Desviación estándar de Accuracy, Kappa y Spearman usando bootstrap
    acc_std, acc_mean = bootstrap_metric_std(y_true, y_pred, accuracy_score, n_bootstrap)
    kappa_std, kappa_mean = bootstrap_metric_std(y_true, y_pred, lambda y_t, y_p: cohen_kappa_score(y_t, y_p, weights="quadratic"), n_bootstrap)
    rho_std, rho_mean = bootstrap_metric_std(y_true, y_pred, lambda y_t, y_p: spearmanr(y_t, y_p)[0], n_bootstrap)

    # Imprimir los resultados con su desviación estándar
    print(f"Accuracy: {acc:.4f} || bt_mean: {acc_mean:.4f} ± {acc_std:.4f}")
    print(f"Precision: {precision:.4f} || bt_mean: {precision_mean:.4f} ± {precision_std:.4f}")
    print(f"Recall (Sensibility): {recall:.4f} || bt_mean: {recall_mean:.4f} ± {recall_std:.4f}")
    print(f"F1-Score: {f1:.4f}|| bt_mean: {f1_mean:.4f} ± {f1_std:.4f}")
    print(f"Weighted kappa: {kappa:.4f} || bt_mean: {kappa_mean:.4f} ± {kappa_std:.4f}")
    print(f"Spearman's correlation: {rho:.4f}|| bt_mean: {rho_mean:.4f} ± {rho_std:.4f}")

    return (precision, precision_std), (recall, recall_std), (f1, f1_std), (acc, acc_std), (kappa, kappa_std), (rho, rho_std)



if __name__ == '__main__':
    # Ruta base donde están los CSVs
    base_dir = r"C:\Users\Mario\Desktop\DEVELOPMENT\TRENTO\batch\output_v1\video_results"
    algorithm_df = load_algorithm_scores(base_dir)

    # Cargar la tabla .mat con los puntajes del médico
    mat_path = r"C:\Users\Mario\Desktop\DEVELOPMENT\TRENTO\Dataset2\Lodi_table.csv"
    df1 = pd.read_csv(mat_path, delimiter=';')#sio.loadmat(mat_path) ',' para lodi
    mat_path = r"C:\Users\Mario\Desktop\DEVELOPMENT\TRENTO\Dataset2\Rome_table.csv"
    df2 = pd.read_csv(mat_path, delimiter=';')
    mat_path = r"C:\Users\Mario\Desktop\DEVELOPMENT\TRENTO\Dataset2\Pavia_table.csv"
    df3 = pd.read_csv(mat_path, delimiter=',')

    # Concatenar los tres DataFrames
    medico_scores = pd.concat([df2, df3], axis=0, ignore_index=True)
    # Crear un DataFrame con los datos del médico
    medico_df = pd.DataFrame({
        #'patient_id': medico_scores['patient_id'],
        'operator_id': medico_scores['operator_id'],
        'analysis_id':medico_scores['analysis_id'],
        'file_area_code': medico_scores['file_area_code'],
        'rating_operator': medico_scores['rating_operator'],
        'profile_scanner_brand': medico_scores['profile_scanner_brand']

    })

    # Combinar los resultados del algoritmo con los del médico usando patient_id y file_area_code
    combined_df = pd.merge(algorithm_df, medico_df, on=['analysis_id','file_area_code']) #'patient_id',

    #calcular_metricas(combined_df['rating_operator'].values, combined_df['score'].values)

    # Matriz de confusión para los scores
    #confusion = confusion_matrix(combined_df['rating_operator'], combined_df['score'], normalize='true')

    # Crear el video_id combinando las columnas en ambos DataFrames
    medico_df['video_id'] = medico_df['analysis_id'].astype(str) + '_' + medico_df['file_area_code'].astype(str) #medico_df['patient_id'].astype(str) + '_'
    algorithm_df['video_id'] = algorithm_df['analysis_id'].astype(str) + '_' + algorithm_df['file_area_code'].astype(str) #algorithm_df['patient_id'].astype(str) + '_' +

    # Extraer los video_ids de cada DataFrame
    videos_medico = medico_df['video_id']
    videos_procesados = algorithm_df['video_id']

    # Encontrar los videos que están en las opiniones de médicos pero no en los procesados
    videos_faltantes = videos_medico[~videos_medico.isin(videos_procesados)]

    # Mostrar el listado de videos faltantes
    print("Videos que faltan por procesar:")
    print(videos_faltantes)

    # # Etiquetas para la matriz de confusión (1, 2, 3 son los scores)
    # labels = ['0','1', '2', '3']
    #
    # # Mostrar matriz de confusión global
    # plot_confusion_matrix(confusion, labels, title='Confusion Matrix v4 - TOTAL')
    #
    # # Obtener matriz de confusión por marca de escáner
    # scanner_brands = combined_df['profile_scanner_brand'].unique()
    # for brand in scanner_brands:
    #     brand_df = combined_df[combined_df['profile_scanner_brand'] == brand]
    #     brand_confusion = confusion_matrix(brand_df['rating_operator'], brand_df['score'], normalize='true')
    #     print(f"Matriz de Confusión para {brand}")
    #     plot_confusion_matrix(brand_confusion, labels, title=f'Confusion Matrix for {brand}')
    #
    # # Obtener matriz de confusión por operador
    # operators = combined_df['operator_id'].unique()
    # for op in operators:
    #     op_df = combined_df[combined_df['operator_id'] == op]
    #     op_confusion = confusion_matrix(op_df['rating_operator'], op_df['score'], normalize='true')
    #     print(f"Matriz de Confusión para {op}")
    #     plot_confusion_matrix(op_confusion, labels, title=f'Confusion Matrix for {op}')
    #
    # # Reporte completo para los puntajes
    # print("Classification Report - Score Comparison")
    # print(classification_report(combined_df['rating_operator'], combined_df['score']))
    # print('Test')
