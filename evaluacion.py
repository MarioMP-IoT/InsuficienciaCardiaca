import pandas as pd
import os
import glob
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_score, recall_score, cohen_kappa_score, confusion_matrix, accuracy_score

# --- RUTAS DEFINIDAS ---
DIR_MEDICO_ROOT = r'C:\Compartida admin\Clinical_Trial_2025\Pacientes'
DIR_AUTO = r'C:\Users\Mario\Desktop\DEVELOPMENT\InsuficienciaCardiaca\batch\output_v1\video_results_2pred_vTest100'
RUTA_SALIDA = r'C:\Users\Mario\Desktop\DEVELOPMENT\InsuficienciaCardiaca\batch\output_test\video_results_Mindray_2pred\master_comparison.csv'

def indexar_archivos_medico(root_path):
    """ Mapea ID -> Ruta del archivo label recursivamente """
    print(f"Indexando archivos en: {root_path} ...")
    mapa = {}
    # Busca en subcarpetas (Pacientes/1, Pacientes/2, etc.)
    for f in glob.glob(os.path.join(root_path, "**", "*_labels.csv"), recursive=True):
        id_base = os.path.basename(f).replace('_labels.csv', '')
        mapa[id_base] = f
    print(f"-> Archivos médicos encontrados: {len(mapa)}")
    return mapa


def evaluar_algoritmo():
    mapa_medico = indexar_archivos_medico(DIR_MEDICO_ROOT)
    archivos_auto = glob.glob(os.path.join(DIR_AUTO, "*_auto.csv"))

    # Estructura para acumular resultados
    # Claves: Nombre del reporte. Valores: listas de verdad y predicción
    resultados = {
        'A-lines': {'true': [], 'pred': []},
        'Pleural Effusion': {'true': [], 'pred': []},

        # Agregados
        'Total B-lines': {'true': [], 'pred': []},
        'Total Consolidation': {'true': [], 'pred': []},

        # Individuales B-Lines
        'B-Iso (blines)': {'true': [], 'pred': []},
        'B <50% (conf -)': {'true': [], 'pred': []},
        'B >50% (conf +)': {'true': [], 'pred': []}
    }

    print(f"Procesando {len(archivos_auto)} archivos automáticos...")
    print("-" * 60)

    count = 0

    for f_auto in archivos_auto:
        id_base = os.path.basename(f_auto).replace('_auto.csv', '')

        # Verificar si existe par médico
        if id_base not in mapa_medico:
            continue

        path_medico = mapa_medico[id_base]

        try:
            # Cargar CSVs
            df_auto = pd.read_csv(f_auto, sep=';')
            df_doc = pd.read_csv(path_medico, sep=',')

            # Sincronizar longitud (cortar al más corto)
            min_len = min(len(df_auto), len(df_doc))
            df_auto = df_auto.iloc[:min_len]
            df_doc = df_doc.iloc[:min_len]

            # --- PREPARACIÓN DE DATOS ---
            # Nos aseguramos de que sean enteros.
            # NO tocamos la columna 'Doctor', accedemos directo a las columnas numéricas.

            # 1. Variables Automáticas (0/1)
            auto_alines = df_auto['alines'].astype(int)
            auto_effusion = df_auto['effusion'].astype(int)
            auto_b_iso = df_auto['blines'].astype(int)
            auto_b_conf_min = df_auto['confluent -'].astype(int)
            auto_b_conf_plus = df_auto['confluent +'].astype(int)
            auto_cons_min = df_auto['consolidation -'].astype(int)
            auto_cons_plus = df_auto['consolidation +'].astype(int)

            # 2. Variables Médico (0/1)
            doc_alines = df_doc['A-lines'].astype(int)
            doc_effusion = df_doc['Pleural effusion'].astype(int)
            doc_b_iso = df_doc['B-lines Isolated'].astype(int)
            doc_b_less50 = df_doc['B-lines < 50%'].astype(int)
            doc_b_more50 = df_doc['B-lines > 50%'].astype(int)
            doc_cons = df_doc['Consolidation'].astype(int)  # Asumo que esta es única

            # --- CÁLCULO DE AGREGADOS (OR Lógico) ---
            # Total B-Lines
            # Auto: Cualquiera de las 3 columnas
            pred_total_b = (auto_b_iso | auto_b_conf_min | auto_b_conf_plus)
            # Medico: Cualquiera de las 3 columnas
            true_total_b = (doc_b_iso | doc_b_less50 | doc_b_more50)

            # Total Consolidation
            pred_total_cons = (auto_cons_min | auto_cons_plus)
            true_total_cons = doc_cons

            # --- ACUMULACIÓN DE DATOS ---

            # 1. Simples
            resultados['A-lines']['true'].extend(doc_alines)
            resultados['A-lines']['pred'].extend(auto_alines)

            resultados['Pleural Effusion']['true'].extend(doc_effusion)
            resultados['Pleural Effusion']['pred'].extend(auto_effusion)

            # 2. Agregados
            resultados['Total B-lines']['true'].extend(true_total_b)
            resultados['Total B-lines']['pred'].extend(pred_total_b)

            resultados['Total Consolidation']['true'].extend(true_total_cons)
            resultados['Total Consolidation']['pred'].extend(pred_total_cons)

            # 3. Individuales B-Lines
            resultados['B-Iso (blines)']['true'].extend(doc_b_iso)
            resultados['B-Iso (blines)']['pred'].extend(auto_b_iso)

            resultados['B <50% (conf -)']['true'].extend(doc_b_less50)
            resultados['B <50% (conf -)']['pred'].extend(auto_b_conf_min)

            resultados['B >50% (conf +)']['true'].extend(doc_b_more50)
            resultados['B >50% (conf +)']['pred'].extend(auto_b_conf_plus)

            count += 1

        except KeyError as e:
            print(f"❌ Error en {id_base}: Falta columna {e}")
        except Exception as e:
            print(f"❌ Error inesperado en {id_base}: {e}")

    # --- REPORTE ---
    print("\n" + "=" * 90)
    print(f"RESULTADOS FINALES (Videos analizados: {count})")
    print("=" * 90)

    headers = f"{'Métrica':<20} | {'Prec.':<7} | {'Recall':<7} | {'Kappa':<7} | {'Acc.':<7} | {'TP':<5} {'FP':<5} {'FN':<5} {'TN':<5}"
    print(headers)
    print("-" * len(headers))

    for nombre, datos in resultados.items():
        y_true = datos['true']
        y_pred = datos['pred']

        if not y_true:
            print(f"{nombre:<20} | Sin datos")
            continue

        # Cálculos
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        try:
            kappa = cohen_kappa_score(y_true, y_pred)
        except:
            kappa = 0

        # Matriz de confusión forzada a 2x2
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        print(
            f"{nombre:<20} | {prec:.3f}   | {rec:.3f}   | {kappa:.3f}   | {acc:.3f}   | {tp:<5} {fp:<5} {fn:<5} {tn:<5}")

    print("-" * len(headers))


def evaluar_algoritmo_v2():
    """
    Versión 2: Compara archivos individuales _auto.csv contra un archivo único del médico.
    """
    csv_maestro_medico=r'C:\Users\Mario\Desktop\DEVELOPMENT\InsuficienciaCardiaca\Etiquetado videos insuficiencia cardíaca (respuestas) - Analisis_Final.csv'
    # 1. Cargar el CSV maestro del médico

    # Nota: He ajustado los nombres de las columnas según tu descripción
    try:
        df_medico_full = pd.read_csv(csv_maestro_medico, sep=';')
        # Limpiamos espacios en los nombres de columnas por si acaso
        df_medico_full.columns = df_medico_full.columns.str.strip()
    except Exception as e:
        print(f"❌ Error al cargar el CSV maestro: {e}")
        return

    # Agrupamos por 'ID video' para acceder rápido a los frames de cada video
    # Esto crea un diccionario donde la clave es el ID y el valor es el trozo de DF
    mapa_medico = {str(id_vid): group for id_vid, group in df_medico_full.groupby('ID video')}

    archivos_auto = glob.glob(os.path.join(DIR_AUTO, "*_auto.csv"))

    resultados = {
        'A-lines': {'true': [], 'pred': []},
        'Pleural Effusion': {'true': [], 'pred': []},
        'Total B-lines': {'true': [], 'pred': []},
        'Total Consolidation': {'true': [], 'pred': []},
        'B-Iso (blines)': {'true': [], 'pred': []},
        'B <50% (conf -)': {'true': [], 'pred': []},
        'B >50% (conf +)': {'true': [], 'pred': []}
    }

    print(f"Procesando {len(archivos_auto)} archivos automáticos contra el maestro...")
    print("-" * 60)

    count = 0

    for f_auto in archivos_auto:
        # Extraemos el ID del nombre del archivo: "ID123_auto.csv" -> "ID123"
        id_base = os.path.basename(f_auto).replace('_auto.csv', '')

        if id_base not in mapa_medico:
            # Opcional: print(f"⚠️ ID {id_base} no encontrado en el CSV del médico.")
            continue

        try:
            df_auto = pd.read_csv(f_auto, sep=';')
            df_doc = mapa_medico[id_base]

            # Sincronizar longitud
            min_len = min(len(df_auto), len(df_doc))
            df_auto = df_auto.iloc[:min_len]
            df_doc = df_doc.iloc[:min_len]

            # --- EXTRACCIÓN DE DATOS (MÉDICO) ---
            # Columnas Médico: Usuario, ID video, Sin artefactos, Lineas A, Lineas Z,
            # B aisladas, B <50%, B >50%, Derrame, Consolidacion
            doc_alines = df_doc['Lineas A'].astype(int)
            doc_effusion = df_doc['Derrame'].astype(int)
            doc_b_iso = df_doc['B aisladas'].astype(int)
            doc_b_less50 = df_doc['B <50%'].astype(int)
            doc_b_more50 = df_doc['B >50%'].astype(int)
            doc_cons = df_doc['Consolidacion'].astype(int)

            # --- EXTRACCIÓN DE DATOS (AUTO) ---
            auto_alines = df_auto['alines'].astype(int)
            auto_effusion = df_auto['effusion'].astype(int)
            auto_b_iso = df_auto['blines'].astype(int)
            auto_b_conf_min = df_auto['confluent -'].astype(int)
            auto_b_conf_plus = df_auto['confluent +'].astype(int)
            auto_cons_min = df_auto['consolidation -'].astype(int)
            auto_cons_plus = df_auto['consolidation +'].astype(int)

            # --- AGREGADOS ---
            pred_total_b = (auto_b_iso | auto_b_conf_min | auto_b_conf_plus)
            true_total_b = (doc_b_iso | doc_b_less50 | doc_b_more50)

            pred_total_cons = (auto_cons_min | auto_cons_plus)
            true_total_cons = doc_cons

            # --- ACUMULAR ---
            # Simples
            resultados['A-lines']['true'].extend(doc_alines)
            resultados['A-lines']['pred'].extend(auto_alines)
            resultados['Pleural Effusion']['true'].extend(doc_effusion)
            resultados['Pleural Effusion']['pred'].extend(auto_effusion)
            # Agregados
            resultados['Total B-lines']['true'].extend(true_total_b)
            resultados['Total B-lines']['pred'].extend(pred_total_b)
            resultados['Total Consolidation']['true'].extend(true_total_cons)
            resultados['Total Consolidation']['pred'].extend(pred_total_cons)
            # Individuales B
            resultados['B-Iso (blines)']['true'].extend(doc_b_iso)
            resultados['B-Iso (blines)']['pred'].extend(auto_b_iso)
            resultados['B <50% (conf -)']['true'].extend(doc_b_less50)
            resultados['B <50% (conf -)']['pred'].extend(auto_b_conf_min)
            resultados['B >50% (conf +)']['true'].extend(doc_b_more50)
            resultados['B >50% (conf +)']['pred'].extend(auto_b_conf_plus)

            count += 1

        except Exception as e:
            print(f"❌ Error procesando {id_base}: {e}")

    # --- REPORTE  ---
    print("\n" + "=" * 95)
    print(f"REPORT: AI vs DOCTOR (Maestro) | Videos: {count}")
    print("=" * 95)
    headers = f"{'Métrica':<20} | {'Prec.':<7} | {'Recall':<7} | {'Kappa':<7} | {'Acc.':<7} | {'TP':<5} {'FP':<5} {'FN':<5} {'TN':<5}"
    print(headers)
    print("-" * len(headers))

    for nombre, datos in resultados.items():
        y_true, y_pred = datos['true'], datos['pred']
        if not y_true: continue

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred) if len(set(y_true)) > 1 else 0

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        print(
            f"{nombre:<20} | {prec:.3f}   | {rec:.3f}   | {kappa:.3f}   | {acc:.3f}   | {tp:<5} {fp:<5} {fn:<5} {tn:<5}")


def evaluar_algoritmo_v3():
    """
    Versión 3: Compara archivos individuales _auto.csv contra un archivo único del médico.
    Ajuste: Si el algoritmo detecta consolidación, se anulan las líneas B para igualar el criterio médico.
    """
    csv_maestro_medico = r'C:\Users\Mario\Desktop\DEVELOPMENT\InsuficienciaCardiaca\Etiquetado videos insuficiencia cardíaca (respuestas) - Analisis_Final.csv'

    try:
        # Cargamos el maestro con el separador correspondiente
        df_medico_full = pd.read_csv(csv_maestro_medico, sep=';')
        df_medico_full.columns = df_medico_full.columns.str.strip()
    except Exception as e:
        print(f"❌ Error al cargar el CSV maestro: {e}")
        return

    # Agrupamos por 'ID video' para acceso rápido
    mapa_medico = {str(id_vid): group for id_vid, group in df_medico_full.groupby('ID video')}
    archivos_auto = glob.glob(os.path.join(DIR_AUTO, "*_auto.csv"))

    resultados = {
        'A-lines': {'true': [], 'pred': []},
        'Pleural Effusion': {'true': [], 'pred': []},
        'Total B-lines': {'true': [], 'pred': []},
        'Total Consolidation': {'true': [], 'pred': []},
        'B-Iso (blines)': {'true': [], 'pred': []},
        'B <50% (conf -)': {'true': [], 'pred': []},
        'B >50% (conf +)': {'true': [], 'pred': []}
    }

    print(f"Procesando {len(archivos_auto)} archivos contra maestro (Criterio: Consolidación excluye B-lines)...")
    print("-" * 95)

    count = 0

    for f_auto in archivos_auto:
        id_base = os.path.basename(f_auto).replace('_auto.csv', '')

        if id_base not in mapa_medico:
            continue

        try:
            df_auto = pd.read_csv(f_auto, sep=';')
            df_doc = mapa_medico[id_base]

            # Sincronizar longitud
            min_len = min(len(df_auto), len(df_doc))
            df_auto = df_auto.iloc[:min_len]
            df_doc = df_doc.iloc[:min_len]

            # --- EXTRACCIÓN DE DATOS (MÉDICO) ---
            doc_alines = df_doc['Lineas A'].astype(int).values
            doc_effusion = df_doc['Derrame'].astype(int).values
            doc_b_iso = df_doc['B aisladas'].astype(int).values
            doc_b_less50 = df_doc['B <50%'].astype(int).values
            doc_b_more50 = df_doc['B >50%'].astype(int).values
            doc_cons = df_doc['Consolidacion'].astype(int).values

            # --- EXTRACCIÓN DE DATOS (AUTO) ---
            auto_cons_min = df_auto['consolidation -'].astype(int).values
            auto_cons_plus = df_auto['consolidation +'].astype(int).values
            auto_cons_total = (auto_cons_min | auto_cons_plus)

            auto_b_iso = df_auto['blines'].astype(int).values
            auto_b_conf_min = df_auto['confluent -'].astype(int).values
            auto_b_conf_plus = df_auto['confluent +'].astype(int).values

            # --- AJUSTE DE CRITERIO (MÁSCARA DE EXCLUSIÓN) ---
            # Si hay consolidación auto, forzamos líneas B auto a 0
            mask_no_cons = (auto_cons_total == 0)

            auto_b_iso = auto_b_iso * mask_no_cons
            auto_b_conf_min = auto_b_conf_min * mask_no_cons
            auto_b_conf_plus = auto_b_conf_plus * mask_no_cons

            # Resto de columnas auto
            auto_alines = df_auto['alines'].astype(int).values
            auto_effusion = df_auto['effusion'].astype(int).values

            # --- CÁLCULO DE AGREGADOS ---
            pred_total_b = (auto_b_iso | auto_b_conf_min | auto_b_conf_plus)
            true_total_b = (doc_b_iso | doc_b_less50 | doc_b_more50)

            # --- ACUMULAR DATOS ---
            resultados['A-lines']['true'].extend(doc_alines)
            resultados['A-lines']['pred'].extend(auto_alines)

            resultados['Pleural Effusion']['true'].extend(doc_effusion)
            resultados['Pleural Effusion']['pred'].extend(auto_effusion)

            resultados['Total B-lines']['true'].extend(true_total_b)
            resultados['Total B-lines']['pred'].extend(pred_total_b)

            resultados['Total Consolidation']['true'].extend(doc_cons)
            resultados['Total Consolidation']['pred'].extend(auto_cons_total)

            resultados['B-Iso (blines)']['true'].extend(doc_b_iso)
            resultados['B-Iso (blines)']['pred'].extend(auto_b_iso)

            resultados['B <50% (conf -)']['true'].extend(doc_b_less50)
            resultados['B <50% (conf -)']['pred'].extend(auto_b_conf_min)

            resultados['B >50% (conf +)']['true'].extend(doc_b_more50)
            resultados['B >50% (conf +)']['pred'].extend(auto_b_conf_plus)

            count += 1

        except Exception as e:
            print(f"❌ Error procesando {id_base}: {e}")

    # --- REPORTE ESTADÍSTICO ---
    print("\n" + "=" * 95)
    print(f"REPORT: AI vs DOCTOR (Maestro con Ajuste de Consolidación) | Videos: {count}")
    print("=" * 95)
    headers = f"{'Métrica':<20} | {'Prec.':<7} | {'Recall':<7} | {'Kappa':<7} | {'Acc.':<7} | {'TP':<5} {'FP':<5} {'FN':<5} {'TN':<5}"
    print(headers)
    print("-" * len(headers))

    for nombre, datos in resultados.items():
        y_true, y_pred = datos['true'], datos['pred']
        if not y_true: continue

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred) if len(set(y_true)) > 1 else 0

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        print(
            f"{nombre:<20} | {prec:.3f}   | {rec:.3f}   | {kappa:.3f}   | {acc:.3f}   | {tp:<5} {fp:<5} {fn:<5} {tn:<5}")

    print("-" * 95)

def evaluar_consistencia_medico():
    # 1. Cargar Maestro (Criterio Actual)
    path_csv_maestro = r'C:\Users\Mario\Desktop\DEVELOPMENT\InsuficienciaCardiaca\Etiquetado videos insuficiencia cardíaca (respuestas) - Analisis_Final.csv'

    try:
        df_maestro = pd.read_csv(path_csv_maestro, sep=';')
        df_maestro.columns = df_maestro.columns.str.strip()
        mapa_maestro = {str(id_vid): group for id_vid, group in df_maestro.groupby('ID video')}
    except Exception as e:
        print(f"❌ Error al cargar el CSV maestro: {e}")
        return

    # 2. Buscar Labels Antiguos
    archivos_antiguos = glob.glob(os.path.join(DIR_MEDICO_ROOT, "**", "*_labels.csv"), recursive=True)

    resultados = {
        'A-lines': {'true': [], 'pred': []},
        'Pleural Effusion': {'true': [], 'pred': []},
        'Total B-lines': {'true': [], 'pred': []},
        'Total Consolidation': {'true': [], 'pred': []},
        'B-Iso (blines)': {'true': [], 'pred': []},
        'B <50% (conf -)': {'true': [], 'pred': []},
        'B >50% (conf +)': {'true': [], 'pred': []}
    }

    discrepancias_por_video = {}
    count = 0

    for f_old in archivos_antiguos:
        id_base = os.path.basename(f_old).replace('_labels.csv', '')
        if id_base not in mapa_maestro:
            continue

        try:
            df_old = pd.read_csv(f_old, sep=',')
            df_new = mapa_maestro[id_base]
            df_old.columns = df_old.columns.str.strip()

            min_len = min(len(df_old), len(df_new))

            # --- EXTRACCIÓN Y CONVERSIÓN A ARRAYS (.values) ---
            # Usamos .values para evitar el error de "identically-labeled Series"

            # NUEVO (MAESTRO)
            new_alines = df_new['Lineas A'].iloc[:min_len].astype(int).values
            new_effusion = df_new['Derrame'].iloc[:min_len].astype(int).values
            new_b_iso = df_new['B aisladas'].astype(int).iloc[:min_len].values
            new_b_less50 = df_new['B <50%'].astype(int).iloc[:min_len].values
            new_b_more50 = df_new['B >50%'].astype(int).iloc[:min_len].values
            new_cons = df_new['Consolidacion'].astype(int).iloc[:min_len].values

            # ANTIGUO (LABELS V1)
            old_alines = df_old['A-lines'].iloc[:min_len].astype(int).values
            old_effusion = df_old['Pleural effusion'].iloc[:min_len].astype(int).values
            old_b_iso = df_old['B-lines Isolated'].iloc[:min_len].astype(int).values
            old_b_less50 = df_old['B-lines < 50%'].iloc[:min_len].astype(int).values
            old_b_more50 = df_old['B-lines > 50%'].iloc[:min_len].astype(int).values
            old_cons = df_old['Consolidation'].iloc[:min_len].astype(int).values

            # --- AGREGADOS ---
            true_total_b = (new_b_iso | new_b_less50 | new_b_more50)
            old_total_b = (old_b_iso | old_b_less50 | old_b_more50)

            # --- ACUMULACIÓN ---
            resultados['A-lines']['true'].extend(new_alines);
            resultados['A-lines']['pred'].extend(old_alines)
            resultados['Pleural Effusion']['true'].extend(new_effusion);
            resultados['Pleural Effusion']['pred'].extend(old_effusion)
            resultados['Total B-lines']['true'].extend(true_total_b);
            resultados['Total B-lines']['pred'].extend(old_total_b)
            resultados['Total Consolidation']['true'].extend(new_cons);
            resultados['Total Consolidation']['pred'].extend(old_cons)
            resultados['B-Iso (blines)']['true'].extend(new_b_iso);
            resultados['B-Iso (blines)']['pred'].extend(old_b_iso)
            resultados['B <50% (conf -)']['true'].extend(new_b_less50);
            resultados['B <50% (conf -)']['pred'].extend(old_b_less50)
            resultados['B >50% (conf +)']['true'].extend(new_b_more50);
            resultados['B >50% (conf +)']['pred'].extend(old_b_more50)

            # Cálculo de discrepancia global (Cualquier cambio es un cambio)
            cambios = (new_alines != old_alines) | (true_total_b != old_total_b) | (new_cons != old_cons)
            discrepancias_por_video[id_base] = (np.sum(cambios) / min_len) * 100

            count += 1
        except Exception as e:
            print(f"❌ Error en {id_base}: {e}")

    # --- REPORTE DE MÉTRICAS (Igual que tu original) ---
    print("\n" + "=" * 95)
    print(f"ANÁLISIS DE CONSISTENCIA: MÉDICO NUEVO vs MÉDICO ANTIGUO | Videos: {count}")
    print("=" * 95)
    headers = f"{'Métrica':<20} | {'Prec.':<7} | {'Recall':<7} | {'Kappa':<7} | {'Acc.':<7} | {'TP':<5} {'FP':<5} {'FN':<5} {'TN':<5}"
    print(headers)
    print("-" * len(headers))

    total_cambiados = 0
    for nombre, datos in resultados.items():
        y_true, y_pred = datos['true'], datos['pred']
        if not y_true: continue

        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        kappa = cohen_kappa_score(y_true, y_pred) if len(set(y_true)) > 1 else 0
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        # Un video se considera "cambiado de opinión" si Acc < 1.0 (opcional para tu info)
        print(
            f"{nombre:<20} | {prec:.3f}   | {rec:.3f}   | {kappa:.3f}   | {acc:.3f}   | {tp:<5} {fp:<5} {fn:<5} {tn:<5}")

    # Porcentaje de videos con al menos un cambio
    vids_con_cambio = sum(1 for v in discrepancias_por_video.values() if v > 0)
    print(f"\nResumen: El médico ha cambiado de opinión en el {(vids_con_cambio / count) * 100 :.1f}% de los vídeos.")


def evaluar_consistencia_medico_v_video():
    # 1. Cargar Maestro (Criterio Actual)
    path_csv_maestro = r'C:\Users\Mario\Desktop\DEVELOPMENT\InsuficienciaCardiaca\Etiquetado videos insuficiencia cardíaca (respuestas) - Analisis_Final.csv'

    try:
        df_maestro = pd.read_csv(path_csv_maestro, sep=';')
        df_maestro.columns = df_maestro.columns.str.strip()
        mapa_maestro = {str(id_vid): group for id_vid, group in df_maestro.groupby('ID video')}
    except Exception as e:
        print(f"❌ Error al cargar el CSV maestro: {e}")
        return

    # 2. Buscar Labels Antiguos
    archivos_antiguos = glob.glob(os.path.join(DIR_MEDICO_ROOT, "**", "*_labels.csv"), recursive=True)

    # Estructuras para nivel de vídeo (binario: tiene o no tiene)
    resultados_video = {
        'A-lines': {'true': [], 'pred': []},
        'Pleural Effusion': {'true': [], 'pred': []},
        'Total B-lines': {'true': [], 'pred': []},
        'Total Consolidation': {'true': [], 'pred': []}
    }

    videos_con_cambio = 0
    count = 0

    for f_old in archivos_antiguos:
        id_base = os.path.basename(f_old).replace('_labels.csv', '')
        if id_base not in mapa_maestro:
            continue

        try:
            df_old = pd.read_csv(f_old, sep=',')
            df_new = mapa_maestro[id_base]
            df_old.columns = df_old.columns.str.strip()

            # --- DIAGNÓSTICO NIVEL VÍDEO (TRUE si hay al menos 1 frame positivo) ---
            # Maestro (Nuevo)
            v_new_alines = 1 if df_new['Lineas A'].sum() > 0 else 0
            v_new_effusion = 1 if df_new['Derrame'].sum() > 0 else 0
            v_new_blines = 1 if (df_new['B aisladas'].sum() + df_new['B <50%'].sum() + df_new[
                'B >50%'].sum()) > 0 else 0
            v_new_cons = 1 if df_new['Consolidacion'].sum() > 0 else 0

            # Antiguo (Viejo)
            v_old_alines = 1 if df_old['A-lines'].sum() > 0 else 0
            v_old_effusion = 1 if df_old['Pleural effusion'].sum() > 0 else 0
            v_old_blines = 1 if (df_old['B-lines Isolated'].sum() + df_old['B-lines < 50%'].sum() + df_old[
                'B-lines > 50%'].sum()) > 0 else 0
            v_old_cons = 1 if df_old['Consolidation'].sum() > 0 else 0

            # --- ACUMULAR ---
            resultados_video['A-lines']['true'].append(v_new_alines)
            resultados_video['A-lines']['pred'].append(v_old_alines)

            resultados_video['Pleural Effusion']['true'].append(v_new_effusion)
            resultados_video['Pleural Effusion']['pred'].append(v_old_effusion)

            resultados_video['Total B-lines']['true'].append(v_new_blines)
            resultados_video['Total B-lines']['pred'].append(v_old_blines)

            resultados_video['Total Consolidation']['true'].append(v_new_cons)
            resultados_video['Total Consolidation']['pred'].append(v_old_cons)

            # Verificar si el diagnóstico global del vídeo cambió en ALGO
            if (v_new_alines != v_old_alines or v_new_effusion != v_old_effusion or
                    v_new_blines != v_old_blines or v_new_cons != v_old_cons):
                videos_con_cambio += 1

            count += 1
        except Exception as e:
            print(f"❌ Error en {id_base}: {e}")

    # --- REPORTE ESTADÍSTICO TOTAL ---
    print("\n" + "=" * 95)
    print(f"REPORTE DE CONSISTENCIA GLOBAL A NIVEL DE VÍDEO")
    print("=" * 95)
    print(f"Total vídeos analizados: {count}")
    print(
        f"Vídeos donde el médico CAMBIÓ de diagnóstico: {videos_con_cambio} ({(videos_con_cambio / count) * 100 :.1f}%)")
    print("-" * 95)

    headers = f"{'Patología':<20} | {'Prec.':<7} | {'Recall':<7} | {'Kappa':<7} | {'Acc.':<7} | {'TP':<5} {'FP':<5} {'FN':<5} {'TN':<5}"
    print(headers)
    print("-" * len(headers))

    for nombre, datos in resultados_video.items():
        y_t, y_p = datos['true'], datos['pred']
        if not y_t: continue

        prec = precision_score(y_t, y_p, zero_division=0)
        rec = recall_score(y_t, y_p, zero_division=0)
        acc = accuracy_score(y_t, y_p)
        kappa = cohen_kappa_score(y_t, y_p) if len(set(y_t)) > 1 else 0

        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()

        print(
            f"{nombre:<20} | {prec:.3f}   | {rec:.3f}   | {kappa:.3f}   | {acc:.3f}   | {tp:<5} {fp:<5} {fn:<5} {tn:<5}")

    print("-" * len(headers))

def generar_csv_maestro():
    mapa_medico = indexar_archivos_medico(DIR_MEDICO_ROOT)
    archivos_auto = glob.glob(os.path.join(DIR_AUTO, "*_auto.csv"))

    print(f"Procesando {len(archivos_auto)} archivos para generar el Master CSV...")

    # Lista para guardar los DataFrames parciales de cada video
    lista_dfs = []

    count_ok = 0

    for f_auto in archivos_auto:
        id_base = os.path.basename(f_auto).replace('_auto.csv', '')

        # Verificar si existe par médico
        if id_base not in mapa_medico:
            continue

        path_medico = mapa_medico[id_base]

        try:
            # 1. Lectura robusta (separador automático y limpieza de espacios)
            df_auto = pd.read_csv(f_auto, sep=';')
            df_doc = pd.read_csv(path_medico, sep=';')

            # Limpiar nombres de columnas (quitar espacios invisibles)
            df_auto.columns = df_auto.columns.str.strip()
            df_doc.columns = df_doc.columns.str.strip()

            # 2. Sincronizar longitud (cortar al más corto)
            min_len = min(len(df_auto), len(df_doc))
            df_auto = df_auto.iloc[:min_len]
            df_doc = df_doc.iloc[:min_len]

            # 3. Construir el DataFrame combinado para este video
            # Usamos un diccionario para mapear tus columnas deseadas con los datos originales

            # Nota: Fusionamos las dos consolidaciones del auto en una sola columna como pediste
            consolidation_auto_combined = (df_auto['consolidation -'].fillna(0).astype(int) |
                                           df_auto['consolidation +'].fillna(0).astype(int))

            data_video = {
                'id_video': [id_base] * min_len,
                'doctor': df_doc['Doctor'],  # Mantenemos el string

                # Alines
                'alines': df_doc['A-lines'].fillna(0).astype(int),
                'alines_auto': df_auto['alines'].fillna(0).astype(int),

                # Blines
                'blines': df_doc['B-lines Isolated'].fillna(0).astype(int),
                'blines_auto': df_auto['blines'].fillna(0).astype(int),

                # Confluent - (< 50%)
                'confluent-': df_doc['B-lines < 50%'].fillna(0).astype(int),
                'confluent-_auto': df_auto['confluent -'].fillna(0).astype(int),

                # Confluent + (> 50%)
                'confluent+': df_doc['B-lines > 50%'].fillna(0).astype(int),
                'confluent+_auto': df_auto['confluent +'].fillna(0).astype(int),

                # Effusion
                'effusion': df_doc['Pleural effusion'].fillna(0).astype(int),
                'effusion_auto': df_auto['effusion'].fillna(0).astype(int),

                # Consolidation (Doc suele ser única, Auto eran 2 -> las combinamos)
                'consolidation': df_doc['Consolidation'].fillna(0).astype(int),
                'consolidation_auto': consolidation_auto_combined
            }

            # Crear DF temporal
            df_temp = pd.DataFrame(data_video)

            # Añadir a la lista
            lista_dfs.append(df_temp)
            count_ok += 1

        except KeyError as e:
            print(f"❌ Error en {id_base}: Falta columna {e}")
        except Exception as e:
            print(f"❌ Error procesando {id_base}: {e}")

    # 4. Concatenar todo y guardar
    if lista_dfs:
        print(f"\nUniendo datos de {count_ok} videos...")
        master_df = pd.concat(lista_dfs, ignore_index=True)

        print(f"Guardando CSV maestro en: {RUTA_SALIDA}")
        master_df.to_csv(RUTA_SALIDA, index=False)
        print("✅ ¡Proceso terminado con éxito!")
        print(f"   Total de filas generadas: {len(master_df)}")
    else:
        print("⚠️ No se generaron datos. Revisa las rutas.")
if __name__ == "__main__":
    evaluar_algoritmo_v2()
    #generar_csv_maestro()
    #evaluar_consistencia_medico()