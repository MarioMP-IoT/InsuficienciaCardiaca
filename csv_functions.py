import os
import csv
import glob
def create_csv_database(MANUAL=0, path=None):
    """Auxiliar function to generate a csv database including the results of the massive processing execution.
        There is the option to generate the 'Manual' database ( with doctor's view) or 'Automatic' database (with Ultracov's view)"""

    if MANUAL: #MANUAL CASE
        targetPattern = r"C:\ULTRACOV_STUDY_DATA\*\*.csv"
        # targetPattern = r"C:\ULTRACOV_DATA\PuertaDelHierro_31-05-2021\*\*.csv"


        output_file = '0_manual_data.csv'
    else: #AUTO CASE
        targetPattern = path + '\\*.csv'
        output_file = '0_auto_data_ai.csv'



    files_list = glob.glob(targetPattern)

    #output_path = '.\\process_output\\'
    output_path = path

    titles = ['exam','region','name','alines', 'blines', 'confluent -', 'confluent +', 'effusion', 'consolidation -', 'consolidation +', '(blin)', '(consol)', 'SCORE']
    # statistics = np.zeros(len(titles), dtype=int)

    with open(output_path +'\\'+ output_file, "w", newline='') as f:
        writer = csv.writer(f, delimiter=';')
        writer.writerow(titles)

        for file_directory in files_list:
            directory, filename = os.path.split(file_directory)

            if not filename== '0_manual_data.csv' and not filename=='0_auto_data_ai.csv' and not filename=='0_general_data.csv':

                blin=0
                consol=0
                data_row=[]
                # if MANUAL:
                #     medical_id=1#TODO: en un futuro el medical id debera ser introducido al actualizar la tabla desde la pagina web
                #
                #     mysql_row = [medical_id]
                # else:
                #     mysql_row = [sw_v, run_id]
                with open(directory+'\\'+filename, 'r') as read_obj:
                    line_count=0
                    csv_reader = csv.reader(read_obj, delimiter=';')
                    for row in csv_reader:
                        if line_count==1:
                            data_row=row#la segunda fila es la que tiene los datos
                        line_count+=1
                if MANUAL:

                    name = filename[0:-4]
                else:
                    name = filename[0:-9]
                name_split = name.split('_')
                exam = name_split[0]
                region = name_split[1]
                new_row = [exam, region, name]
                #Añado campos de simplificacion blin y consol TODO podria simplificarse si se añaden estas columnas en la creación del csv auto individual
                if int(data_row[1]) or int(data_row[2]) or int(data_row[3]):
                    blin=1
                if int(data_row[5]) or int(data_row[6]):
                    consol=1
                score=get_video_score(data_row)
                data_row.extend([blin, consol, score])
                new_row.extend(data_row) #añado datos a la fila nueva
                writer.writerow(new_row)

def get_video_score(data_row):
    """It calculates the score of an adquisition based on the defined protocol of Ultracov.
        - 3 points: Consolidation or preural effusion.
        - 2 points: Confluent B lines > 50% of the pleura.
        - 1 point: Isolated or confluent < 50% B lines."""

    #
    # Irregular pleural lines and focal B lines: 1 point;
    # Confluent B lines (<50%): 2 points;
    # Confluent B lines (>50%): 3 points;
    # Subpleural or lobar consolidation or pleural effusion: 3 points
    score = 0
    # Estructura de data row -> 'alines', 'blines', 'confluent -', 'confluent +', 'effusion', 'consolidation -', 'consolidation +'

    # me quedo con el peor caso de cada video
    # 3 ptos derrame o consolidación
    if int(data_row[3]) or int(data_row[4]) or int(data_row[5]) or int(data_row[6]):
        score = 3
    # 2 ptos confluent >50%
    elif int(data_row[2]):  # int(data_row[3]):
        score = 2
    # 1 pto linea B aislada o confluent <50%
    elif int(data_row[1]):  # or int(data_row[2]):
        score = 1

    return score
