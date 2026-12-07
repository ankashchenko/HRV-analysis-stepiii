import pandas as pd
import numpy as np
import math
import matplotlib
import os

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline
import nolds

INPUT_DIR="./hrv/data"
UPPER_RANGE = 2000
LOWER_RANGE = 300
DECIMAL_PLACES = 2
REFERENCE_MODE = 975
RELATIVE_DEVIATION_THRESHOLD = 0.2


HISTOGRAM_LOWER_LIMIT = 400
HISTOGRAM_UPPER_LIMIT = 1300
HISTOGRAM_STEP = 50
HISTOGRAM_PARAMETERS = range(HISTOGRAM_LOWER_LIMIT,
                             HISTOGRAM_UPPER_LIMIT,
                             HISTOGRAM_STEP)


# read input

def load_data(sample_id):
    sample_data_path = os.path.join("hrv", "data", f"{sample_id}.csv") # INPUT_DIR
    # print(sample_data_path)
    try:
        with open(sample_data_path, "r") as input_file:
            INITIAL_VALUES = input_file.readlines()
            accepted_values = [int(value.strip()) for value in INITIAL_VALUES
                                    if (int(value.strip()) <= UPPER_RANGE) and
                                        (int(value.strip()) >= LOWER_RANGE)]
            
            INITIAL_LENGTH = len(INITIAL_VALUES)
            ACCEPTED_VALUES_LENGTH = len(accepted_values)
    except:
        print("Не удалось прочитать файл", sample_data_path)

    print("Прочитано интервалов: ", INITIAL_LENGTH)
    print("Удалено выбросов: ", INITIAL_LENGTH - ACCEPTED_VALUES_LENGTH)

    filtered = [accepted_values[0]]
    ACCEPTED_VALUES_LENGTH = len(accepted_values)
    for i in range(1, len(accepted_values)):
        if abs(accepted_values[i] - filtered[-1]) / filtered[-1] < RELATIVE_DEVIATION_THRESHOLD:
                    filtered.append(accepted_values[i])
    
    FILTERED_VALUES_LENGTH = len(filtered)
    print("Удалено экстрасистол: ", ACCEPTED_VALUES_LENGTH - FILTERED_VALUES_LENGTH)
    return filtered


def time_domain(filtered):
    MEAN = np.round(np.mean(filtered), DECIMAL_PLACES)
    print("Среднее значение: ", MEAN)

    SDNN = np.round(np.std(filtered, ddof=1), DECIMAL_PLACES)
    print("Среднеквадратическое отклонение SDNN: ", SDNN)

    CV = np.round((SDNN / MEAN * 100), DECIMAL_PLACES)
    print("Коэффициент вариации: ", CV, "%")

    RMSSD = np.round(np.sqrt(np.mean(np.diff(filtered)**2)), DECIMAL_PLACES)
    print("Среднеквадратическая разностная характеристика RMSSD: ", RMSSD)


    return MEAN, SDNN, CV, RMSSD



def data_prepare(filtered):
    y = filtered
    x = []
    currentTimeStamp = 0
    for record in y:
        x.append(currentTimeStamp / 1000)
        currentTimeStamp += record
    return x


def fuorier_transform(x, y):
    fData = np.fft.fft((y - y.mean()) / y.max())
    frequency = np.fft.fftfreq(y.shape[-1])
    cuttedData = frequency[0 : len(frequency) // 2]
    fDataFiltered = fData[0 : len(fData) // 2]
    fDataNormalised = 2 * np.abs(np.power(fDataFiltered, 2))
    return fData, frequency, cuttedData, fDataNormalised



def spectrum_domain(sample_id, filtered):
    from draw_plots import draw_histogram
    histogram_data = draw_histogram(sample_id, filtered)

    Am0 = max(histogram_data[0]) / len(filtered) * 100
    print("Амплитуда моды: ", np.round(Am0, 4))
    print("Мода: ", REFERENCE_MODE)

    MxDMn = 0

    for interval in histogram_data[0]:
        if interval != 0:
            MxDMn += 50
    print("Вариационный размах: ", np.round(MxDMn, 2))

    IN = Am0 / (2 * REFERENCE_MODE * MxDMn) * 1000000
    print("Индекс напряжения регуляторных систем: ", np.round(IN, 2))
    return Am0, MxDMn, np.round(IN, 2)


from draw_plots import draw_autocorrelation, draw_scatter, draw_rhythmogram, draw_rhythmogram, draw_pulsogram, draw_spectrum
def make_plots(sample_id, filtered, MEAN):
    
    draw_autocorrelation(sample_id, filtered, MEAN)
    draw_scatter(sample_id, filtered)


def make_preprocced_data_plots(sample_id, x, y):
    draw_rhythmogram(sample_id, y, x)
    draw_pulsogram(sample_id, x, y)

    fData, frequency, cuttedData, fDataNormalised = fuorier_transform(x, y)
    draw_spectrum(sample_id, cuttedData, fDataNormalised)
    return fData, frequency


def frequency_domain(fData, frequency, filtered):
    data = np.abs(np.power(fData, 2))
    # high frequency
    hf = 0
    for i in range(0, len(frequency)):
        if frequency[i] >= 0.15 and frequency[i] < 0.4:
            hf += data[i]
    # low frequency
    lf = 0
    for i in range(0, len(frequency)):
        if frequency[i] >= 0.04 and frequency[i] < 0.15:
            lf += data[i]
    # very low frequency
    vlf = 0
    for i in range(0, len(frequency)):
        if frequency[i] >= 0.015 and frequency[i] < 0.04:
            vlf += data[i]
    # ultra low frequency
    ulf = 0
    for i in range(0, len(frequency)):
        if frequency[i] >= 0 and frequency[i] <= 0.015:
            ulf += data[i]

    all = hf + lf + vlf + ulf
    print(np.round(all, 2))

    print("Высокочастотный диапазон: ", np.round(hf / all, 2))
    print("Низкочастотный диапазон: ", np.round(lf / all, 2))
    print("Очень низкочастотный диапазон: ", np.round(vlf / all, 2))
    print("Ультра низкочастотный компонент: ", np.round(ulf / all, 2))

    print("Индекс централизации: ", np.round((vlf + lf) / hf, 2))
    print("Индекс вагосимпатического взаимодействия: ", np.round(lf / hf, 2))
    print("Индекс активации подкорковых нервных центров: ", np.round(lf / vlf, 2))

    herstIndex = nolds.hurst_rs(filtered, fit="poly")
    print("Индекс Херста: ", np.round(herstIndex, 2))

    fluctuation = nolds.dfa(filtered)

    print("Показатель флуктуации a", np.round(fluctuation, 2))
    stress_index = lf / hf
    return np.round(stress_index, 2), np.round(herstIndex, 2)


def classify_state(SDNN, IN):
    if SDNN < 70:
        state = "сниженная вариабельность"
    elif SDNN < 100:
        state = "нормальная вариабельность"
    else:
        state = "повышенная вариабельность"

    if IN > 35:
        state = state + ", напряжение"
    elif IN < 30:
        state = state + ", расслабление"
    print("Состояние: ", state)

    return state

    


def analyze_sample(sample_id, file_path):

    # 1. Загрузка и фильтрация
    filtered_data = load_data(sample_id)

    # 2. Временные показатели
    #time_metrics = time_domain(filtered_data)
    MEAN, SDNN, CV, RMSSD = time_domain(filtered_data)

    # 3. Графики
    make_plots(sample_id, filtered_data, MEAN)
    x = data_prepare(filtered_data)
    raw_data = pd.DataFrame(filtered_data)
    y = raw_data[0]

    fData, frequency = make_preprocced_data_plots(sample_id, x, y)
    Am0, MxDMn, IN = spectrum_domain(sample_id, filtered_data)
    lf_hf, herstIndex = frequency_domain(fData, frequency, filtered_data)
    # 4. Классификация
    state = classify_state(
        SDNN, IN
    )
    return sample_id, MEAN, SDNN, RMSSD, IN, lf_hf, herstIndex, state


samples = ['subject_01', 'subject_02', 'subject_03', 'subject_04']

def main():
    results = []

    for sample_id in samples:
        # print(sample_id)
        file_path=os.path.join(INPUT_DIR, f"{sample_id}.csv")
        print("=====", file_path, "=====")

        try:
            result = analyze_sample(sample_id, file_path)
            results.append(result)
            
        except Exception as error:
            #print("Ошибка анализа:", error)
            continue

        
    summary = pd.DataFrame(results, columns=["subject", "mean", "sdnn",
                                           "rmssd", "stress_index",
                                           "lf_hf", "hurst", 'state'])
    summary.to_csv("output/hrv_summary.csv", index=False)
    print("=====  Сводка  =====")
    print(summary.to_string())


if __name__ == "__main__":
    main()