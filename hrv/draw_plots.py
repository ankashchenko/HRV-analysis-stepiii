import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Ellipse


HISTOGRAM_LOWER_LIMIT = 400
HISTOGRAM_UPPER_LIMIT = 1300
HISTOGRAM_STEP = 50
HISTOGRAM_PARAMETERS = range(HISTOGRAM_LOWER_LIMIT,
                             HISTOGRAM_UPPER_LIMIT,
                             HISTOGRAM_STEP)






def draw_histogram(sample_id, filtered_data):
    OUTPUT_HISTOGRAM_PATH = os.path.join("output", sample_id, "hrv_hist.png")
    os.makedirs(os.path.join("output", sample_id), exist_ok=True)
    plt.figure(figsize=(20, 8))
    histogram_data = plt.hist(filtered_data, bins=HISTOGRAM_PARAMETERS)
    plt.savefig(OUTPUT_HISTOGRAM_PATH)
    plt.close()
    return histogram_data



def draw_autocorrelation(sample_id, filtered_data, MEAN):
    OUTPUT_AUTOCORRELATION_PATH = os.path.join("output", sample_id, "hrv_acf.png")
    os.makedirs(os.path.join("output", sample_id), exist_ok=True)
    plt.figure(figsize=(60, 30))
    x = np.asarray(filtered_data, dtype=float)
    x = x - MEAN
    acf = np.correlate(x, x, mode="full")[len(x) - 1:] / np.sum(x**2)
    plt.stem(range(129), acf[:129]) # 129?? const??
    plt.savefig(OUTPUT_AUTOCORRELATION_PATH)
    plt.close()
    print("Автокорреляция, сдвиг 1: ", np.round(acf[1], 2))
    return



def draw_scatter(sample_id, filtered_data):
    OUTPUT_SCATTERPLOT_PATH = os.path.join("output", sample_id, "hrv_scatter.png")
    os.makedirs(os.path.join("output", sample_id), exist_ok=True)
    x_data = filtered_data[:299]
    y_data = filtered_data[1:300]

    plt.figure(figsize=(20, 8))
    plt.xlim(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT)
    plt.ylim(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT)
    plt.scatter(x_data, y_data)

    x1 = range(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT, 1)
    y1 = range(HISTOGRAM_LOWER_LIMIT, HISTOGRAM_UPPER_LIMIT, 1)
    plt.plot(x1, y1)

    ax = plt.gca()

    center = np.array([975, 975])

    ellipse = Ellipse(
        xy=center, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig(OUTPUT_SCATTERPLOT_PATH)
    plt.close()
    return




def draw_rhythmogram(sample_id, y, x):
    OUTPUT_RHYTHMOGRAM = os.path.join("output", sample_id, "hrv_rhythmogram.png")
    os.makedirs(os.path.join("output", sample_id), exist_ok=True)
    # y = filtered_data
    # x = []
    # currentTimeStamp = 0

    # for record in y:
    #     x.append(currentTimeStamp / 1000)
    #     currentTimeStamp += record

    plt.figure(figsize=(20, 8))
    plt.scatter(x, y)
    plt.plot(x, y)
    plt.title("Кардиоритмограмма")
    plt.savefig(OUTPUT_RHYTHMOGRAM)
    plt.close()
    return

from scipy.interpolate import CubicSpline
def draw_pulsogram(sample_id, x, y):
    OUTPUT_PULSOGRAM = os.path.join("output", sample_id, "hrv_pulsogram.png")
    os.makedirs(os.path.join("output", sample_id), exist_ok=True)
    xnew = np.arange(0, x[len(x) - 1], 3)
    f2 = CubicSpline(x, y)
    ynew = f2(xnew)

    plt.figure(figsize=(20, 8))
    plt.plot(xnew, ynew)
    plt.scatter(xnew, ynew)
    plt.title("Пульсограмма")
    plt.savefig(OUTPUT_PULSOGRAM)
    plt.close()
    return



def draw_spectrum(sample_id, cuttedData, fDataNormalised):
    OUTPUT_SPECTRUM = os.path.join("output", sample_id, "hrv_spectrum.png")
    plt.figure(figsize=(20, 8))
    plt.plot(cuttedData, fDataNormalised)
    plt.savefig(OUTPUT_SPECTRUM)
    plt.close()
    return