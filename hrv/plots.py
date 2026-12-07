import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from matplotlib.patches import Ellipse
from typing import Dict

REFERENCE_MODE = 975
HISTOGRAM_LOWER_LIMIT = 400
HISTOGRAM_UPPER_LIMIT = 1300
HISTOGRAM_STEP = 50
HISTOGRAM_PARAMETERS = range(HISTOGRAM_LOWER_LIMIT,
                             HISTOGRAM_UPPER_LIMIT,
                             HISTOGRAM_STEP)

def draw_histogram(path, filtered_data):
    """ """
    plt.figure(figsize=(20, 8))
    plt.hist(filtered_data, bins=HISTOGRAM_PARAMETERS)
    plt.savefig(path)
    plt.close()
    return


def draw_autocorrelation(path, filtered_data, mean):
    """ """
    plt.figure(figsize=(60, 30))
    x = np.asarray(filtered_data, dtype=float)
    x = x - mean
    acf = np.correlate(x, x, mode="full")[len(x) - 1:] / np.sum(x**2)
    plt.stem(range(129), acf[:129]) # 129?? const??
    plt.savefig(path)
    plt.close()
    print("Автокорреляция, сдвиг 1: ", np.round(acf[1], 2))
    return


def draw_scatter(path, filtered_data):
    """ """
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
    center = np.array([REFERENCE_MODE, REFERENCE_MODE])

    ellipse = Ellipse(
        xy=center, width=300, height=110, edgecolor="r", fc="None", ls="solid", lw=3, angle=45
    )

    ax.add_patch(ellipse)
    plt.savefig(path)
    plt.close()
    return


def draw_rhythmogram(path, time_axis, filtered_data_series):
    plt.figure(figsize=(20, 8))
    plt.scatter(time_axis, filtered_data_series)
    plt.plot(time_axis, filtered_data_series)
    plt.title("Кардиоритмограмма")
    plt.savefig(path)
    plt.close()
    return


from scipy.interpolate import CubicSpline
def draw_pulsogram(path, time_axis, filtered_data_series):
    xnew = np.arange(0, time_axis[len(time_axis) - 1], 3)
    f2 = CubicSpline(time_axis, filtered_data_series)
    ynew = f2(xnew)

    plt.figure(figsize=(20, 8))
    plt.plot(xnew, ynew)
    plt.scatter(xnew, ynew)
    plt.title("Пульсограмма")
    plt.savefig(path)
    plt.close()
    return


def draw_spectrum(path, cuttedData, fDataNormalised):
    plt.figure(figsize=(20, 8))
    plt.plot(cuttedData, fDataNormalised)
    plt.savefig(path)
    plt.close()
    return



def make_output_path(sample_id: str, output_dir: str) -> Dict:
    """ """
    histogram_path = os.path.join(output_dir, f"hrv_hist_{sample_id}.png")
    autocorrelation_path = os.path.join(output_dir, f"hrv_acf_{sample_id}.png")
    scatter_path = os.path.join(output_dir, f"hrv_scatter_{sample_id}.png")
    rhythmogram_path = os.path.join(output_dir, f"hrv_rhythmogram_{sample_id}.png")
    pulsogram_path = os.path.join(output_dir, f"hrv_pulsogram_{sample_id}.png")
    spectrum_path = os.path.join(output_dir, f"hrv_spectrum_{sample_id}.png")

    return {"histogram_path": histogram_path, 
            "autocorrelation_path": autocorrelation_path,
            "scatter_path": scatter_path,
            "rhythmogram_path": rhythmogram_path,
            "pulsogram_path": pulsogram_path,
            "spectrum_path": spectrum_path}





def make_plots(descriprive_metrics: Dict,
               fourier_transform_results: Dict,
               fourier_axis: Dict,
               sample_id: str,
               filtered_data,
               output_dir: str) -> None:
    """ """

    paths = make_output_path(sample_id, output_dir)
    draw_histogram(paths["histogram_path"], filtered_data)
    draw_autocorrelation(paths["autocorrelation_path"], filtered_data, descriprive_metrics["mean"])
    draw_scatter(paths["scatter_path"], filtered_data)
    draw_pulsogram(paths["pulsogram_path"], fourier_axis["time_axis"], fourier_axis["filtered_data_series"])
    draw_rhythmogram(paths["rhythmogram_path"], fourier_axis["time_axis"], fourier_axis["filtered_data_series"])
    draw_spectrum(paths["spectrum_path"], fourier_transform_results["cuttedData"], fourier_transform_results["fDataNormalised"])
    return