"""Interval data manipulation"""

import numpy as np
from typing import List, Tuple, Dict
import pandas as pd

# filtration parameters
UPPER_RANGE = 2000
LOWER_RANGE = 300
RELATIVE_DEVIATION_THRESHOLD = 0.2



class IntervalProcessing:
    """
    Class for filtering RR intervals and calculating
    descriptive HRV metrics.

    Attributes:
        input_data (List[str]): Original RR intervals
            represented as strings.
    """
    def __init__(self, sample_id: str, input_data: List[float]) -> None:
        """
        Initialize the LoadInterval instance.

        Args:
            input_data: List of RR intervals in milliseconds.
                Values are expected to be strings.
        """
        self.input_data = input_data
        #self.sample_id = sample_id

    
    def filter_input(self) -> tuple[List[float], Dict]:
        """
        Filter intervals by physiological range and
        relative deviation from the previous accepted interval.

        The method removes:
            - Values outside the specified interval range.
            - Values with relative deviation greater than
              or equal to the specified threshold.

        Returns:
            List[float]: Filtered intervals in milliseconds.
            Dict: parameters of filtering for statistic.
        Raises:
            ValueError: If no intervals satisfy the range criteria.
            ValueError: If an input value cannot be converted to int.
        """
        accepted_values = [value for value in self.input_data
                            if (value <= UPPER_RANGE) and
                                (value >= LOWER_RANGE)]
        if not accepted_values:
            raise ValueError("No valid intervals found.")
        original_length = len(self.input_data)
        accepted_array_length = len(accepted_values)
        print("Прочитано интервалов: ", original_length)
        print("Удалено выбросов: ", original_length - accepted_array_length)

        filtered_data = [accepted_values[0]]
        for  i in range(1, len(accepted_values)):
            if abs(accepted_values[i] - filtered_data[-1]) / filtered_data[-1] < RELATIVE_DEVIATION_THRESHOLD:
                filtered_data.append(accepted_values[i])
        filtered_array_length = len(filtered_data)
        # print("Удалено экстрасистол: ", accepted_array_length - filtered_array_length)
        
        filtering_stats = {
        "original_length": original_length,
        "removed_outliers": original_length - accepted_array_length,
        "removed_extrasystoles": accepted_array_length - filtered_array_length,
        "filtered_length": filtered_array_length
        }
        
        return filtered_data, filtering_stats
 


    @staticmethod
    def generate_time_axis(filtered_data: List[float]) -> Tuple[List[float], List[float]]:
        """ """

        filtered_data_series = pd.Series(filtered_data)
        time_axis = []
        currentTimeStamp = 0
        for record in filtered_data_series:
            time_axis.append(currentTimeStamp / 1000)
            currentTimeStamp += record

        # from draw_plots import draw_pulsogram, draw_rhythmogram
        # draw_pulsogram(self.sample_id, time_axis, filtered_data_series)
        # draw_rhythmogram(self.sample_id, time_axis, filtered_data_series)
    
        return time_axis, filtered_data_series


    @staticmethod
    def fourier_transform(
        filtered_data_series: pd.Series
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Performs Fourier transformation of filtered intervals.

        Args:
            filtered_data_series: Filtered RR intervals in milliseconds,
                represented as a pandas Series.

        Returns:
            Tuple containing:
                - fData: Fourier transform coefficients.
                - frequency: Frequency bins corresponding to Fourier coefficients.
                - cuttedData: Positive frequency components.
                - fDataNormalised: Normalised power spectrum of positive
                frequency components.
        """
        fData = np.fft.fft((filtered_data_series - filtered_data_series.mean()) / filtered_data_series.max())
        frequency = np.fft.fftfreq(filtered_data_series.shape[-1])
        cuttedData = frequency[0 : len(frequency) // 2]
        fDataFiltered = fData[0 : len(fData) // 2]
        fDataNormalised = 2 * np.abs(np.power(fDataFiltered, 2))

        # from draw_plots import draw_spectrum
        # draw_spectrum(self.sample_id, cuttedData, fDataNormalised)
    
        return {"fData": fData, 
                "frequency": frequency,
                 "cuttedData": cuttedData, 
                 "fDataNormalised": fDataNormalised}


    @staticmethod
    def state_classification(sdnn: float, index_of_regulatory_strain: float) -> Dict:
        """
        Classify the physiological state based on SDNN and the
        index of regulatory strain.

        Args:
            sdnn: Standard deviation of NN intervals (SDNN), in milliseconds.
            index_of_regulatory_strain: Baevsky's index of regulatory strain
                (conventional units).

        Returns:
            Dict: Physiological state classification, combining HRV
                variability and regulatory strain:
                - Reduced, normal, or increased variability.
                - Strain or relaxation, when applicable.
        """
        # SDNN thresholds (ms)
        SDNN_LOW_THRESHOLD = 70
        SDNN_NORMAL_THRESHOLD = 100

        # Regulatory strain index thresholds
        IN_RELAXATION_THRESHOLD = 30
        IN_STRAIN_THRESHOLD = 35

        if sdnn < SDNN_LOW_THRESHOLD:
            state = "сниженная вариабельность"
        elif sdnn < SDNN_NORMAL_THRESHOLD:
            state = "нормальная вариабельность"
        else:
            state = "повышенная вариабельность"

        if index_of_regulatory_strain > IN_STRAIN_THRESHOLD:
            state = state + ", напряжение"
        elif index_of_regulatory_strain < IN_RELAXATION_THRESHOLD:
            state = state + ", расслабление"
        # print("Состояние: ", state)
        return {"state": state}
