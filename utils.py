import tensorflow as tf
import numpy as np
import random
import matplotlib.pyplot as plt

def set_seed(seed=None):
    """
    Sets the random seed for TensorFlow, NumPy, and Python's built-in random module
    to ensure reproducibility in TensorFlow/Keras models.
    
    Parameters:
        seed (int): The seed value to set. If None, a random seed is generated.
    """
    if seed is None:
        seed = np.random.choice(2 ** 32)
    
    # Set Python's built-in random seed
    random.seed(seed)
    # Set NumPy's random seed
    np.random.seed(seed)
    # Set TensorFlow's random seed
    tf.random.set_seed(seed)

    print(f'Random seed {seed} has been set.')

def set_device():
    """
    Sets the device for TensorFlow (GPU or CPU) and informs the user about 
    the currently selected device.
    
    Returns:
        device (str): 'GPU' if a GPU is available, otherwise 'CPU'.
    """
    # Check if GPU is available
    if tf.config.list_physical_devices('GPU'):
        device = "GPU"
        print("GPU is enabled and will be used in this notebook.")
    else:
        device = "CPU"
        print("WARNING: No GPU detected. The notebook will use CPU, which may result in slower performance.")
        print("To enable GPU, go to `Runtime` -> `Change runtime type` and select `GPU`.")

    return device

# ================= Global Matplotlib Settings =================
plt.rcParams.update({
    # Figure
    "figure.figsize": (6, 5),         # width, height in inches
    "figure.dpi": 300,                # high resolution for publications

    # Font
    "font.size": 10,                  # base font size
    "font.family": "serif",           # use serif fonts for papers
    "mathtext.fontset": "cm",         # LaTeX-style math font

    # Axes
    "axes.labelsize": 10,             # axis labels
    "axes.titlesize": 12,             # title size
    "axes.linewidth": 1.0,            # axis line width

    # Ticks
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.major.width": 1.0,
    "ytick.major.width": 1.0,

    # Grid
    "axes.grid": False,

    # Lines
    "lines.linewidth": 1.5,
    "lines.markersize": 6,

    # Legend
    "legend.fontsize": 9,
    "legend.frameon": False,

    # Layout
    "figure.autolayout": True
})
# ==============================================================