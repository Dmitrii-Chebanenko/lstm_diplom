import numpy as np
import utm
from dataclasses import dataclass
import torch

def check_gpu_detailed():
    if torch.cuda.is_available():
        print("=== Детальная информация о GPU ===")
        print(f"Количество GPU: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            print(f"\n--- GPU {i} ---")
            print(f"Название: {torch.cuda.get_device_name(i)}")
            print(f"Память: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
            print(f"Вычислительная способность: {torch.cuda.get_device_properties(i).major}.{torch.cuda.get_device_properties(i).minor}")
    else:
        print("CUDA недоступно!")


@dataclass
class DataMaxMin:
    valid_X: np.array
    valid_y: np.array
    recovery: np.array
    east_min: float = None
    north_min: float = None
    east_max: float = None
    north_max: float = None


def latlon_to_meters(lat, lon):
    east, north, zone, zone_tet = utm.from_latlon(lat, lon)
    return east, north, zone, zone_tet


def to_latlon(arr, zone, zone_let, east_idx, north_idx):
    lat_arr, lon_arr = [], []
    arr_np = arr.detach().cpu().numpy()
    for i in range(arr_np.shape[0]):
        east = arr_np[i, east_idx]
        north = arr_np[i, north_idx]
        lat, lon = utm.to_latlon(east, north, zone, zone_let)
        lat_arr.append(lat)
        lon_arr.append(lon)
    return lat_arr, lon_arr

def minmax_to_minus1_1(x, x_min, x_max, eps=1e-8):
    return 2.0 * (x - x_min) / (x_max - x_min + eps) - 1.0


def minus1_1_to_minmax(x_norm, x_min, x_max):
    return (x_norm + 1.0) * 0.5 * (x_max - x_min) + x_min


def normalize_xy(
    X_raw,
    y_raw,
    x_east_min,
    x_east_max,
    x_north_min,
    x_north_max,
    delta_east_min,
    delta_east_max,
    delta_north_min,
    delta_north_max
):
    X = X_raw.clone()
    y = y_raw.clone()

    # =========================
    # X: центрированные координаты истории
    # =========================
    X[:, :, 1] = minmax_to_minus1_1(
        X[:, :, 1],
        x_east_min,
        x_east_max
    )

    X[:, :, 2] = minmax_to_minus1_1(
        X[:, :, 2],
        x_north_min,
        x_north_max
    )

    # =========================
    # y: будущие дельты
    # =========================
    y[:, :, 0] = minmax_to_minus1_1(
        y[:, :, 0],
        delta_east_min,
        delta_east_max
    )

    y[:, :, 1] = minmax_to_minus1_1(
        y[:, :, 1],
        delta_north_min,
        delta_north_max
    )

    return X.float(), y.float()

def normalize_sog_minmax(X_raw, sog_min, sog_max, clip=False):
    X = X_raw.clone()

    X[:, :, 0] = minmax_to_minus1_1(
        X[:, :, 0],
        sog_min,
        sog_max
    )

    if clip:
        X[:, :, 0] = torch.clamp(X[:, :, 0], -1.0, 1.0)

    return X.float()