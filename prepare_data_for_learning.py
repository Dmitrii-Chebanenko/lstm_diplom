import numpy as np
import pandas as pd
from utils import DataMaxMin


def prepare_data_for_20steps(trajectories, history=50, future=20, stride=1):
    """
    trajectories: список траекторий, каждая формы (seq_len, 9)
    returns: X (история), y (будущие шаги)
    """
    X_list = []
    y_list = []

    for index, traj in enumerate(trajectories):
        if traj % 100 == 0:
            print(f"{index+1} траекторий из {trajectories.shape[0]}")
        for i in range(0, len(traj) - history - future + 1, stride):
            # История: 50 шагов
            X = traj[i : i + history]  # (50, 9)

            # Будущее: 20 шагов
            y = traj[i + history : i + history + future]  # (20, 9)

            X_list.append(X)
            y_list.append(y)

    return np.array(X_list), np.array(y_list)


def norm(data: DataMaxMin, min_east, max_east, min_north, max_north, min=-1, max=1):
    east_std_X = (data.valid_X[:, :, 1] - min_east) / (max_east - min_east)
    east_X = east_std_X * (max - min) + min

    east_std_Y = (data.valid_y[:, :, 0] - min_east) / (max_east - min_east)
    east_Y = east_std_Y * (max - min) + min

    north_std_X = (data.valid_X[:, :, 2] - min_north) / (max_north - min_north)
    north_X = north_std_X * (max - min) + min

    north_std_Y = (data.valid_y[:, :, 1] - min_north) / (max_north - min_north)
    north_Y = north_std_Y * (max - min) + min

    X = data.valid_X.clone()
    Y = data.valid_y.clone()
    X[:, :, 1] = east_X
    X[:, :, 2] = north_X
    Y[:, :, 0] = east_Y
    Y[:, :, 1] = north_Y
    return X, Y
