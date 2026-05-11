from torch.utils.data import Dataset
from utils import latlon_to_meters

import torch
from torch.utils.data import Dataset
import numpy as np


class TrajectoryDataset(Dataset):
    def __init__(
        self, df, history=50, future=20, stride=10, max_traj=None, max_samples=None
    ):
        self.df = df.reset_index(drop=True)
        self.history = history
        self.future = future
        self.stride = stride

        # группировка
        self.traj_groups = {name: group for name, group in df.groupby("traj_id")}
        self.traj_ids = list(self.traj_groups.keys())

        if max_traj is not None:
            self.traj_ids = self.traj_ids[:max_traj]

        self.indices = []
        for traj_id in self.traj_ids:
            traj_len = len(self.traj_groups[traj_id])
            n_samples = max(0, traj_len - history - future + 1)

            for i in range(0, n_samples, stride):
                if max_samples is not None and len(self.indices) >= max_samples:
                    break
                self.indices.append((traj_id, i))

            if max_samples is not None and len(self.indices) >= max_samples:
                break

        print(f"Создан датасет: {len(self.indices)} сэмплов")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        traj_id, start = self.indices[idx]
        traj = self.traj_groups[traj_id]

        # лучше использовать iloc, а не traj[start:stop]
        hist = traj.iloc[start : start + self.history].copy()
        fut = traj.iloc[
            start + self.history : start + self.history + self.future
        ].copy()

        feature_cols = [
            "SOG",
            "LAT",
            "LON",
            "COG_sin",
            "COG_cos",
            "Heading_sin",
            "Heading_cos",
        ]

        X = hist[feature_cols].values.astype(np.float32)
        y_raw = fut[feature_cols].values.astype(np.float32)

        # X columns:
        # 0 SOG
        # 1 LAT
        # 2 LON
        # 3 COG_sin
        # 4 COG_cos
        # 5 Heading_sin
        # 6 Heading_cos

        # --- перевод координат в метры ---
        east_x, north_x, zone_x, zone_letter_x = latlon_to_meters(X[:, 1], X[:, 2])
        east_y, north_y, zone_y, zone_letter_y = latlon_to_meters(
            y_raw[:, 1], y_raw[:, 2]
        )

        # желательно проверить, что зона одна и та же
        # иначе east/north могут быть несовместимы
        # assert zone_x == zone_y

        # --- X: координаты относительно первой точки истории ---
        east0 = east_x[0]
        north0 = north_x[0]

        X[:, 1] = east_x - east0
        X[:, 2] = north_x - north0

        # --- y: относительные перемещения ПОСЛЕ последней точки X ---
        last_east = east_x[-1]
        last_north = north_x[-1]

        delta_east = np.diff(east_y, prepend=last_east)
        delta_north = np.diff(north_y, prepend=last_north)

        y_delta = np.stack([delta_east, delta_north], axis=1).astype(np.float32)

        return {
            "X": torch.FloatTensor(X),
            "y": torch.FloatTensor(y_delta),
            # для восстановления полной траектории лучше хранить и первую, и последнюю точку
            "east0": torch.tensor(east0, dtype=torch.float32),
            "north0": torch.tensor(north0, dtype=torch.float32),
            "last_east": torch.tensor(last_east, dtype=torch.float32),
            "last_north": torch.tensor(last_north, dtype=torch.float32),
            "zone": torch.tensor(zone_x),
            "zone_letter": zone_letter_x,
        }

from torch.utils.data import Dataset


class TrajectoryTensorDataset(Dataset):
    def __init__(self, X, y, recovery):
        self.X = X
        self.y = y
        self.recovery = recovery

        assert len(X) == len(y), "X and y must have same length"

        for key, value in recovery.items():
            assert len(value) == len(X), f"recovery[{key}] length mismatch"

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        item = {
            "X": self.X[idx],
            "y": self.y[idx],
        }

        for key, value in self.recovery.items():
            if isinstance(value, torch.Tensor):
                item[key] = value[idx]
            else:
                item[key] = value[idx]

        return item