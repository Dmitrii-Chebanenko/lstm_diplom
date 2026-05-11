import torch

def filter_by_X_and_y_delta_threshold(X, y, recovery, max_delta_meters=1000.0):

    x_delta = X[:, 1:, 1:3] - X[:, :-1, 1:3]

    max_abs_x_delta = torch.amax(torch.abs(x_delta), dim=(1, 2))

    max_abs_y_delta = torch.amax(torch.abs(y), dim=(1, 2))

    mask = (max_abs_x_delta <= max_delta_meters) & (max_abs_y_delta <= max_delta_meters)

    print(f"До фильтрации: {len(mask)}")
    print(f"После фильтрации: {mask.sum().item()}")
    print(f"Удалено: {(~mask).sum().item()}")

    X_f = X[mask]
    y_f = y[mask]

    recovery_f = {}

    for key, value in recovery.items():
        if isinstance(value, torch.Tensor):
            recovery_f[key] = value[mask]
        else:
            recovery_f[key] = [v for v, keep in zip(value, mask.tolist()) if keep]

    return X_f, y_f, recovery_f

def filter_by_X_extent_threshold(X, y, recovery, max_extent_meters=50000.0):

    max_abs_extent = torch.amax(torch.abs(X[:, :, 1:3]), dim=(1, 2))

    mask = max_abs_extent <= max_extent_meters

    print(f"До фильтрации: {len(mask)}")
    print(f"После фильтрации: {mask.sum().item()}")
    print(f"Удалено: {(~mask).sum().item()}")

    X_f = X[mask]
    y_f = y[mask]

    recovery_f = {}

    for key, value in recovery.items():
        if isinstance(value, torch.Tensor):
            recovery_f[key] = value[mask]
        else:
            recovery_f[key] = [v for v, keep in zip(value, mask.tolist()) if keep]

    return X_f, y_f, recovery_f