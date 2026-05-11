import torch

from torch.utils.data import DataLoader

def collect_dataset(dataset, batch_size=512):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    X_list = []
    y_list = []
    recovery = {
        "east0": [],
        "north0": [],
        "last_east": [],
        "last_north": [],
        "zone": [],
        "zone_letter": [],
    }

    for batch in loader:
        X_list.append(batch["X"])
        y_list.append(batch["y"])

        recovery["east0"].append(batch["east0"])
        recovery["north0"].append(batch["north0"])
        recovery["last_east"].append(batch["last_east"])
        recovery["last_north"].append(batch["last_north"])
        recovery["zone"].append(batch["zone"])
        recovery["zone_letter"].extend(batch["zone_letter"])

    X = torch.cat(X_list, dim=0)
    y = torch.cat(y_list, dim=0)

    recovery["east0"] = torch.cat(recovery["east0"], dim=0)
    recovery["north0"] = torch.cat(recovery["north0"], dim=0)
    recovery["last_east"] = torch.cat(recovery["last_east"], dim=0)
    recovery["last_north"] = torch.cat(recovery["last_north"], dim=0)
    recovery["zone"] = torch.cat(recovery["zone"], dim=0)

    return X, y, recovery