from utils import minmax_to_minus1_1, minus1_1_to_minmax
import torch

def linear_extrapolation_with_sog(X_batch, future_len,
                                       x_east_min, x_east_max, x_north_min, x_north_max,
                                       delta_east_min, delta_east_max,
                                       delta_north_min, delta_north_max,
                                       sog_min, sog_max,
                                       dt=30):

    B = X_batch.size(0)
    device = X_batch.device
    knots_to_mps = 0.51444  # перевод узлов в м/с

    east = minus1_1_to_minmax(X_batch[:, :, 1], x_east_min.to(device), x_east_max.to(device))
    north = minus1_1_to_minmax(X_batch[:, :, 2], x_north_min.to(device), x_north_max.to(device))

    sog = minus1_1_to_minmax(X_batch[:, :, 0], sog_min.to(device), sog_max.to(device))

    last_sin = X_batch[:, -1, 5]
    last_cos = X_batch[:, -1, 6]
    last_sog = sog[:, -1]

    delta_east = last_sog * knots_to_mps * dt * last_sin
    delta_north = last_sog * knots_to_mps * dt * last_cos

    delta_east = delta_east.unsqueeze(1).repeat(1, future_len)
    delta_north = delta_north.unsqueeze(1).repeat(1, future_len)

    y_delta = torch.stack([delta_east, delta_north], dim=2)
    
    y_norm = y_delta.clone()
    y_norm[:, :, 0] = minmax_to_minus1_1(y_delta[:, :, 0], delta_east_min.to(device), delta_east_max.to(device))
    y_norm[:, :, 1] = minmax_to_minus1_1(y_delta[:, :, 1], delta_north_min.to(device), delta_north_max.to(device))

    return y_norm