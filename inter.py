import torch
from tqdm import tqdm

from utils import minus1_1_to_minmax
from linear import linear_extrapolation_with_sog

def reconstruct_absolute_trajectory(y_norm, last_east, last_north,
                                    delta_east_min, delta_east_max,
                                    delta_north_min, delta_north_max):
    y_delta = y_norm.clone()
    y_delta[:, :, 0] = minus1_1_to_minmax(y_delta[:, :, 0], delta_east_min.to(y_norm.device), delta_east_max.to(y_norm.device))
    y_delta[:, :, 1] = minus1_1_to_minmax(y_delta[:, :, 1], delta_north_min.to(y_norm.device), delta_north_max.to(y_norm.device))

    y_abs = torch.cumsum(y_delta, dim=1)
    y_abs[:, :, 0] += last_east.unsqueeze(1)
    y_abs[:, :, 1] += last_north.unsqueeze(1)
    return y_abs


def select_turning_steps(traj_true_abs, angle_threshold_deg=5.0):
    delta = traj_true_abs[:, 1:, :] - traj_true_abs[:, :-1, :]
    angles = torch.atan2(delta[:, :, 1], delta[:, :, 0])
    angles_diff = torch.abs(angles[:, 1:] - angles[:, :-1])
    angles_diff = (angles_diff + torch.pi) % (2*torch.pi) - torch.pi
    angles_diff_deg = torch.rad2deg(angles_diff)
    mask = angles_diff_deg > angle_threshold_deg
    mask = torch.cat([torch.zeros(mask.size(0), 1, dtype=torch.bool, device=mask.device), mask], dim=1)
    mask = torch.cat([torch.zeros(mask.size(0), 1, dtype=torch.bool, device=mask.device), mask], dim=1)
    return mask


def ADE_FDE_turns_batch(traj_pred, traj_true, turn_mask):

    has_turn = turn_mask.any(dim=1)
    if has_turn.sum() == 0:
        return 0.0, 0.0

    traj_pred_turn = traj_pred[has_turn]
    traj_true_turn = traj_true[has_turn]
    mask_turn = turn_mask[has_turn]

    diff = traj_pred_turn - traj_true_turn
    dist = torch.norm(diff, dim=2)
    ADE = (dist * mask_turn.float()).sum(dim=1) / mask_turn.sum(dim=1).clamp(min=1)

    FDE = dist[:, -1]

    return ADE.mean().item(), FDE.mean().item()

def evaluate_model_vs_linear_general(test_loader, model, device,
                                     x_east_min, x_east_max, x_north_min, x_north_max,
                                     delta_east_min, delta_east_max, delta_north_min, delta_north_max,
                                     sog_min, sog_max,
                                     angle_threshold_deg=5.0):
    """
    Считаем ADE и FDE для всех траекторий и отдельно для траекторий с поворотами.
    """
    model.eval()
    ADE_model_all, FDE_model_all = [], []
    ADE_lin_all, FDE_lin_all = [], []
    ADE_model_turns, FDE_model_turns = [], []
    ADE_lin_turns, FDE_lin_turns = [], []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating batches"):
            X_batch = batch["X"].to(device)          # (B, past_len, 2)
            y_batch = batch["y"].to(device)          # (B, future_len, 2)
            last_east = batch["last_east"].to(device)
            last_north = batch["last_north"].to(device)

            B, future_len, _ = y_batch.size()

            y_pred_model_norm = model(X_batch, tgt=None, future_len=future_len, teacher_forcing_ratio=0.0)
            traj_model_abs = reconstruct_absolute_trajectory(
                y_pred_model_norm, last_east, last_north,
                delta_east_min, delta_east_max, delta_north_min, delta_north_max
            )

            y_pred_lin_norm = linear_extrapolation_with_sog(
                X_batch, future_len,
                x_east_min, x_east_max, x_north_min, x_north_max,
                delta_east_min, delta_east_max, delta_north_min, delta_north_max,
                sog_min, sog_max
            )
            traj_lin_abs = reconstruct_absolute_trajectory(
                y_pred_lin_norm, last_east, last_north,
                delta_east_min, delta_east_max, delta_north_min, delta_north_max
            )

            traj_true_abs = reconstruct_absolute_trajectory(
                y_batch, last_east, last_north,
                delta_east_min, delta_east_max, delta_north_min, delta_north_max
            )

            turn_mask = select_turning_steps(traj_true_abs, angle_threshold_deg=angle_threshold_deg)

            ADE_model_all.append(torch.norm(traj_model_abs - traj_true_abs, dim=2).mean(dim=1).mean().item())
            FDE_model_all.append(torch.norm(traj_model_abs[:, -1, :] - traj_true_abs[:, -1, :], dim=1).mean().item())
            ADE_lin_all.append(torch.norm(traj_lin_abs - traj_true_abs, dim=2).mean(dim=1).mean().item())
            FDE_lin_all.append(torch.norm(traj_lin_abs[:, -1, :] - traj_true_abs[:, -1, :], dim=1).mean().item())
  
            ADE_m, FDE_m = ADE_FDE_turns_batch(traj_model_abs, traj_true_abs, turn_mask)
            ADE_l, FDE_l = ADE_FDE_turns_batch(traj_lin_abs, traj_true_abs, turn_mask)

            ADE_model_turns.append(ADE_m)
            FDE_model_turns.append(FDE_m)
            ADE_lin_turns.append(ADE_l)
            FDE_lin_turns.append(FDE_l)

    results = {
        "ADE_model_all": sum(ADE_model_all)/len(ADE_model_all),
        "FDE_model_all": sum(FDE_model_all)/len(FDE_model_all),
        "ADE_linear_all": sum(ADE_lin_all)/len(ADE_lin_all),
        "FDE_linear_all": sum(FDE_lin_all)/len(FDE_lin_all),
        "ADE_model_turns": sum(ADE_model_turns)/len(ADE_model_turns),
        "FDE_model_turns": sum(FDE_model_turns)/len(FDE_model_turns),
        "ADE_linear_turns": sum(ADE_lin_turns)/len(ADE_lin_turns),
        "FDE_linear_turns": sum(FDE_lin_turns)/len(FDE_lin_turns)
    }

    return results