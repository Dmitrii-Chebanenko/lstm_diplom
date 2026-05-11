import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

from inter import reconstruct_absolute_trajectory, select_turning_steps
from linear import linear_extrapolation_with_sog

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def plot_float64_distributions(df, n_cols=5):
    float_cols = df.select_dtypes(include=['float64']).columns.tolist()
    
    print(f"Найдено float64 колонок: {len(float_cols)}")
    print(f"Колонки: {float_cols}")

    if len(float_cols) > n_cols:
        print(f"Будем построено первых {n_cols} графиков из {len(float_cols)}")
        float_cols = float_cols[:n_cols]

    n_plots = len(float_cols)
    n_rows = (n_plots + 1) // 2
    n_cols = min(2, n_plots)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 5 * n_rows))

    if n_plots == 1:
        axes = np.array([axes])
    if n_rows == 1:
        axes = axes.reshape(1, -1)

    for i, col in enumerate(float_cols):
        row = i // n_cols
        col_idx = i % n_cols
        ax = axes[row, col_idx]

        sns.histplot(data=df, x=col, kde=True, ax=ax, alpha=0.7)
        ax.set_title(f'Распределение {col}', fontsize=14, fontweight='bold')
        ax.set_xlabel(col)
        ax.set_ylabel('Частота')

        stats_text = f'Mean: {df[col].mean():.2f}\nStd: {df[col].std():.2f}'
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    for i in range(n_plots, n_rows * n_cols):
        row = i // n_cols
        col_idx = i % n_cols
        fig.delaxes(axes[row, col_idx])
    
    plt.tight_layout()
    plt.show()

import torch
import matplotlib.pyplot as plt
from tqdm import tqdm


def plot_error_vs_prediction_time(
    test_loader,
    model,
    device,
    x_east_min, x_east_max, x_north_min, x_north_max,
    delta_east_min, delta_east_max, delta_north_min, delta_north_max,
    sog_min, sog_max,
    angle_threshold_deg=5.0,
    dt=1.0,
    time_unit="сек"
):

    model.eval()

    sum_err_model_all = None
    sum_err_lin_all = None
    count_all = 0

    sum_err_model_turns = None
    sum_err_lin_turns = None
    count_turns = 0

    future_len_global = None

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Вычисление ошибок"):
            X_batch = batch["X"].to(device)
            y_batch = batch["y"].to(device)
            last_east = batch["last_east"].to(device)
            last_north = batch["last_north"].to(device)

            B, future_len, _ = y_batch.shape

            if future_len_global is None:
                future_len_global = future_len
                sum_err_model_all = torch.zeros(future_len, device=device)
                sum_err_lin_all = torch.zeros(future_len, device=device)
                sum_err_model_turns = torch.zeros(future_len, device=device)
                sum_err_lin_turns = torch.zeros(future_len, device=device)

            y_pred_model_norm = model(
                X_batch,
                tgt=None,
                future_len=future_len,
                teacher_forcing_ratio=0.0
            )
            traj_model_abs = reconstruct_absolute_trajectory(
                y_pred_model_norm,
                last_east,
                last_north,
                delta_east_min, delta_east_max,
                delta_north_min, delta_north_max
            )

            y_pred_lin_norm = linear_extrapolation_with_sog(
                X_batch, future_len,
                x_east_min, x_east_max,
                x_north_min, x_north_max,
                delta_east_min, delta_east_max,
                delta_north_min, delta_north_max,
                sog_min, sog_max
            )
            traj_lin_abs = reconstruct_absolute_trajectory(
                y_pred_lin_norm,
                last_east,
                last_north,
                delta_east_min, delta_east_max,
                delta_north_min, delta_north_max
            )

            traj_true_abs = reconstruct_absolute_trajectory(
                y_batch,
                last_east,
                last_north,
                delta_east_min, delta_east_max,
                delta_north_min, delta_north_max
            )

            err_model = torch.norm(traj_model_abs - traj_true_abs, dim=2)   # (B, T)
            err_lin = torch.norm(traj_lin_abs - traj_true_abs, dim=2)       # (B, T)

            sum_err_model_all += err_model.sum(dim=0)
            sum_err_lin_all += err_lin.sum(dim=0)
            count_all += B


            turn_mask = select_turning_steps(
                traj_true_abs,
                angle_threshold_deg=angle_threshold_deg
            )  # (B, T)

            has_turn = turn_mask.any(dim=1)  # (B,)

            if has_turn.sum() > 0:
                err_model_turn = err_model[has_turn]   # (B_turn, T)
                err_lin_turn = err_lin[has_turn]       # (B_turn, T)

                sum_err_model_turns += err_model_turn.sum(dim=0)
                sum_err_lin_turns += err_lin_turn.sum(dim=0)
                count_turns += has_turn.sum().item()

    mean_err_model_all = (sum_err_model_all / count_all).cpu().numpy()
    mean_err_lin_all = (sum_err_lin_all / count_all).cpu().numpy()

    if count_turns > 0:
        mean_err_model_turns = (sum_err_model_turns / count_turns).cpu().numpy()
        mean_err_lin_turns = (sum_err_lin_turns / count_turns).cpu().numpy()
    else:
        mean_err_model_turns = None
        mean_err_lin_turns = None
        print("В тестовой выборке не найдено поворотных траекторий.")

    time_axis = [(i + 1) * dt for i in range(future_len_global)]

 
    plt.figure(figsize=(10, 6))
    plt.plot(time_axis, mean_err_model_all, label="Ошибка модели")
    plt.plot(time_axis, mean_err_lin_all, label="Ошибка линейной экстраполяции")
    plt.xlabel(f"Время прогноза ({time_unit})")
    plt.ylabel("Средняя ошибка (м)")
    plt.title("Зависимость средней ошибки прогноза от времени (Все траектории)")
    plt.grid(True)
    plt.legend()
    plt.show()

    if mean_err_model_turns is not None:
        plt.figure(figsize=(10, 6))
        plt.plot(time_axis, mean_err_model_turns, label="Ошибка модели")
        plt.plot(time_axis, mean_err_lin_turns, label="Ошибка линейной экстраполяции")
        plt.xlabel(f"Время прогноза ({time_unit})")
        plt.ylabel("Средняя ошибка (м)")
        plt.title("Зависимость средней ошибки прогноза от времени (Только поворотные траектории)")
        plt.grid(True)
        plt.legend()
        plt.show()

    results = {
        "time_axis": time_axis,
        "model_all": mean_err_model_all,
        "linear_all": mean_err_lin_all,
        "model_turns": mean_err_model_turns,
        "linear_turns": mean_err_lin_turns,
        "count_all": count_all,
        "count_turns": count_turns
    }

    return results