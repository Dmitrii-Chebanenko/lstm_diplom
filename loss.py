import torch.nn.functional as F
import torch
import torch.nn as nn

class TrajectoryWeightedLoss(nn.Module):
    """
    Loss для предсказания траектории судна.

    Работает с нормализованными y_pred и y_true,
    но внутри может денормализовать дельты в метры.

    y_pred: (batch, future_len, 2)
    y_true: (batch, future_len, 2)
    """

    def __init__(
        self,
        delta_east_min,
        delta_east_max,
        delta_north_min,
        delta_north_max,
        delta_weight=1.0,
        traj_weight=2.0,
        final_weight=3.0,
        direction_weight=0.5,
        smoothness_weight=0.2,
        turn_weight_factor=2.0,
        huber_beta=10.0,
        eps=1e-6
    ):
        super().__init__()

        self.register_buffer("delta_east_min", torch.as_tensor(delta_east_min).float())
        self.register_buffer("delta_east_max", torch.as_tensor(delta_east_max).float())
        self.register_buffer("delta_north_min", torch.as_tensor(delta_north_min).float())
        self.register_buffer("delta_north_max", torch.as_tensor(delta_north_max).float())

        self.delta_weight = delta_weight
        self.traj_weight = traj_weight
        self.final_weight = final_weight
        self.direction_weight = direction_weight
        self.smoothness_weight = smoothness_weight
        self.turn_weight_factor = turn_weight_factor
        self.huber_beta = huber_beta
        self.eps = eps

    def denormalize_y(self, y_norm):
        """
        Обратное преобразование из [-1, 1] в метры.
        Использует min-max параметры дельт.
        """
        y = y_norm.clone()

        y[:, :, 0] = (
            (y[:, :, 0] + 1.0)
            * 0.5
            * (self.delta_east_max - self.delta_east_min)
            + self.delta_east_min
        )

        y[:, :, 1] = (
            (y[:, :, 1] + 1.0)
            * 0.5
            * (self.delta_north_max - self.delta_north_min)
            + self.delta_north_min
        )

        return y

    def compute_turn_weights(self, y_true_delta):
        """
        Вес для поворотных участков.
        Чем сильнее изменение направления между соседними дельтами,
        тем выше вес.
        """

        # angle: (batch, future_len)
        angle = torch.atan2(
            y_true_delta[:, :, 1],
            y_true_delta[:, :, 0]
        )

        # delta angle: (batch, future_len - 1)
        d_angle = angle[:, 1:] - angle[:, :-1]

        # нормализация угла в [-pi, pi]
        d_angle = torch.atan2(torch.sin(d_angle), torch.cos(d_angle))

        # turn_strength: 0 для прямого движения, до 1 для сильного поворота
        turn_strength = torch.abs(d_angle) / torch.pi

        # Для первого шага нет предыдущего угла, ставим 0
        first = torch.zeros(
            y_true_delta.size(0),
            1,
            device=y_true_delta.device,
            dtype=y_true_delta.dtype
        )

        turn_strength = torch.cat([first, turn_strength], dim=1)

        weights = 1.0 + self.turn_weight_factor * turn_strength

        return weights  # (batch, future_len)

    def weighted_huber(self, pred, true, weights=None):
        """
        SmoothL1 / Huber loss с весами по времени.
        pred, true: (batch, seq_len, 2)
        weights: (batch, seq_len)
        """

        loss = F.smooth_l1_loss(
            pred,
            true,
            beta=self.huber_beta,
            reduction="none"
        )  # (batch, seq_len, 2)

        if weights is not None:
            loss = loss * weights.unsqueeze(-1)

        return loss.mean()

    def direction_loss(self, pred_delta, true_delta, weights=None):
        """
        Штраф за неправильное направление движения.
        Использует cosine similarity между predicted и true delta.
        """

        pred_norm = pred_delta / (torch.norm(pred_delta, dim=2, keepdim=True) + self.eps)
        true_norm = true_delta / (torch.norm(true_delta, dim=2, keepdim=True) + self.eps)

        cos_sim = (pred_norm * true_norm).sum(dim=2)  # (batch, future_len)

        loss = 1.0 - cos_sim

        if weights is not None:
            loss = loss * weights

        return loss.mean()

    def smoothness_loss(self, pred_delta, true_delta):
        """
        Штраф за неправильное изменение скорости.
        Сравнивает ускорения:
        delta[t] - delta[t-1]
        """

        if pred_delta.size(1) < 2:
            return torch.tensor(0.0, device=pred_delta.device)

        pred_acc = pred_delta[:, 1:, :] - pred_delta[:, :-1, :]
        true_acc = true_delta[:, 1:, :] - true_delta[:, :-1, :]

        return F.smooth_l1_loss(
            pred_acc,
            true_acc,
            beta=self.huber_beta,
            reduction="mean"
        )

    def forward(self, y_pred_norm, y_true_norm):
        # 1. Денормализуем дельты в метры
        y_pred_delta = self.denormalize_y(y_pred_norm)
        y_true_delta = self.denormalize_y(y_true_norm)

        # 2. Веса поворотов
        turn_weights = self.compute_turn_weights(y_true_delta)

        # 3. Ошибка по дельтам
        delta_loss = self.weighted_huber(
            y_pred_delta,
            y_true_delta,
            weights=turn_weights
        )

        # 4. Ошибка по накопленной траектории
        pred_traj = torch.cumsum(y_pred_delta, dim=1)
        true_traj = torch.cumsum(y_true_delta, dim=1)

        traj_loss = self.weighted_huber(
            pred_traj,
            true_traj,
            weights=turn_weights
        )

        # 5. Ошибка последней точки
        final_loss = F.smooth_l1_loss(
            pred_traj[:, -1, :],
            true_traj[:, -1, :],
            beta=self.huber_beta,
            reduction="mean"
        )

        # 6. Ошибка направления
        dir_loss = self.direction_loss(
            y_pred_delta,
            y_true_delta,
            weights=turn_weights
        )

        # 7. Ошибка smoothness / acceleration
        smooth_loss = self.smoothness_loss(
            y_pred_delta,
            y_true_delta
        )

        total_loss = (
            self.delta_weight * delta_loss
            + self.traj_weight * traj_loss
            + self.final_weight * final_loss
            + self.direction_weight * dir_loss
            + self.smoothness_weight * smooth_loss
        )

        return total_loss