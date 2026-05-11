import torch
import torch.nn as nn

class LSTMSeq2Seq(nn.Module):
    def __init__(self, input_size=7, hidden_size=256, num_layers=3, output_size=2, dropout=0.1, device="cuda"):
        """
        input_size: размер признаков истории (7)
        hidden_size: размер скрытого состояния LSTM
        num_layers: количество слоев LSTM
        output_size: размер выходного вектора (delta_east, delta_north)
        dropout: dropout между слоями
        """
        super().__init__()
        self.device = device

        # Encoder
        self.encoder = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        # Decoder
        self.decoder = nn.LSTM(
            input_size=output_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.fc_out = nn.Linear(hidden_size, output_size)

    def forward(self, src, tgt=None, future_len=20, teacher_forcing_ratio=0.5):
        """
        src: (batch, seq_len, input_size) — история
        tgt: (batch, future_len, output_size) — будущие дельты (для teacher forcing)
        future_len: длина предсказания
        teacher_forcing_ratio: вероятность использовать истинный предыдущий шаг
        """
        batch_size = src.size(0)
        device = src.device

        # ----------------------
        # Encoder
        # ----------------------
        _, (hidden, cell) = self.encoder(src)

        # ----------------------
        # Decoder
        # ----------------------
        outputs = torch.zeros(batch_size, future_len, self.fc_out.out_features, device=device)
        # первый input decoder = нулевая дельта
        input_decoder = torch.zeros(batch_size, 1, self.fc_out.out_features, device=device)

        for t in range(future_len):
            out, (hidden, cell) = self.decoder(input_decoder, (hidden, cell))
            delta = self.fc_out(out)  # (batch, 1, output_size)
            outputs[:, t, :] = delta.squeeze(1)

            if tgt is not None and torch.rand(1).item() < teacher_forcing_ratio:
                input_decoder = tgt[:, t, :].unsqueeze(1)
            else:
                input_decoder = delta

        return outputs