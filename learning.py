from tqdm import tqdm
import torch
import copy
import matplotlib.pyplot as plt



def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    teacher_forcing_ratio=0.5,
    clip_grad=1.0
):
    model.train()

    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Train batches", leave=True)

    for batch_idx, batch in enumerate(pbar):
        X_batch = batch["X"].to(device)
        y_batch = batch["y"].to(device)

        optimizer.zero_grad()

        y_pred = model(
            X_batch,
            tgt=y_batch,
            future_len=y_batch.size(1),
            teacher_forcing_ratio=teacher_forcing_ratio
        )
        loss = criterion(y_pred, y_batch)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        batch_size = X_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        avg_loss = total_loss / total_samples

        pbar.set_postfix({
            "batch": batch_idx,
            "loss": f"{loss.item():.6f}",
            "avg": f"{avg_loss:.6f}",
            "tf": f"{teacher_forcing_ratio:.3f}"
        })

    return total_loss / total_samples

@torch.no_grad()
def validate(
    model,
    loader,
    criterion,
    device
):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    pbar = tqdm(loader, desc="Val batches", leave=True)

    for batch_idx, batch in enumerate(pbar):
        X_batch = batch["X"].to(device)
        y_batch = batch["y"].to(device)

        y_pred = model(
            X_batch,
            tgt=None,
            future_len=y_batch.size(1),
            teacher_forcing_ratio=0.0
        )

        loss = criterion(y_pred, y_batch)

        batch_size = X_batch.size(0)
        total_loss += loss.item() * batch_size
        total_samples += batch_size

        avg_loss = total_loss / total_samples

        pbar.set_postfix({
            "batch": batch_idx,
            "loss": f"{loss.item():.6f}",
            "avg": f"{avg_loss:.6f}"
        })

    return total_loss / total_samples

def train_model(
    model,
    train_loader,
    val_loader,
    n_epochs,
    optimizer,
    criterion,
    device,
    teacher_forcing_start=1.0,
    teacher_forcing_end=0.0,
    clip_grad=1.0,
    save_path="best_val_loss_model.pt"
):
    train_losses = []
    val_losses = []

    best_val_loss = float("inf")
    best_train_loss = float("inf")
    best_epoch = -1
    best_model_state = None

    for epoch in range(n_epochs):
        tf_ratio = teacher_forcing_start - (
            teacher_forcing_start - teacher_forcing_end
        ) * (epoch / max(1, n_epochs - 1))

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            teacher_forcing_ratio=tf_ratio,
            clip_grad=clip_grad
        )

        val_loss = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device
        )

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_train_loss = train_loss
            best_epoch = epoch + 1
            best_model_state = copy.deepcopy(model.state_dict())

            torch.save(
                {
                    "epoch": best_epoch,
                    "model_state_dict": best_model_state,
                    "optimizer_state_dict": optimizer.state_dict(),
                    "train_loss": train_loss,
                    "val_loss": best_val_loss,
                    "teacher_forcing_ratio": tf_ratio,
                },
                save_path
            )

            print(
                f"Saved best model | "
                f"epoch={best_epoch} | "
                f"train_loss={train_loss:.8f} | "
                f"val_loss={best_val_loss:.8f}"
            )

        print(
            f"Epoch {epoch + 1:03d}/{n_epochs} | "
            f"Train Loss: {train_loss:.8f} | "
            f"Val Loss: {val_loss:.8f} | "
            f"Best Val Loss: {best_val_loss:.8f} | "
            f"TF ratio: {tf_ratio:.3f}"
        )

    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")

    if best_epoch > 0:
        plt.axvline(
            best_epoch - 1,
            linestyle="--",
            label=f"Best Val Epoch {best_epoch}"
        )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train / Validation Loss")
    plt.grid(True)
    plt.legend()
    plt.show()

    print(f"\nBest val loss: {best_val_loss:.8f}")
    print(f"Train loss at best val epoch: {best_train_loss:.8f}")
    print(f"Best epoch: {best_epoch}")
    print(f"Best model saved to: {save_path}")

    return model, train_losses, val_losses
