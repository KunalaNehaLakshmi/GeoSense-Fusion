from __future__ import annotations
import copy, os, random, tempfile, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from .gru import GRUBlockageClassifier

def _atomic_torch_save(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=str(path.parent))
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def train_gru_classifier(
    X_train, y_train, X_val, y_val, *,
    hidden_size=64, num_layers=1, dropout=0.1,
    learning_rate=1e-3, weight_decay=1e-4,
    batch_size=16, max_epochs=40, patience=7,
    num_workers=0, seed=42, device=None, checkpoint_path=None, resume=True,
):
    """Train a small GRU with validation early stopping.

    Inputs are already normalized using training-only statistics and shaped N x T x F.
    Validation is used only for model selection; test data must not be passed here.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    Xtr = torch.as_tensor(np.asarray(X_train), dtype=torch.float32)
    ytr = torch.as_tensor(np.asarray(y_train), dtype=torch.float32)
    Xva = torch.as_tensor(np.asarray(X_val), dtype=torch.float32)
    yva = torch.as_tensor(np.asarray(y_val), dtype=torch.float32)
    if Xtr.ndim != 3 or Xva.ndim != 3:
        raise ValueError("X arrays must have shape N x T x F")
    if Xtr.shape[1:] != Xva.shape[1:]:
        raise ValueError("Train/validation sequence shapes must match")
    if len(Xtr) != len(ytr) or len(Xva) != len(yva):
        raise ValueError("Feature and label counts differ")
    if len(Xtr) == 0 or len(Xva) == 0:
        raise ValueError("Training and validation sets must be non-empty")
    if torch.unique(ytr).numel() < 2:
        raise ValueError("Training labels must contain both classes")
    positive = float((ytr == 1).sum().item())
    negative = float((ytr == 0).sum().item())
    pos_weight = torch.tensor([negative / max(positive, 1.0)], device=device)
    model = GRUBlockageClassifier(Xtr.shape[-1], hidden_size, num_layers, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    train_loader = DataLoader(
        TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        TensorDataset(Xva, yva), batch_size=max(batch_size, 32), shuffle=False,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )
    use_amp = device.type == "cuda"
    sig = hashlib.sha256()
    for arr in (Xtr, ytr, Xva, yva):
        sig.update(arr.contiguous().numpy().tobytes())
    run_signature = hashlib.sha256((sig.hexdigest() + repr((hidden_size, num_layers, dropout,
        learning_rate, weight_decay, batch_size, patience, seed))).encode()).hexdigest()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_loss, best_state, stale = float("inf"), None, 0
    history = []
    start_epoch = 1
    # latest checkpoint resumes optimizer/scaler/history at the next completed-epoch boundary.
    latest_path = Path(checkpoint_path).with_suffix('.latest.pt') if checkpoint_path else None
    if resume and latest_path and latest_path.exists():
        try:
            state = torch.load(latest_path, map_location=device, weights_only=False)
            compatible = (state.get('input_size') == Xtr.shape[-1] and
                          state.get('hidden_size') == hidden_size and
                          state.get('num_layers') == num_layers and
                          state.get('dropout') == dropout and
                          state.get('train_count') == len(Xtr) and
                          state.get('val_count') == len(Xva) and
                          state.get('run_signature') == run_signature)
            if compatible:
                model.load_state_dict(state['model_state_dict'])
                optimizer.load_state_dict(state['optimizer_state_dict'])
                scaler.load_state_dict(state.get('scaler_state_dict', {}))
                start_epoch = int(state['epoch']) + 1
                best_loss = float(state['best_loss'])
                best_state = state.get('best_model_state_dict')
                stale = int(state.get('stale', 0))
                history = list(state.get('history', []))
                if state.get('torch_rng_state') is not None:
                    torch.set_rng_state(state['torch_rng_state'].detach().cpu().byte())
                if device.type == 'cuda' and state.get('cuda_rng_state') is not None:
                    cuda_states = [s.detach().cpu().byte() for s in state['cuda_rng_state']]
                    torch.cuda.set_rng_state_all(cuda_states)
                if state.get('numpy_rng_state') is not None: np.random.set_state(state['numpy_rng_state'])
                if state.get('python_rng_state') is not None: random.setstate(state['python_rng_state'])
                print(f'Resuming GRU from epoch {start_epoch}; latest checkpoint: {latest_path}')
            else:
                print('Existing latest checkpoint is incompatible with current data/model settings; starting fresh.')
        except Exception as exc:
            print(f'Could not restore latest checkpoint ({exc}); starting fresh.')
    for epoch in range(start_epoch, max_epochs + 1):
        model.train()
        train_loss_sum, train_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            train_loss_sum += float(loss.detach()) * len(xb)
            train_n += len(xb)
        model.eval()
        val_loss_sum, val_n = 0.0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits = model(xb)
                    loss = criterion(logits, yb)
                val_loss_sum += float(loss) * len(xb)
                val_n += len(xb)
        train_loss = train_loss_sum / max(train_n, 1)
        val_loss = val_loss_sum / max(val_n, 1)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
        if val_loss < best_loss:
            best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
            if checkpoint_path:
                p = Path(checkpoint_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                _atomic_torch_save({"model_state_dict": best_state, "input_size": Xtr.shape[-1],
                                    "hidden_size": hidden_size, "num_layers": num_layers,
                                    "dropout": dropout, "best_val_loss": best_loss}, p)
        else:
            stale += 1
        if latest_path:
            _atomic_torch_save({
                'epoch': epoch, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'scaler_state_dict': scaler.state_dict(),
                'best_model_state_dict': best_state, 'best_loss': best_loss, 'stale': stale,
                'history': history, 'input_size': Xtr.shape[-1], 'hidden_size': hidden_size,
                'num_layers': num_layers, 'dropout': dropout, 'train_count': len(Xtr),
                'val_count': len(Xva), 'run_signature': run_signature, 'torch_rng_state': torch.get_rng_state(),
                'cuda_rng_state': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                'numpy_rng_state': np.random.get_state(), 'python_rng_state': random.getstate(),
            }, latest_path)
        if stale >= patience:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history, str(device)

@torch.no_grad()
def predict_probabilities(model, X, batch_size=128, device=None):
    device = torch.device(device or next(model.parameters()).device)
    model.eval()
    arr = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    loader = DataLoader(TensorDataset(arr), batch_size=batch_size, shuffle=False)
    out = []
    for (xb,) in loader:
        xb = xb.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(xb)
        out.append(torch.sigmoid(logits.float()).cpu().numpy())
    return np.concatenate(out) if out else np.empty((0,), dtype=float)
