import argparse
import math
import random
from pathlib import Path
from datetime import date

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split


SEED = 42
DAY_TOKENS = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
MONTH_TOKENS = [
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN",
    "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"
]
Z_DIM = 64
HIDDEN = 256


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_leap_year(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def weekday_token(day: int, month: int, year: int) -> str:
    return DAY_TOKENS[date(year, month, day).weekday()]


def parse_data_line(line: str):
    parts = line.strip().split()
    if len(parts) != 5:
        return None
    day_cond = parts[0].strip("[]")
    month_cond = parts[1].strip("[]")
    leap_cond = parts[2].strip("[]") == "True"
    decade_cond = int(parts[3].strip("[]"))
    day, month, year = map(int, parts[4].split("-"))
    return day_cond, month_cond, leap_cond, decade_cond, day, month, year


def find_data_path() -> Path:
    here = Path.cwd()
    candidates = [
        here / "data" / "data.txt",
        here.parent / "data" / "data.txt",
        here.parent.parent / "data" / "data.txt",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find data.txt. Expected it in ../data/data.txt or data/data.txt")


def load_dataframe(data_path: Path) -> pd.DataFrame:
    rows = []
    with open(data_path, "r", encoding="utf-8") as file:
        for line in file:
            parsed = parse_data_line(line)
            if parsed is not None:
                rows.append(parsed)
    df = pd.DataFrame(
        rows,
        columns=["day_cond", "month_cond", "leap_cond", "decade_cond", "day", "month", "year"],
    )
    if df.empty:
        raise ValueError("Dataset is empty or could not be parsed.")
    return df


class DateEncoder:
    def __init__(self, df: pd.DataFrame):
        self.day_to_id = {day: i for i, day in enumerate(DAY_TOKENS)}
        self.month_to_id = {month: i + 1 for i, month in enumerate(MONTH_TOKENS)}
        self.decade_values = sorted(df["decade_cond"].unique().tolist())
        self.decade_to_id = {decade: i for i, decade in enumerate(self.decade_values)}
        self.year_values = list(range(int(df["year"].min()), int(df["year"].max()) + 1))
        self.year_to_class = {year: i for i, year in enumerate(self.year_values)}
        self.cond_dim = len(DAY_TOKENS) + len(MONTH_TOKENS) + 2 + len(self.decade_values)
        self.date_dim = 31 + len(self.year_values)

    def encode_condition(self, day_cond: str, month_cond: str, leap_cond: bool, decade_cond: int) -> np.ndarray:
        x = np.zeros(self.cond_dim, dtype=np.float32)
        idx = 0
        x[idx + self.day_to_id[day_cond]] = 1.0
        idx += len(DAY_TOKENS)
        x[idx + (self.month_to_id[month_cond] - 1)] = 1.0
        idx += len(MONTH_TOKENS)
        x[idx + int(leap_cond)] = 1.0
        idx += 2
        x[idx + self.decade_to_id[int(decade_cond)]] = 1.0
        return x

    def encode_date(self, day: int, year: int) -> np.ndarray:
        y = np.zeros(self.date_dim, dtype=np.float32)
        y[int(day) - 1] = 1.0
        y[31 + self.year_to_class[int(year)]] = 1.0
        return y


class DateDataset(Dataset):
    def __init__(self, df: pd.DataFrame, encoder: DateEncoder):
        conds, dates = [], []
        for _, row in df.iterrows():
            conds.append(
                encoder.encode_condition(
                    row.day_cond,
                    row.month_cond,
                    bool(row.leap_cond),
                    int(row.decade_cond),
                )
            )
            dates.append(encoder.encode_date(int(row.day), int(row.year)))
        self.conds = torch.tensor(np.array(conds), dtype=torch.float32)
        self.dates = torch.tensor(np.array(dates), dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.conds)

    def __getitem__(self, index: int):
        return self.conds[index], self.dates[index]


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = HIDDEN, layers: int = 3, dropout: float = 0.0):
        super().__init__()
        modules = []
        current_dim = in_dim
        for _ in range(layers):
            modules.append(nn.Linear(current_dim, hidden))
            modules.append(nn.LeakyReLU(0.2))
            if dropout > 0:
                modules.append(nn.Dropout(dropout))
            current_dim = hidden
        modules.append(nn.Linear(current_dim, out_dim))
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def split_logits(logits: torch.Tensor):
    return logits[:, :31], logits[:, 31:]


def soft_date_probs(logits: torch.Tensor) -> torch.Tensor:
    day_logits, year_logits = split_logits(logits)
    return torch.cat([F.softmax(day_logits, dim=1), F.softmax(year_logits, dim=1)], dim=1)


def gumbel_date_sample(logits: torch.Tensor, tau: float = 0.8) -> torch.Tensor:
    day_logits, year_logits = split_logits(logits)
    day = F.gumbel_softmax(day_logits, tau=tau, hard=True)
    year = F.gumbel_softmax(year_logits, tau=tau, hard=True)
    return torch.cat([day, year], dim=1)


class CGANGenerator(nn.Module):
    def __init__(self, cond_dim: int, date_dim: int):
        super().__init__()
        self.net = MLP(Z_DIM + cond_dim, date_dim, hidden=512, layers=5, dropout=0.05)

    def forward(self, zc: torch.Tensor) -> torch.Tensor:
        return self.net(zc)


class CGANDiscriminator(nn.Module):
    def __init__(self, cond_dim: int, date_dim: int):
        super().__init__()
        self.net = MLP(date_dim + cond_dim, 1, hidden=256, layers=3, dropout=0.1)

    def forward(self, yc: torch.Tensor) -> torch.Tensor:
        return self.net(yc)


class TabularGANGenerator(nn.Module):
    def __init__(self, cond_dim: int, date_dim: int):
        super().__init__()
        self.net = MLP(Z_DIM + cond_dim, date_dim, hidden=512, layers=5, dropout=0.05)

    def forward(self, zc: torch.Tensor) -> torch.Tensor:
        return self.net(zc)


class TabularGANDiscriminator(nn.Module):
    def __init__(self, cond_dim: int, date_dim: int):
        super().__init__()
        self.net = MLP(date_dim + cond_dim, 1, hidden=384, layers=4, dropout=0.15)

    def forward(self, yc: torch.Tensor) -> torch.Tensor:
        return self.net(yc)


class WGANGenerator(nn.Module):
    def __init__(self, cond_dim: int, date_dim: int):
        super().__init__()
        self.net = MLP(Z_DIM + cond_dim, date_dim, hidden=512, layers=5, dropout=0.02)

    def forward(self, zc: torch.Tensor) -> torch.Tensor:
        return self.net(zc)


class WGANCritic(nn.Module):
    def __init__(self, cond_dim: int, date_dim: int):
        super().__init__()
        self.net = MLP(date_dim + cond_dim, 1, hidden=384, layers=4, dropout=0.0)

    def forward(self, yc: torch.Tensor) -> torch.Tensor:
        return self.net(yc)


class CVAE(nn.Module):
    def __init__(self, cond_dim: int, date_dim: int, latent_dim: int = 64):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = MLP(date_dim + cond_dim, 2 * latent_dim, hidden=512, layers=4, dropout=0.05)
        self.decoder = MLP(latent_dim + cond_dim, date_dim, hidden=512, layers=5, dropout=0.05)

    def encode(self, y: torch.Tensor, c: torch.Tensor):
        h = self.encoder(torch.cat([y, c], dim=1))
        mu, logvar = h[:, :self.latent_dim], h[:, self.latent_dim:]
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, c: torch.Tensor):
        return self.decoder(torch.cat([z, c], dim=1))

    def forward(self, y: torch.Tensor, c: torch.Tensor):
        mu, logvar = self.encode(y, c)
        z = self.reparameterize(mu, logvar)
        logits = self.decode(z, c)
        return logits, mu, logvar


def supervised_loss(logits: torch.Tensor, real_y: torch.Tensor) -> torch.Tensor:
    real_day = real_y[:, :31].argmax(dim=1)
    real_year = real_y[:, 31:].argmax(dim=1)
    day_logits, year_logits = split_logits(logits)
    return F.cross_entropy(day_logits, real_day) + F.cross_entropy(year_logits, real_year)


@torch.no_grad()
def validation_supervised_loss(generator: nn.Module, loader: DataLoader, device: str, model_type: str) -> float:
    generator.eval()
    losses = []
    for c, real_y in loader:
        c, real_y = c.to(device), real_y.to(device)
        bs = c.size(0)
        if model_type == "cvae":
            z = torch.randn(bs, generator.latent_dim, device=device)
            logits = generator.decode(z, c)
        else:
            z = torch.randn(bs, Z_DIM, device=device)
            logits = generator(torch.cat([z, c], dim=1))
        losses.append(supervised_loss(logits, real_y).item())
    generator.train()
    return float(np.mean(losses)) if losses else 0.0


def gradient_penalty(critic: nn.Module, real_y: torch.Tensor, fake_y: torch.Tensor, c: torch.Tensor, device: str):
    bs = real_y.size(0)
    eps = torch.rand(bs, 1, device=device)
    interp = eps * real_y + (1.0 - eps) * fake_y
    interp.requires_grad_(True)
    score = critic(torch.cat([interp, c], dim=1))
    grad = torch.autograd.grad(
        outputs=score,
        inputs=interp,
        grad_outputs=torch.ones_like(score),
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad = grad.view(bs, -1)
    return ((grad.norm(2, dim=1) - 1.0) ** 2).mean()


def train_cgan(train_loader, val_loader, cond_dim, date_dim, device, epochs, lr):
    G = CGANGenerator(cond_dim, date_dim).to(device)
    D = CGANDiscriminator(cond_dim, date_dim).to(device)
    opt_g = torch.optim.AdamW(G.parameters(), lr=lr, betas=(0.5, 0.999), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(D.parameters(), lr=lr, betas=(0.5, 0.999), weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    history = []

    for epoch in range(1, epochs + 1):
        train_losses = []
        for c, real_y in train_loader:
            c, real_y = c.to(device), real_y.to(device)
            bs = c.size(0)

            z = torch.randn(bs, Z_DIM, device=device)
            fake_logits = G(torch.cat([z, c], dim=1))
            fake_y = gumbel_date_sample(fake_logits).detach()
            real_score = D(torch.cat([real_y, c], dim=1))
            fake_score = D(torch.cat([fake_y, c], dim=1))
            d_loss = bce(real_score, torch.ones_like(real_score) * 0.9) + bce(fake_score, torch.zeros_like(fake_score))
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            z = torch.randn(bs, Z_DIM, device=device)
            fake_logits = G(torch.cat([z, c], dim=1))
            fake_probs = soft_date_probs(fake_logits)
            adv_loss = bce(D(torch.cat([fake_probs, c], dim=1)), torch.ones(bs, 1, device=device))
            sup_loss = supervised_loss(fake_logits, real_y)
            g_loss = 5.0 * sup_loss + 0.2 * adv_loss
            opt_g.zero_grad()
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_g.step()
            train_losses.append(g_loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = validation_supervised_loss(G, val_loader, device, "gan")
        print(f"[CGAN] epoch {epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        history.append({"model": "CGAN", "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
    return G, history


def train_tabulargan(train_loader, val_loader, cond_dim, date_dim, device, epochs, lr):
    G = TabularGANGenerator(cond_dim, date_dim).to(device)
    D = TabularGANDiscriminator(cond_dim, date_dim).to(device)
    opt_g = torch.optim.AdamW(G.parameters(), lr=lr, betas=(0.5, 0.999), weight_decay=1e-4)
    opt_d = torch.optim.AdamW(D.parameters(), lr=lr, betas=(0.5, 0.999), weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss()
    history = []

    for epoch in range(1, epochs + 1):
        train_losses = []
        for c, real_y in train_loader:
            c, real_y = c.to(device), real_y.to(device)
            bs = c.size(0)
            real_y_noisy = (real_y + 0.02 * torch.randn_like(real_y)).clamp(0.0, 1.0)

            z = torch.randn(bs, Z_DIM, device=device)
            fake_logits = G(torch.cat([z, c], dim=1))
            fake_y = gumbel_date_sample(fake_logits, tau=0.7).detach()
            d_loss = bce(D(torch.cat([real_y_noisy, c], dim=1)), torch.ones(bs, 1, device=device) * 0.9) + bce(
                D(torch.cat([fake_y, c], dim=1)), torch.zeros(bs, 1, device=device)
            )
            opt_d.zero_grad()
            d_loss.backward()
            opt_d.step()

            z = torch.randn(bs, Z_DIM, device=device)
            fake_logits = G(torch.cat([z, c], dim=1))
            fake_probs = soft_date_probs(fake_logits)
            day_logits, year_logits = split_logits(fake_logits)
            day_p = F.softmax(day_logits, dim=1)
            year_p = F.softmax(year_logits, dim=1)
            entropy = -(day_p * (day_p + 1e-8).log()).sum(dim=1).mean() - (year_p * (year_p + 1e-8).log()).sum(dim=1).mean()
            adv_loss = bce(D(torch.cat([fake_probs, c], dim=1)), torch.ones(bs, 1, device=device))
            sup_loss = supervised_loss(fake_logits, real_y)
            g_loss = 5.0 * sup_loss + 0.2 * adv_loss - 0.005 * entropy
            opt_g.zero_grad()
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_g.step()
            train_losses.append(g_loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = validation_supervised_loss(G, val_loader, device, "gan")
        print(f"[TabularGAN] epoch {epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        history.append({"model": "TabularGAN", "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
    return G, history


def train_wgan_gp(train_loader, val_loader, cond_dim, date_dim, device, epochs, lr):
    G = WGANGenerator(cond_dim, date_dim).to(device)
    C = WGANCritic(cond_dim, date_dim).to(device)
    opt_g = torch.optim.AdamW(G.parameters(), lr=lr, betas=(0.0, 0.9), weight_decay=1e-4)
    opt_c = torch.optim.AdamW(C.parameters(), lr=lr, betas=(0.0, 0.9), weight_decay=1e-4)
    history = []

    for epoch in range(1, epochs + 1):
        train_losses = []
        for c, real_y in train_loader:
            c, real_y = c.to(device), real_y.to(device)
            bs = c.size(0)

            for _ in range(2):
                z = torch.randn(bs, Z_DIM, device=device)
                fake_logits = G(torch.cat([z, c], dim=1))
                fake_y = gumbel_date_sample(fake_logits).detach()
                real_score = C(torch.cat([real_y, c], dim=1)).mean()
                fake_score = C(torch.cat([fake_y, c], dim=1)).mean()
                gp = gradient_penalty(C, real_y, fake_y, c, device)
                c_loss = fake_score - real_score + 10.0 * gp
                opt_c.zero_grad()
                c_loss.backward()
                torch.nn.utils.clip_grad_norm_(C.parameters(), 1.0)
                opt_c.step()

            z = torch.randn(bs, Z_DIM, device=device)
            fake_logits = G(torch.cat([z, c], dim=1))
            fake_probs = soft_date_probs(fake_logits)
            adv_loss = -C(torch.cat([fake_probs, c], dim=1)).mean()
            sup_loss = supervised_loss(fake_logits, real_y)
            g_loss = adv_loss + 5.0 * sup_loss
            opt_g.zero_grad()
            g_loss.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 1.0)
            opt_g.step()
            train_losses.append(g_loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = validation_supervised_loss(G, val_loader, device, "gan")
        print(f"[WGAN-GP] epoch {epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        history.append({"model": "WGAN-GP", "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
    return G, history


def train_cvae(train_loader, val_loader, cond_dim, date_dim, device, epochs, lr):
    model = CVAE(cond_dim, date_dim, latent_dim=64).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    history = []

    for epoch in range(1, epochs + 1):
        train_losses = []
        for c, real_y in train_loader:
            c, real_y = c.to(device), real_y.to(device)
            logits, mu, logvar = model(real_y, c)
            ce = supervised_loss(logits, real_y)
            recon = F.mse_loss(soft_date_probs(logits), real_y)
            kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = 5.0 * ce + recon + 0.01 * kl
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        train_loss = float(np.mean(train_losses))
        val_loss = validation_supervised_loss(model, val_loader, device, "cvae")
        print(f"[CVAE] epoch {epoch:03d} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        history.append({"model": "CVAE", "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss})
    return model, history


def main():
    parser = argparse.ArgumentParser(description="Train CGAN, TabularGAN, WGAN-GP, and CVAE in one file.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs for each model.")
    parser.add_argument("--batch-size", type=int, default=512, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate.")
    parser.add_argument("--data", type=str, default=None, help="Optional path to data.txt.")
    args = parser.parse_args()

    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    data_path = Path(args.data) if args.data else find_data_path()
    print("DATA_PATH:", data_path)

    df = load_dataframe(data_path)
    encoder = DateEncoder(df)
    dataset = DateDataset(df, encoder)

    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(SEED))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    print("Rows:", len(dataset), "Train:", len(train_ds), "Val:", len(val_ds))
    print("COND_DIM:", encoder.cond_dim, "DATE_DIM:", encoder.date_dim)

    all_history = []

    cgan, hist = train_cgan(train_loader, val_loader, encoder.cond_dim, encoder.date_dim, device, args.epochs, args.lr)
    all_history.extend(hist)

    tabgan, hist = train_tabulargan(train_loader, val_loader, encoder.cond_dim, encoder.date_dim, device, args.epochs, args.lr)
    all_history.extend(hist)

    wgan, hist = train_wgan_gp(train_loader, val_loader, encoder.cond_dim, encoder.date_dim, device, args.epochs, args.lr)
    all_history.extend(hist)

    cvae, hist = train_cvae(train_loader, val_loader, encoder.cond_dim, encoder.date_dim, device, args.epochs, args.lr)
    all_history.extend(hist)

    weights_dir = Path.cwd() / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)

    torch.save(cgan.state_dict(), weights_dir / "cgan_generator.pt")
    torch.save(tabgan.state_dict(), weights_dir / "tabulargan_generator.pt")
    torch.save(wgan.state_dict(), weights_dir / "wgangp_generator.pt")
    torch.save(cvae.state_dict(), weights_dir / "cvae_generator.pt")

    pd.DataFrame(all_history).to_csv(weights_dir / "loss_history.csv", index=False)

    print("Saved weights and loss history to", weights_dir)


if __name__ == "__main__":
    main()
