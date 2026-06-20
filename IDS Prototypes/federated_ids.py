import os
import glob
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

import flwr as fl

DATA_DIR = "./"   # change if needed
TARGET_COL = "attackType"
CLIENT_MAP = {
    "client1": "fused_drone_1_*.csv",
    "client2": "fused_drone_2_*.csv",
    "client3": "fused_drone_3_*.csv",
}

def load_client_data(pattern):
    files = glob.glob(os.path.join(DATA_DIR, pattern))
    df_list = [pd.read_csv(f) for f in files]
    return pd.concat(df_list, ignore_index=True)

def preprocess(df, scaler=None, label_enc=None, fit=False):
    df = df.copy()

    # drop timestamp
    if "timestamp" in df.columns:
        df.drop(columns=["timestamp"], inplace=True)

    # encode categorical columns
    cat_cols = ["mode", "armed", "system_status"]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                label_enc[col] = le
            else:
                df[col] = label_enc[col].transform(df[col])

    # target encoding
    if fit:
        y_enc = LabelEncoder()
        df[TARGET_COL] = y_enc.fit_transform(df[TARGET_COL])
        label_enc["target"] = y_enc
    else:
        df[TARGET_COL] = label_enc["target"].transform(df[TARGET_COL])

    X = df.drop(columns=[TARGET_COL]).fillna(0).values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.int64)

    if fit:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    return X, y, scaler, label_enc


class IDS_Dataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class IDSModel(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)

def train(model, loader, epochs=1):
    model.train()
    opt = optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    for _ in range(epochs):
        for X, y in loader:
            opt.zero_grad()
            out = model(X)
            loss = loss_fn(out, y)
            loss.backward()
            opt.step()

def evaluate(model, loader):
    model.eval()
    correct, total = 0, 0
    loss_fn = nn.CrossEntropyLoss()

    loss_total = 0

    with torch.no_grad():
        for X, y in loader:
            out = model(X)
            loss_total += loss_fn(out, y).item()
            preds = torch.argmax(out, dim=1)
            correct += (preds == y).sum().item()
            total += len(y)

    return loss_total / len(loader), correct / total

class IDSClient(fl.client.NumPyClient):
    def __init__(self, model, train_loader, test_loader):
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader

    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in self.model.state_dict().items()]

    def set_parameters(self, parameters):
        state_dict = self.model.state_dict()
        for k, v in zip(state_dict.keys(), parameters):
            state_dict[k] = torch.tensor(v)
        self.model.load_state_dict(state_dict)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        train(self.model, self.train_loader, epochs=1)
        return self.get_parameters(config), len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, acc = evaluate(self.model, self.test_loader)
        return loss, len(self.test_loader.dataset), {"accuracy": acc}

def run_client(client_id, pattern):
    df = load_client_data(pattern)

    global scaler, label_enc
    if not hasattr(run_client, "fitted"):
        scaler, label_enc = None, {}

    X, y, scaler, label_enc = preprocess(
        df,
        scaler=scaler,
        label_enc=label_enc,
        fit=(not hasattr(run_client, "fitted"))
    )
    run_client.fitted = True

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    train_ds = IDS_Dataset(X_train, y_train)
    test_ds = IDS_Dataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=64)

    model = IDSModel(input_dim=X.shape[1], num_classes=len(np.unique(y)))

    fl.client.start_numpy_client(
        server_address="127.0.0.1:8080",
        client=IDSClient(model, train_loader, test_loader)
    )

def start_server():
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        min_fit_clients=3,
        min_available_clients=3,
        evaluate_metrics_aggregation_fn=lambda metrics: {
            "accuracy": sum(m["accuracy"] for _, m in metrics) / len(metrics)
        }
    )

    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=10),
        strategy=strategy
    )

if __name__ == "__main__":
    import sys

    if sys.argv[1] == "server":
        start_server()

    elif sys.argv[1] == "client1":
        run_client("client1", CLIENT_MAP["client1"])

    elif sys.argv[1] == "client2":
        run_client("client2", CLIENT_MAP["client2"])

    elif sys.argv[1] == "client3":
        run_client("client3", CLIENT_MAP["client3"])
