import os
import random

import numpy as np
import pandas as pd
from nilearn import datasets
from tqdm import tqdm
import gc
import warnings
import math
import json
import copy

warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_squared_error
from sklearn.inspection import permutation_importance

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(42)

def load_aal_labels():
    try:
        atlas = datasets.fetch_atlas_aal()
        labels = atlas.labels
        return {label: i for i, label in enumerate(labels)}
    except Exception as e:
        print(f"error: {e}")
        return None


def map_feature_index_to_roi_pair(feature_index, num_rois):
    if feature_index < num_rois * (num_rois - 1) / 2:
        k = 0
        for i in range(num_rois - 1):
            for j in range(i + 1, num_rois):
                if k == feature_index:
                    return (i, j)
                k += 1
    return None


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(0.1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels)
            )
    def forward(self, x):
        identity = x
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample:
            identity = self.downsample(identity)
        out += identity
        out = self.act(out)
        return out


TOP_N_LIST = [2500]
NOISE_STD = 0.01
FC_FEATURE_DIM = (116 * 115) // 2
PHENO_DIM = 6

class FC_2DCNN(nn.Module):
    def __init__(self, num_classes=2, selected_fc_indices=None, dropout1=0.69, dropout2=0.4):
        super(FC_2DCNN, self).__init__()
        self.num_fc_features = FC_FEATURE_DIM
        self.pheno_dim = PHENO_DIM
        self.selected_fc_indices = selected_fc_indices

        channels = [32, 64, 128, 256]

        self.features = nn.Sequential(
            nn.Conv2d(1, channels[0], kernel_size=3, padding=1),
            nn.BatchNorm2d(channels[0]),
            nn.LeakyReLU(0.1),
            ResidualBlock(channels[0], channels[0]),
            nn.MaxPool2d(2),

            ResidualBlock(channels[0], channels[1], stride=2),
            ResidualBlock(channels[1], channels[1]),
            nn.MaxPool2d(2),

            ResidualBlock(channels[1], channels[2], stride=2),
            ResidualBlock(channels[2], channels[2]),

            ResidualBlock(channels[2], channels[3], stride=2),
            ResidualBlock(channels[3], channels[3]),

            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(channels[3], 128, kernel_size=1),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.Linear(128 + self.pheno_dim, 256),
            nn.Dropout(dropout1),
            nn.LeakyReLU(0.1),
            nn.Linear(256, 128),
            nn.Dropout(dropout2),
            nn.LeakyReLU(0.1),
            nn.Linear(128, num_classes)
        )

    def _reconstruct_fc_matrix(self, x_flat):
        batch_size = x_flat.size(0)
        if self.selected_fc_indices is not None:
            N = len(self.selected_fc_indices)
            fc_features = x_flat[:, :N]
            pheno_features = x_flat[:, N:]
            matrix = torch.zeros(batch_size, 116, 116, device=x_flat.device)
            triu_indices = torch.triu_indices(116, 116, offset=1)
            matrix[:, triu_indices[0][self.selected_fc_indices], triu_indices[1][self.selected_fc_indices]] = fc_features
            matrix = matrix + matrix.transpose(1, 2)
            return matrix.unsqueeze(1), pheno_features
        else:
            fc_features = x_flat[:, :self.num_fc_features]
            pheno_features = x_flat[:, self.num_fc_features:]
            matrix = torch.zeros(batch_size, 116, 116, device=x_flat.device)
            triu_indices = torch.triu_indices(116, 116, offset=1)
            matrix[:, triu_indices[0], triu_indices[1]] = fc_features
            matrix = matrix + matrix.transpose(1, 2)
            return matrix.unsqueeze(1), pheno_features

    def forward(self, x, task_type="classification"):
        if len(x.shape) == 2:
            fc_matrix, pheno_features = self._reconstruct_fc_matrix(x)
        else:
            fc_matrix = x
            pheno_features = None

        features = self.features(fc_matrix)
        features = torch.flatten(features, 1)  # shape: (batch, 128)

        if pheno_features is not None:
            features = torch.cat([features, pheno_features], dim=1)  # (batch, 134)

        if task_type == "classification":
            return self.classifier(features)
        elif task_type == "regression":
            return self.regressor(features)

def train_cnn(model, train_loader, optimizer, criterion, device, task_type="classification"):
    model.train()
    running_loss = 0.0
    for inputs, labels in train_loader:
        inputs, labels = inputs.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(inputs, task_type)

        if task_type == "classification":
            loss = criterion(outputs, labels.long())
        elif task_type == "regression":
            loss = criterion(outputs.squeeze(), labels.float())

        loss.backward()
        optimizer.step()
        running_loss += loss.item() * inputs.size(0)
    return running_loss / len(train_loader.dataset)


def evaluate_cnn(model, val_loader, criterion, device, task_type="classification"):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs, task_type)

            if task_type == "classification":
                loss = criterion(outputs, labels.long())
                _, predicted = torch.max(outputs.data, 1)
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
            elif task_type == "regression":
                loss = criterion(outputs.squeeze(), labels.float())
                all_preds.extend(outputs.squeeze().cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            running_loss += loss.item() * inputs.size(0)

    avg_loss = running_loss / len(val_loader.dataset)
    return avg_loss, np.array(all_preds), np.array(all_labels)


def load_processed_data(parquet_path="processed_adhd200_data.parquet"):

    try:
        df = pd.read_parquet(parquet_path, engine='pyarrow')
        return df
    except Exception as e:
        print(f"error: {e}")
        return None


def prepare_data_for_classification(df):
    df_clf = df.copy()

    df_clf['DX'] = df_clf['DX'].astype(str)
    dx_mapping = {'0': 0, '1': 1, '2': 1, '3': 1}
    df_clf['DX'] = df_clf['DX'].map(dx_mapping)
    df_clf.dropna(subset=['DX'], inplace=True)
    df_clf['DX'] = df_clf['DX'].astype(int)

    if df_clf.empty:
        print("The data required for the classification task is empty after cleaning, making it impossible to perform the classification task")
        return None, None, None, None

    classification_features_pheno = ['Gender', 'Age', 'Handedness', 'Verbal IQ', 'Performance IQ', 'Full4 IQ']
    df_clf['Gender'] = pd.to_numeric(df_clf['Gender'], errors='coerce')

    df_clf['Handedness'] = pd.to_numeric(df_clf['Handedness'], errors='coerce')

    condition_to_be_2 = (~df_clf['Handedness'].isin([0.0, 1.0])) & (df_clf['Handedness'].notna())
    df_clf.loc[condition_to_be_2, 'Handedness'] = 2.0

    for col in ['Age', 'Verbal IQ', 'Performance IQ', 'Full4 IQ']:
        if col in df_clf.columns:
            df_clf[col] = pd.to_numeric(df_clf[col], errors='coerce')
            df_clf[col] = df_clf[col].apply(lambda x: np.nan if x < 0 else x)

    required_cols_for_clf = ['func_data', 'DX'] + [col for col in classification_features_pheno if
                                                   col in df_clf.columns]

    initial_rows_before_nan_drop = df_clf.shape[0]
    df_clf.dropna(subset=required_cols_for_clf, inplace=True)
    rows_after_nan_drop = df_clf.shape[0]
    print(
        f"Number of steps before cleaning: {initial_rows_before_nan_drop}, after: {rows_after_nan_drop} (The number of values removed due to NaN values {initial_rows_before_nan_drop - rows_after_nan_drop})")

    if df_clf.empty:
        print("The data required for the classification task is empty after cleaning, making it impossible to perform the classification task")
        return None, None, None, None

    X_func = np.vstack(df_clf['func_data'].values)
    X_pheno_cols = [col for col in classification_features_pheno if col in df_clf.columns]
    X_pheno = df_clf[X_pheno_cols].values.astype(float)

    X_clf = np.hstack((X_func, X_pheno))
    y_clf = df_clf['DX'].values.astype(int)

    return train_test_split(X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)


def add_noise_to_fc_features(X, std=NOISE_STD):
    X_noised = X.copy()
    noise = np.random.normal(0, std, size=X_noised[:, :6670].shape)
    X_noised[:, :6670] += noise
    return X_noised

def run_classification_task_cnn(X_train_clf, X_test_clf, y_train_clf, y_test_clf, top_n_fc_indices=None):

    if X_train_clf is None or y_train_clf is None or X_train_clf.size == 0:
        return None, None, None, None

    X_train_clf = add_noise_to_fc_features(X_train_clf, std=NOISE_STD)
    scaler_clf = StandardScaler()
    X_train_clf_scaled = scaler_clf.fit_transform(X_train_clf)
    X_test_clf_scaled = scaler_clf.transform(X_test_clf)

    X_train_tensor = torch.tensor(X_train_clf_scaled, dtype=torch.float32)
    y_train_tensor = torch.tensor(y_train_clf, dtype=torch.long)
    X_test_tensor = torch.tensor(X_test_clf_scaled, dtype=torch.float32)
    y_test_tensor = torch.tensor(y_test_clf, dtype=torch.long)
    train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
    test_dataset = TensorDataset(X_test_tensor, y_test_tensor)
    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device usage: {device}")
    num_classes = len(np.unique(y_train_clf))
    model = FC_2DCNN(
        num_classes=num_classes,
        selected_fc_indices=top_n_fc_indices,
        dropout1=0.4,
        dropout2=0.3
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=7e-5, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    num_epochs = 200
    best_acc = 0.0
    best_model_wts = copy.deepcopy(model.state_dict())
    patience = 15
    patience_counter = 0
    print(f"start training classification model，total {num_epochs} rounds...")
    for epoch in tqdm(range(num_epochs), desc="CNN classification training"):
        train_loss = train_cnn(model, train_loader, optimizer, criterion, device, "classification")
        val_loss, val_pred, val_true = evaluate_cnn(model, test_loader, criterion, device, "classification")
        val_acc = accuracy_score(val_true, val_pred)
        scheduler.step()
        if val_acc > best_acc:
            best_acc = val_acc
            best_model_wts = copy.deepcopy(model.state_dict())
            patience_counter = 0
            torch.save(model.state_dict(), "best_2dcnn_clf_model.pth")
            print(f"Epoch {epoch + 1}: Save the best model and verify the accuracy rate: {val_acc:.4f}")
        else:
            patience_counter += 1
        if patience_counter >= patience:
            print(f"Early stop trigger, early termination of training. Optimal verification accuracy rate: {best_acc:.4f}")
            break
    model.load_state_dict(best_model_wts)
    test_loss, y_pred, y_true = evaluate_cnn(model, test_loader, criterion, device, "classification")
    accuracy = accuracy_score(y_true, y_pred)
    report = classification_report(y_true, y_pred)
    print(f"\nloss: {test_loss:.4f}")
    print(f"accuracy: {accuracy:.4f}")
    print("classification report:\n", report)
    X_test_used = X_test_clf_scaled

    feat_imp_result = analyze_feature_importance(model, X_test_used, y_test_clf, scaler_clf, device, "classification")
    return accuracy, feat_imp_result, scaler_clf, model


def analyze_feature_importance(model, X_test, y_test, scaler, device, task_type):
    model = model.to(device)

    max_samples = min(100, len(X_test))
    n_features = X_test.shape[1]
    n_top_features = min(30, n_features)

    print(f"\n进行特征重要性分析（使用{max_samples}个样本，分析前{n_top_features}个特征）...")

    with torch.no_grad():
        first_layer = model.features[0]
        if isinstance(first_layer, nn.Conv2d):
            weights = first_layer.weight.abs().mean(dim=(0, 2, 3)).cpu().numpy()
            weights = np.pad(weights, (0, n_features - len(weights)))
        elif isinstance(first_layer, nn.Linear):
            weights = first_layer.weight.abs().mean(dim=0).cpu().numpy()
        else:
            weights = np.ones(n_features)

        important_indices = np.argsort(weights)[-n_top_features:]

    def score_fn(X, y):
        X_scaled = scaler.transform(X)
        X_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(device)
        with torch.no_grad():
            outputs = model(X_tensor, task_type)
            if task_type == "classification":
                y_pred = outputs.argmax(dim=1).cpu().numpy()
                return accuracy_score(y, y_pred)
            else:
                y_pred = outputs.squeeze().cpu().numpy()
                return r2_score(y, y_pred)


    try:
        base_score = score_fn(X_test[:max_samples], y_test[:max_samples])
        print(f"基准分数: {base_score:.4f}")

        importances = np.zeros(n_features)
        stds = np.zeros(n_features)

        for i, idx in enumerate(important_indices):
            X_permuted = X_test[:max_samples].copy()
            original_col = X_permuted[:, idx].copy()

            np.random.shuffle(X_permuted[:, idx])
            perm_score = score_fn(X_permuted, y_test[:max_samples])
            importances[idx] = base_score - perm_score


        top_indices = np.argsort(importances)[::-1][:10]
        aal_labels = load_aal_labels() or {}
        pheno_names = ['Gender', 'Age', 'Handedness', 'Verbal_IQ', 'Performance_IQ', 'Full4_IQ']

        print("\n=== important features ===")
        print(f"{'ranking':<5}{'index':<10}{'type':<15}{'description':<25}{'importance':<10}")
        print("-" * 60)

        for rank, idx in enumerate(top_indices, 1):
            if idx < FC_FEATURE_DIM:
                i, j = map_feature_index_to_roi_pair(idx, 116)
                desc = f"{aal_labels.get(i, f'ROI{i}')}-{aal_labels.get(j, f'ROI{j}')}"
                feat_type = "FC"
            else:
                pheno_idx = idx - FC_FEATURE_DIM
                desc = pheno_names[pheno_idx] if pheno_idx < len(pheno_names) else f"phenotypic{pheno_idx}"
                feat_type = "phenotypic"

            print(f"{rank:<5}{idx:<10}{feat_type:<15}{desc:<25}{importances[idx]:.4f}")

        return {
            'importances': importances,
            'std': stds,
            'top_features': top_indices.tolist(),
            'analyzed_features': important_indices.tolist()
        }

    except Exception as e:
        print(f"Analysis failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return None

if __name__ == "__main__":
    data_df = load_processed_data()

    if data_df is not None:
        X_train_clf, X_test_clf, y_train_clf, y_test_clf = prepare_data_for_classification(data_df)

        if X_train_clf is not None and X_train_clf.size > 0:
            N = 2500

            acc_all, feat_imp_result_all, scaler_clf, model_all = run_classification_task_cnn(
                X_train_clf, X_test_clf, y_train_clf, y_test_clf
            )

            fc_importances = feat_imp_result_all['importances'][:FC_FEATURE_DIM]
            top_indices_all = np.argsort(fc_importances)[::-1]
            top_n_fc_indices = top_indices_all[:N].copy()

            X_train_topN = np.hstack([
                X_train_clf[:, top_n_fc_indices],
                X_train_clf[:, FC_FEATURE_DIM:FC_FEATURE_DIM + PHENO_DIM]
            ])
            X_test_topN = np.hstack([
                X_test_clf[:, top_n_fc_indices],
                X_test_clf[:, FC_FEATURE_DIM:FC_FEATURE_DIM + PHENO_DIM]
            ])

            acc_topN, feat_imp_result_topN, _, model_topN = run_classification_task_cnn(
                X_train_topN, X_test_topN, y_train_clf, y_test_clf,
                top_n_fc_indices=top_n_fc_indices
            )
            print(f"\nThe final model training is completed(N=2500), accuracy: {acc_topN:.4f}")

            atlas = datasets.fetch_atlas_aal()
            aal_labels = atlas.labels
            triu_indices = np.triu_indices(116, k=1)

            top20_relative = np.argsort(feat_imp_result_topN['importances'][:N])[-20:][::-1]
            top20_indices = [top_n_fc_indices[i] for i in top20_relative]

            for rank, idx in enumerate(top20_indices, 1):
                i, j = triu_indices[0][idx], triu_indices[1][idx]
                name_i = aal_labels[i] if i < len(aal_labels) else f"ROI{i}"
                name_j = aal_labels[j] if j < len(aal_labels) else f"ROI{j}"
                print(f"{rank:2d}. {name_i} - {name_j}")
