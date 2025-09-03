
import os
import numpy as np
import pandas as pd
from nilearn import datasets
from tqdm import tqdm
import gc
import warnings
import math

warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel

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

    classification_features_pheno = ['Gender', 'Age', 'Handedness', 'Verbal IQ', 'Performance IQ', 'Full4 IQ']

    df_clf['Gender'] = pd.to_numeric(df_clf['Gender'], errors='coerce')
    df_clf.dropna(subset=['Gender'], inplace=True)

    df_clf['Handedness'] = pd.to_numeric(df_clf['Handedness'], errors='coerce')

    condition_to_be_2 = (~df_clf['Handedness'].isin([0.0, 1.0])) & (df_clf['Handedness'].notna())
    df_clf.loc[condition_to_be_2, 'Handedness'] = 2.0

    df_clf.dropna(subset=['Handedness'], inplace=True)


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
        f"Number of steps before cleaning: {initial_rows_before_nan_drop}, after: {rows_after_nan_drop} (The number of values removed due to NaN values: {initial_rows_before_nan_drop - rows_after_nan_drop} )。")


    X_func = np.vstack(df_clf['func_data'].values)
    X_pheno_cols = [col for col in classification_features_pheno if col in df_clf.columns]
    X_pheno = df_clf[X_pheno_cols].values.astype(float)

    X_clf = np.hstack((X_func, X_pheno))
    y_clf = df_clf['DX'].values.astype(int)

    return train_test_split(X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)


def run_classification_task_rf(X_train_clf, X_test_clf, y_train_clf, y_test_clf, importance_threshold_percentage):

    y_train_clf = y_train_clf.astype(int)
    y_test_clf = y_test_clf.astype(int)

    # parameters tuning results
    best_params = {
        'bootstrap': True,
        'max_depth': 10,
        'max_features': 'sqrt',
        'min_samples_leaf': 4,
        'min_samples_split': 10,
        'n_estimators': 100
    }

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clf)
    X_test_scaled = scaler.transform(X_test_clf)

    temp_rf = RandomForestClassifier(random_state=42, class_weight='balanced', **best_params)
    temp_rf.fit(X_train_scaled, y_train_clf)

    feature_importances = temp_rf.feature_importances_
    sorted_indices = np.argsort(feature_importances)[::-1]
    sorted_importances = feature_importances[sorted_indices]

    cumulative_importances = np.cumsum(sorted_importances)

    num_features_to_select = np.where(cumulative_importances >= importance_threshold_percentage)[0]
    if len(num_features_to_select) > 0:
        num_features_to_select = num_features_to_select[0] + 1
    else:
        num_features_to_select = X_train_scaled.shape[1]

    num_features_to_select = max(1, min(num_features_to_select, X_train_scaled.shape[1]))

    print(f"The number of original features: {X_train_clf.shape[1]}")
    print(f"According to cumulative importance {importance_threshold_percentage * 100:.0f}%，will choose {num_features_to_select} features。")

    selected_feature_indices = sorted_indices[:num_features_to_select]

    X_train_selected = X_train_scaled[:, selected_feature_indices]
    X_test_selected = X_test_scaled[:, selected_feature_indices]

    print(f"The number of selected features: {X_train_selected.shape[1]}")

    rf_classifier = RandomForestClassifier(random_state=42, class_weight='balanced', **best_params)


    rf_classifier.fit(X_train_selected, y_train_clf)

    y_pred_clf = rf_classifier.predict(X_test_selected)

    accuracy = accuracy_score(y_test_clf, y_pred_clf)
    report = classification_report(y_test_clf, y_pred_clf)

    print(f"\naccuracy: {accuracy:.4f}")
    print("classification report:\n", report)

    rf_clf_importances = rf_classifier.feature_importances_

    num_rois = 116
    num_func_features = (num_rois * (num_rois - 1)) // 2
    pheno_feature_names_clf = ['Gender', 'Age', 'Handedness', 'Verbal IQ', 'Performance IQ', 'Full4 IQ']

    aal_labels_map = load_aal_labels()
    aal_labels_list = sorted(aal_labels_map, key=aal_labels_map.get)

    print(f"\nBest SVM classifier feature Importance (based on ranking importance, top 20):")
    print("---------------------------------------")
    print(f"{'ranking':<5} | {'original feature indexes':<12} | {'feature type':<10} | {'ROI (index)/phenotypic name':<30} | {'importance':<15}")
    print("---------------------------------------")

    sorted_current_importance_indices = np.argsort(rf_clf_importances)[::-1]  # 这是在精简后的X_train_selected中的索引

    for i in range(20):
        if i >= len(sorted_current_importance_indices):
            break

        current_subset_idx = sorted_current_importance_indices[i]
        original_feature_idx = selected_feature_indices[current_subset_idx]
        importance_score = rf_clf_importances[current_subset_idx]

        if original_feature_idx < num_func_features:
            feature_type = "FC"
            roi_pair_indices = map_feature_index_to_roi_pair(original_feature_idx, num_rois)
            if roi_pair_indices and aal_labels_list and roi_pair_indices[0] < len(aal_labels_list) and roi_pair_indices[
                1] < len(aal_labels_list):
                roi1_name = aal_labels_list[roi_pair_indices[0]]
                roi2_name = aal_labels_list[roi_pair_indices[1]]
                feature_info = f"{roi1_name}-{roi2_name} ({roi_pair_indices[0]},{roi_pair_indices[1]})"
            else:
                feature_info = f"ROI pair ({roi_pair_indices[0]},{roi_pair_indices[1]})" if roi_pair_indices else "N/A"
        else:
            feature_type = "phenotypic"
            pheno_idx = original_feature_idx - num_func_features
            if pheno_idx < len(pheno_feature_names_clf):
                feature_info = pheno_feature_names_clf[pheno_idx]
            else:
                feature_info = f"Unknown Pheno Feature {pheno_idx}"

        print(
            f"{i + 1:<5} | {original_feature_idx:<12} | {feature_type:<10} | {feature_info:<30} | {importance_score:.6f}")

    return rf_classifier, accuracy, report, best_params

if __name__ == "__main__":

    data_df = load_processed_data()

    X_train_clf, X_test_clf, y_train_clf, y_test_clf = prepare_data_for_classification(data_df)
    run_classification_task_rf(X_train_clf, X_test_clf, y_train_clf, y_test_clf,
                               importance_threshold_percentage=0.56)

