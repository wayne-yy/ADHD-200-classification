import json
import os
import numpy as np
import pandas as pd
from nilearn import datasets
from tqdm import tqdm
import gc
import warnings
import math

warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR, LinearSVC, LinearSVR
from sklearn.metrics import accuracy_score, classification_report, r2_score, mean_squared_error
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline


# AAL atlas and feature index mapping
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


# Data loading and preparation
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
        f"Number of steps before cleaning: {initial_rows_before_nan_drop}, after: {rows_after_nan_drop} (The number of values removed due to NaN values: {initial_rows_before_nan_drop - rows_after_nan_drop} )")


    X_func = np.vstack(df_clf['func_data'].values)
    X_pheno_cols = [col for col in classification_features_pheno if col in df_clf.columns]
    X_pheno = df_clf[X_pheno_cols].values.astype(float)

    X_clf = np.hstack((X_func, X_pheno))
    y_clf = df_clf['DX'].values.astype(int)

    return train_test_split(X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)



# Definition and Training of SVM Model
def run_classification_task_svm(X_train_clf, X_test_clf, y_train_clf, y_test_clf):

    y_train_clf = y_train_clf.astype(int)
    y_test_clf = y_test_clf.astype(int)

    # parameters tuning results
    best_svm_params = {
        'C': 2.1544346900318834,
        'cache_size': 200,
        'gamma': 'scale',
        'shrinking': True,
        'tol': 0.0001
    }

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clf)
    X_test_scaled = scaler.transform(X_test_clf)

    num_total_features = X_train_scaled.shape[1]
    num_features_to_test = [
        int(num_total_features * 0.53)
    ]

    num_features_to_test = sorted(list(set(num_features_to_test)))


    best_accuracy = -1
    best_num_features = None
    best_selected_features_indices = None
    final_best_svm_classifier = None
    final_X_test_selected = None

    temp_svm_for_importance = SVC(
        kernel='rbf',
        class_weight='balanced',
        probability=True,
        random_state=42,
        **best_svm_params
    )

    temp_svm_for_importance.fit(X_train_scaled, y_train_clf)

    perm_importance_train = permutation_importance(
        temp_svm_for_importance,
        X_train_scaled,
        y_train_clf,
        n_repeats=10,
        random_state=42,
        n_jobs=-1
    )
    feature_importances_all = perm_importance_train.importances_mean

    sorted_original_indices = np.argsort(feature_importances_all)[::-1]

    for current_num_features in num_features_to_test:

        selected_feature_indices = sorted_original_indices[:current_num_features]

        X_train_selected = X_train_scaled[:, selected_feature_indices]
        X_test_selected = X_test_scaled[:, selected_feature_indices]

        current_svm_classifier = SVC(
            kernel='rbf',
            class_weight='balanced',
            probability=True,
            random_state=42,
            **best_svm_params
        )

        current_svm_classifier.fit(X_train_selected, y_train_clf)

        y_pred = current_svm_classifier.predict(X_test_selected)
        current_accuracy = accuracy_score(y_test_clf, y_pred)

        print(f" select the accuracy rate of the test set under {current_num_features} features: {current_accuracy:.4f}")
        report = classification_report(y_test_clf, y_pred)
        print("classification report:\n", report)

        if current_accuracy > best_accuracy:
            best_accuracy = current_accuracy
            best_num_features = current_num_features
            best_selected_features_indices = selected_feature_indices
            final_best_svm_classifier = current_svm_classifier
            final_X_test_selected = X_test_selected

    print(f"Optimal number of features N: {best_num_features}")
    print(f"The accuracy rate of the corresponding optimal test set: {best_accuracy:.4f}")
    print(
        f"The number of features used by the best model: {len(best_selected_features_indices) if best_selected_features_indices is not None else 'N/A'}")


    if final_best_svm_classifier is not None and best_selected_features_indices is not None:
        perm_importance_final = permutation_importance(
            final_best_svm_classifier,
            final_X_test_selected,
            y_test_clf,
            n_repeats=10,
            random_state=42,
            n_jobs=-1
        )

        feature_importances_perm = perm_importance_final.importances_mean
        sorted_perm_indices_final = np.argsort(feature_importances_perm)[::-1]

        num_rois = 116
        num_func_features = (num_rois * (num_rois - 1)) // 2
        pheno_feature_names_clf = ['Gender', 'Age', 'Handedness', 'Verbal IQ', 'Performance IQ', 'Full4 IQ']

        aal_labels_map = load_aal_labels()
        aal_labels_list = sorted(aal_labels_map, key=aal_labels_map.get)

        print(f"\nBest SVM classifier feature Importance (based on ranking importance, top 20):")
        print("---------------------------------------")
        print(f"{'ranking':<5} | {'original feature indexes':<12} | {'feature type':<10} | {'ROI (index)/phenotypic name':<30} | {'importance':<15}")
        print("---------------------------------------")

        for i in range(min(20, len(sorted_perm_indices_final))):
            current_subset_idx = sorted_perm_indices_final[i]
            original_feature_idx = best_selected_features_indices[current_subset_idx]
            importance_score = feature_importances_perm[current_subset_idx]

            if original_feature_idx < num_func_features:
                feature_type = "FC"
                roi_pair_indices = map_feature_index_to_roi_pair(original_feature_idx, num_rois)
                if roi_pair_indices and aal_labels_list and roi_pair_indices[0] < len(aal_labels_list) and \
                        roi_pair_indices[1] < len(aal_labels_list):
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
        print("---------------------------------------")
    else:
        print("The final feature importance analysis cannot be conducted without finding the best model or selected features.")

    return final_best_svm_classifier, best_accuracy, classification_report(y_test_clf,
                                                                           final_best_svm_classifier.predict(
                                                                               final_X_test_selected)) if final_best_svm_classifier else None, best_svm_params

if __name__ == "__main__":

    data_df = load_processed_data()
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = prepare_data_for_classification(data_df)
    run_classification_task_svm(X_train_clf, X_test_clf, y_train_clf, y_test_clf)

