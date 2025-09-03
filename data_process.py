import os
import numpy as np
import pandas as pd
from nilearn import datasets, input_data, connectome
from tqdm import tqdm
from joblib import Parallel, delayed
import gc
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="joblib")

# Data loading, feature extraction and phenotypic data merging
def _process_subject_and_get_features_with_id(subject_id, fmri_file, atlas_filename):

    try:
        masker = input_data.NiftiLabelsMasker(
            labels_img=atlas_filename,
            standardize=True,
            resampling_target="labels",
            interpolation='nearest'
        )

        time_series = masker.fit_transform(fmri_file)

        corr_measure = connectome.ConnectivityMeasure(
            kind='correlation',
            vectorize=True,
            discard_diagonal=True
        )

        connectivity = corr_measure.fit_transform([time_series])[0]

        return subject_id, connectivity, True
    except Exception as e:
        print(f"Deal with the subjects {subject_id} 's file {fmri_file} error: {e}")
        return subject_id, None, False


def load_and_merge_data_batched(dataset_root, pheno_path, n_jobs_limit=4, batch_size=50):

    try:
        pheno_data_full = pd.read_csv(pheno_path, sep='\t')
        pheno_data_full['ScanDir ID'] = pheno_data_full['ScanDir ID'].astype(str).str.zfill(7)
        pheno_data_full['ScanDir ID'] = 'sub-' + pheno_data_full['ScanDir ID']

    except Exception as e:
        print(f"error: {e}")
        return pd.DataFrame()

    try:
        atlas = datasets.fetch_atlas_aal()
        atlas_filename = atlas.maps
    except Exception as e:
        print(f"error: {e}")
        return pd.DataFrame()

    subjects_in_current_batch = []
    fmri_files_in_current_batch = []

    for f_name in os.listdir(dataset_root):
        f_path = os.path.join(dataset_root, f_name)
        if os.path.isfile(f_path) and f_name.startswith('sub-'):
            subject_id = f_name.split('_')[0]
            subjects_in_current_batch.append(subject_id)
            fmri_files_in_current_batch.append(f_path)

    print(f"{len(subjects_in_current_batch)} subjects were found in the current batch for processing")

    tasks = []
    for sub_id, fmri_file in zip(subjects_in_current_batch, fmri_files_in_current_batch):
        if sub_id in pheno_data_full['ScanDir ID'].values:
            tasks.append(delayed(_process_subject_and_get_features_with_id)(sub_id, fmri_file, atlas_filename))
        else:
            print(f"subject {sub_id} 's fMRI file is found ({fmri_file})，but the corresponding Participant_ID was not found in the phenotypic file. will skip")

    processed_results_with_id = []
    for i in tqdm(range(0, len(tasks), batch_size), desc="Processing batch"):
        batch_tasks = tasks[i:i + batch_size]
        batch_results = Parallel(n_jobs=n_jobs_limit)(batch_tasks)
        processed_results_with_id.extend(batch_results)
        gc.collect()

    final_processed_data = []
    for subject_id, connectivity_vector, success_flag in processed_results_with_id:
        if success_flag:
            pheno_row = pheno_data_full[pheno_data_full['ScanDir ID'] == subject_id]
            if not pheno_row.empty:
                subject_data = pheno_row.iloc[0].to_dict()
                subject_data['func_data'] = connectivity_vector
                final_processed_data.append(subject_data)
            else:
                print(f"FC of subject {subject_id} has been extracted，but its phenotypic data were not found，will skip")
        else:
            print(f"the data process of subject {subject_id} is failed, will skip")

    if not final_processed_data:
        return pd.DataFrame()

    df_processed_current_batch = pd.DataFrame(final_processed_data)
    print(f"The current batch processing has been completed {len(df_processed_current_batch)}")
    return df_processed_current_batch

if __name__ == "__main__":

    dataset_root = "dataset"

    pheno_path = os.path.join("adhd200_preprocessed_phenotypics.tsv")

    output_parquet_path = "processed_adhd200_data.parquet"

    N_JOBS_LIMIT = int(os.environ.get('N_JOBS_LIMIT', 2))
    BATCH_SIZE = int(os.environ.get('BATCH_SIZE', 25))

    df_processed_current_batch = load_and_merge_data_batched(dataset_root, pheno_path,
                                                             n_jobs_limit=N_JOBS_LIMIT,
                                                             batch_size=BATCH_SIZE)

    if not df_processed_current_batch.empty:
        df_processed_current_batch['func_data'] = df_processed_current_batch['func_data'].apply(
            lambda x: np.array(x, dtype=np.float32))

        if os.path.exists(output_parquet_path):
            try:
                existing_df = pd.read_parquet(output_parquet_path, engine='pyarrow')

                df_processed_current_batch = df_processed_current_batch.reindex(columns=existing_df.columns,
                                                                                fill_value=np.nan)
                df_combined = pd.concat([existing_df, df_processed_current_batch], ignore_index=True)
                df_combined.to_parquet(output_parquet_path, index=False, engine='pyarrow')

            except Exception as e:
                print(f"error: {e}")
        else:
            df_processed_current_batch.to_parquet(output_parquet_path, index=False, engine='pyarrow')

    else:
        print("\nNo data has been successfully processed in the current batch")