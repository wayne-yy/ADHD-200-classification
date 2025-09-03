import pandas as pd
import numpy as np
from nilearn import datasets, plotting, image
import matplotlib.pyplot as plt
from collections import defaultdict

def visualize_region_heatmap():

    csv_file = 'RF.csv'
    try:
        df = pd.read_csv(csv_file)
        df.columns = [col.strip() for col in df.columns]
        df['Name'] = df['Name'].astype(str).str.strip()
        fc_data = df[df['Feature type'] == 'FC'].copy()

        region_importance = defaultdict(float)

        for _, row in fc_data.iterrows():
            parts = row['Name'].split('-')
            if len(parts) != 2:
                continue

            importance = row['Importance']
            region1 = parts[0].strip()
            region2 = parts[1].strip()

            region_importance[region1] += importance
            region_importance[region2] += importance

        atlas = datasets.fetch_atlas_aal()
        aal_map_img = image.load_img(atlas.maps)
        aal_map_data = aal_map_img.get_fdata()
        aal_labels = atlas.labels

        stat_map_data = np.zeros_like(aal_map_data)

        label_to_index_val = {label.replace(' ', '_'): i + 1 for i, label in enumerate(aal_labels)}

        unmatched_regions = set()
        for region_name, total_importance in region_importance.items():
            index_val = label_to_index_val.get(region_name)
            if index_val is not None:
                stat_map_data[aal_map_data == index_val] = total_importance
            else:
                unmatched_regions.add(region_name)


        stat_map_img = image.new_img_like(aal_map_img, stat_map_data)

        display = plotting.plot_stat_map(
            stat_map_img,
            title="Regional Importance Heatmap (AAL-116)",
            cmap="plasma",
            threshold=1e-6,
            colorbar=True
        )

        output_filename = 'brain_region_heatmap_voxel.png'
        display.savefig(output_filename, dpi=300)

        plotting.show()

    except Exception as e:
        print(f"error: {e}")

def visualize_connectivity():

    csv_file = 'RF.csv'

    try:

        df = pd.read_csv(csv_file)

        df.columns = [col.strip() for col in df.columns]
        df['Name'] = df['Name'].astype(str).str.strip()

        fc_data = df[df['Feature type'] == 'FC'].copy()

        atlas = datasets.fetch_atlas_aal()
        coords = plotting.find_parcellation_cut_coords(atlas.maps)
        labels = atlas.labels

        #Construct the connection matrix
        num_rois = len(labels)
        adjacency_matrix = np.zeros((num_rois, num_rois))

        label_to_index = {label.replace('_', ' '): i for i, label in enumerate(labels)}

        unmatched_regions = set()

        for _, row in fc_data.iterrows():
            parts = row['Name'].split('-')
            if len(parts) != 2:
                continue

            region1 = parts[0].strip().replace('_', ' ')
            region2 = parts[1].strip().replace('_', ' ')

            idx1 = label_to_index.get(region1)
            idx2 = label_to_index.get(region2)

            if idx1 is not None and idx2 is not None:
                importance = row['Importance']
                adjacency_matrix[idx1, idx2] = importance
                adjacency_matrix[idx2, idx1] = importance
            else:
                if idx1 is None: unmatched_regions.add(parts[0].strip())
                if idx2 is None: unmatched_regions.add(parts[1].strip())


        # Visual brain map

        fig = plt.figure(figsize=(10, 7), facecolor='black')

        display = plotting.plot_connectome(
            adjacency_matrix,
            coords,
            edge_threshold='90%',
            node_size=15,
            node_color='deepskyblue',
            edge_cmap='viridis',
            title='Brain Functional Connectivity (Top 10% Importance)',
            figure=fig,
            edge_kwargs={'linewidth': 1.5}
        )

        output_filename = 'plots/brain_connectivity_visualization.png'
        display.savefig(output_filename, dpi=300)

        plotting.show()

    except Exception as e:
        print(f"error: {e}")


if __name__ == '__main__':
    visualize_region_heatmap()
    visualize_connectivity()