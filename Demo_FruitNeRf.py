#I think we need to fix line 82 and figure out segemtion-class

import os
import subprocess
from clustering.run_clustering import Clustering

def run_fruitnerf_on_image(image_path, workspace_dir, output_dir, segmentation_class):
    """Run FruitNeRF pipeline on a single image."""
    # Preprocess data
    preprocess_cmd = [
        "ns-prepocess-fruit-data",
        "--data", image_path if image_path else "demo_img1.png",
        "--output-dir", workspace_dir,
        "--segmentation-class"
    ] + segmentation_class

    subprocess.run(preprocess_cmd, check=True)
    
    # Train FruitNeRF
    train_cmd = [
        "ns-train",
        "fruit_nerf",
        "--data", workspace_dir,
        "--output-dir", output_dir
    ]
    
    subprocess.run(train_cmd, check=True)
    
    # Export semantics
    config_path = os.path.join(output_dir, "config.yaml")
    export_dir = os.path.join(output_dir, "export")
    export_cmd = [
        "ns-export-semantics",
        "semantic-pointcloud",
        "--load-config", config_path,
        "--output-dir", export_dir,
        "--use-bounding-box", "True",
        "--bounding-box-min", "-1", "-1", "-1",
        "--bounding-box-max", "1", "1", "1",
        "--num_rays_per_batch", "2000",
        "--num_points_per_side", "2000"
    ]
    
    subprocess.run(export_cmd, check=True)
    
    return export_dir

def cluster_and_count(pcd_path, template_path, gt_cluster=None, gt_count=None):
    """Perform clustering and counting on the point cloud."""
    clustering_config = {
        "path": pcd_path,
        "remove_outliers_nb_points": 200,
        "remove_outliers_radius": 0.01,
        "down_sample": 0.001,
        "eps": 0.01,
        "cluster_merge_distance": 0.04,
        "minimum_size_factor": 0.3,
        "min_samples": 100,
        "template_path": template_path,
        "apple_template_size": 0.7,
        "gt_cluster": gt_cluster,
        "gt_count": gt_count
    }
    
    clustering = Clustering(
        remove_outliers_nb_points=clustering_config['remove_outliers_nb_points'],
        remove_outliers_radius=clustering_config['remove_outliers_radius'],
        voxel_size_down_sample=clustering_config['down_sample'],
        template_path=clustering_config['template_path'],
        min_samples=clustering_config['min_samples'],
        apple_template_size=clustering_config['apple_template_size'],
        gt_cluster=clustering_config['gt_cluster'],
        cluster_merge_distance=clustering_config['cluster_merge_distance'],
        gt_count=clustering_config['gt_count']
    )
    
    count = clustering.count(pcd=clustering_config["path"], eps=clustering_config['eps'])
    return count

def main():
    image_path = "path/to/your/image.jpg"
    workspace_dir = "path/to/workspace-dir"
    output_dir = "path/to/output-dir"
    segmentation_class = ["apple", "fruit", "food"]  # Adjust as needed
    template_path = "./clustering/apple_template.ply"
    
    # Run FruitNeRF pipeline
    export_dir = run_fruitnerf_on_image(image_path, workspace_dir, output_dir, segmentation_class)
    
    # Perform clustering and counting
    pcd_path = os.path.join(export_dir, "semantic_colormap.ply")
    fruit_count = cluster_and_count(pcd_path, template_path)
    
    print(f"Estimated fruit count: {fruit_count}")

if __name__ == "__main__":
    main()

