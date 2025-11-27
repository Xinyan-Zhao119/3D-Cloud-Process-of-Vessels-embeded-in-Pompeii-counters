import numpy as np
import open3d as o3d
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
import pandas as pd
import os

def fit_least_squares_line(points):
    """"""
    A = np.vstack([points[:, 0], np.ones(len(points))]).T
    m, c = np.linalg.lstsq(A, points[:, 1], rcond=None)[0]
    return m, c

def distance_to_line(points, m, c):
    """"""
    distances = np.abs(m * points[:, 0] - points[:, 1] + c) / np.sqrt(m**2 + 1)
    return distances

def get_height_ranges_from_user():
    """"""
    input_ranges = input("（：min1,max1;min2,max2;...）：")
    height_ranges = []
    
    for range_str in input_ranges.split(';'):
        min_height, max_height = map(float, range_str.split(','))
        height_ranges.append((min_height, max_height))
    
    return height_ranges

def plot_distances_vs_height(distances, points, filename, output_csv_path=None):
    """
    ， CSV 。
    
    :
        distances (array): 
        points (array):  (N×3)
        filename (str): （CSV）
        output_csv_path (str, ): CSV（）。，。
    """

    # （Z）
    heights = points[:, 2]

    # 
    plt.figure(figsize=(25, 4))
    plt.scatter(heights, distances, color='blue', s=6, label='Points')

    plt.title(f'Distance from Points to Fitted Line at Different Heights ({filename})')
    plt.xlabel('Height (Z)')
    plt.ylabel('Distance')
    plt.grid(True)
    plt.legend()
    plt.show()

    # ====  CSV ====
    df = pd.DataFrame({
        'Height(Z)': heights,
        'Distance': distances
    })

    # 
    if output_csv_path is None:
        base = os.path.splitext(os.path.basename(filename))[0]
        output_csv_path = os.path.join(os.getcwd(), f"{base}_height_distance.csv")
    else:
        # ，，
        if os.path.isdir(output_csv_path):
            base = os.path.splitext(os.path.basename(filename))[0]
            output_csv_path = os.path.join(output_csv_path, f"{base}_height_distance.csv")

    # CSV
    df.to_csv(output_csv_path, index=False, encoding='utf-8-sig')
    print(f"✅ : {output_csv_path}")

    return output_csv_path

def plot_distances_vs_height_with_threshold(distances, points, height_ranges, filename):
    """，"""
    heights = points[:, 2]
    plt.figure(figsize=(25, 4))

    # 
    plt.plot(heights, distances, color='blue', linewidth=0, marker='o', markersize=2, linestyle='-')

    # 
    for min_height, max_height in height_ranges:
        in_range_indices = np.where((heights >= min_height) & (heights <= max_height))[0]
        plt.plot(heights[in_range_indices], distances[in_range_indices], color='red', linewidth=0, marker='o', markersize=2, linestyle='-')

    plt.title(f'Distance from Points to Fitted Line at Different Heights with Highlighted Ranges ({filename})')
    plt.xlabel('Height')
    plt.ylabel('Distance')
    plt.grid()
    plt.show()

def visualize_centerline_points(points, height_ranges, filename):
    """"""
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    colors = np.zeros((len(points), 3))  # 

    for min_height, max_height in height_ranges:
        in_range_indices = np.where((points[:, 2] >= min_height) & (points[:, 2] <= max_height))[0]
        colors[in_range_indices] = [1, 0, 0]  # 

    pcd.colors = o3d.utility.Vector3dVector(colors)

    # 
    o3d.visualization.draw_geometries([pcd],
                                      window_name=f"Centerline Point Cloud ({filename})",
                                      width=800,
                                      height=600,
                                      left=50,
                                      top=50,
                                      mesh_show_back_face=True)

def visualize_cylinder_points(cylinder_points, height_ranges, filename):
    """"""
    cylinder_pcd = o3d.geometry.PointCloud()
    cylinder_pcd.points = o3d.utility.Vector3dVector(cylinder_points)
    cylinder_colors = np.zeros((len(cylinder_points), 3))  # 

    for min_height, max_height in height_ranges:
        in_range_indices = np.where((cylinder_points[:, 2] >= min_height) & (cylinder_points[:, 2] <= max_height))[0]
        cylinder_colors[in_range_indices] = [1, 0, 0]  # 

    cylinder_pcd.colors = o3d.utility.Vector3dVector(cylinder_colors)

    # 
    o3d.visualization.draw_geometries([cylinder_pcd],
                                      window_name=f"Cylinder Model ({filename})",
                                      width=800,
                                      height=600,
                                      left=900,  # 
                                      top=50,
                                      mesh_show_back_face=True)

if __name__ == "__main__":
    root = tk.Tk()
    root.withdraw()
    
    # 
    centerline_file_path = filedialog.askopenfilename(title="")
    centerline_filename = os.path.splitext(os.path.basename(centerline_file_path))[0][:-42]
    print("Selected Centerline Filename:", centerline_filename)
    
    points = np.loadtxt(centerline_file_path, delimiter=',')
    
    # 
    min_height = np.min(points[:, 2])

    # 
    points[:, 2] -= min_height  #  0

    # 
    points = points[points[:, 2].argsort()]  # 

    m, c = fit_least_squares_line(points)
    distances = distance_to_line(points, m, c)
    
    plot_distances_vs_height(distances, points, centerline_filename)

    # 
    height_ranges = get_height_ranges_from_user()

    # 
    plot_distances_vs_height_with_threshold(distances, points, height_ranges, centerline_filename)

    # 
    visualize_centerline_points(points, height_ranges, centerline_filename)

    # 
    cylinder_file_path = filedialog.askopenfilename(title="")
    cylinder_filename = os.path.splitext(os.path.basename(cylinder_file_path))[0]
    print("Selected Cylinder Filename:", cylinder_filename)
    
    cylinder_points = np.loadtxt(cylinder_file_path, delimiter=' ')
    cylinder_points = cylinder_points[:, :3]

    # 
    min_height = np.min(cylinder_points[:, 2])

    # 
    cylinder_points[:, 2] -= min_height  #  0

    # 
    cylinder_points = cylinder_points[cylinder_points[:, 2].argsort()]  # 
    
    # 
    visualize_cylinder_points(cylinder_points, height_ranges, cylinder_filename)
