import numpy as np
import os
import open3d as o3d
import tkinter as tk
from tkinter import filedialog
from sklearn.cluster import DBSCAN
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.linear_model import RANSACRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

def visualize(pointcloud, text: str):
    
    o3d.visualization.draw_geometries([pointcloud], window_name=text)


def load_cloud(file_path):
    
    data = np.loadtxt(file_path)
    points = data[:, :3]
    normals = data[:, 3:]
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.normals = o3d.utility.Vector3dVector(normals)
    return point_cloud


def compute_principal_axis(point_cloud):
    
    points = np.asarray(point_cloud.points)
    centroid = np.mean(points, axis=0)
    centered_points = points - centroid
    covariance_matrix = np.cov(centered_points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_matrix)
    principal_axis = eigenvectors[:, np.argmax(eigenvalues)]
    return centroid, principal_axis


def compute_slice_centroids(point_cloud, z_interval):
    
    points = np.asarray(point_cloud.points)
    min_z, max_z = np.min(points[:, 2]), np.max(points[:, 2])

    centroids = []

    z_values = np.arange(min_z, max_z, z_interval)
    for z in z_values:
        slice_points = points[(points[:, 2] >= z) & (points[:, 2] < z + z_interval)]
        if len(slice_points) > 0:
            slice_centroid = np.mean(slice_points, axis=0)
            centroids.append(slice_centroid)

    return np.array(centroids)


def fit_circle_ransac(points):
    
    points = np.asarray(points)
    if points.shape[1] != 3:
        raise ValueError("输入点必须是 3D 点。")
    
    xy_points = points[:, :2]

    class CircleModel(BaseEstimator, RegressorMixin):
        def __init__(self):
            self.center = None
            self.radius = None

        def fit(self, xy_points, y=None):
            x = xy_points[:, 0]
            y = xy_points[:, 1]
            A = np.c_[2 * x, 2 * y, np.ones_like(x)]
            b = x**2 + y**2
            c = np.linalg.lstsq(A, b, rcond=None)[0]
            self.center = c[:2]
            self.radius = np.sqrt(c[2] + self.center[0]**2 + self.center[1]**2)
            return self

        def predict(self, xy_points):
            distances = np.sqrt(((xy_points - self.center)**2).sum(axis=1))
            return distances - self.radius


    ransac = RANSACRegressor(estimator=CircleModel(), residual_threshold=1, min_samples=50) 
    ransac.fit(xy_points, np.zeros(xy_points.shape[0])) 

    return np.array(ransac.estimator_.center), ransac.estimator_.radius


def compute_slice_Ransac_circles(point_cloud, z_interval):
    
    points = np.asarray(point_cloud.points)
    min_z, max_z = np.min(points[:, 2]), np.max(points[:, 2])

    circle_centroids = []

    z_values = np.arange(min_z, max_z, z_interval)
    for z in z_values:
        slice_points = points[(points[:, 2] >= z) & (points[:, 2] < z + z_interval)]

        if len(slice_points) > 0:
            try:
                circle_center, _ = fit_circle_ransac(slice_points)
                circle_centroids.append([circle_center[0], circle_center[1], z])
            except Exception as e:
                print(f"RANSAC 拟合失败，跳过当前层，z={z}: {e}")
    
    return np.array(circle_centroids)


def create_spheres(points, color, radius=2.0):
    
    spheres = []
    for point in points:
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.translate(point)
        if color == "blue":
            sphere.paint_uniform_color([0, 0, 1])  # 蓝色
            spheres.append(sphere)
        elif color == "red":
            sphere.paint_uniform_color([1, 0, 0])  # 红色
            spheres.append(sphere) 
    return spheres


def filter_points(points, distance_threshold):
    
    kmeans = KMeans(n_clusters=1)
    kmeans.fit(points[:, :2])  # 仅使用前两维（XY平面）进行聚类
    cluster_center = kmeans.cluster_centers_[0]

    distances_to_center = np.linalg.norm(points[:, :2] - cluster_center, axis=1)

    filtered_points = points[distances_to_center <= distance_threshold]
    filtered_out_points = points[distances_to_center > distance_threshold]

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.scatter(points[:, 0], points[:, 1], c='gray', label='Original Points')
    plt.scatter(cluster_center[0], cluster_center[1], c='blue', label='Cluster Center')
    plt.title('Original Points (XY projection)')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(filtered_points[:, 0], filtered_points[:, 1], c='red', label='Filtered Points')
    plt.scatter(filtered_out_points[:, 0], filtered_out_points[:, 1], c='yellow', label='Filtered Out Points')
    plt.title('Filtered Points (XY projection)')
    plt.xlabel('X Coordinate')
    plt.ylabel('Y Coordinate')
    plt.legend()

    plt.tight_layout()
    plt.show()

    return filtered_points

def fit_line_3d(points):
    
    
    centroid = np.mean(points, axis=0)
    centered_points = points - centroid
    cov_matrix = np.cov(centered_points, rowvar=False)
    
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    direction = eigenvectors[:, np.argmax(eigenvalues)]
    z_axis = np.array([0, 0, 1])
    dot_product = np.dot(direction, z_axis)
    magnitude_direction = np.linalg.norm(direction)
    theta_radians = np.arccos(dot_product / magnitude_direction)
    theta_degrees = np.degrees(theta_radians)
    print(f"向量与 Z 轴的夹角为: {theta_degrees} 度")

    distances = np.linalg.norm(np.cross(centered_points, direction), axis=1)
    mean_distance = np.mean(distances)
    std_distance = np.std(distances)
    skewness = stats.skew(distances)
    kurtosis = stats.kurtosis(distances)

    plt.figure(figsize=(12, 6))
    sns.histplot(distances, kde=True, bins=30)
    plt.title('Distances Histogram')
    plt.xlabel('Distance')
    plt.ylabel('Frequency')
    plt.show()
    
    plt.figure(figsize=(12, 6))
    sns.boxplot(x=distances)
    plt.title('Distances Boxplot')
    plt.xlabel('Distance')
    plt.show()

    print(f"平均距离: {mean_distance}")
    print(f"标准差: {std_distance}")
    print(f"偏度: {skewness}")
    print(f"峰度: {kurtosis}")
    return direction, centroid



def create_line_set(point, direction, length=1.0):
    
    start_point = point - direction * length / 2  # 起点
    end_point = point + direction * length / 2  # 终点

    line_points = np.array([start_point, end_point])  # 两个点的坐标
    lines = np.array([[0, 1]])  # LineSet 中的线条，由点的索引表示，这里连接点 0 和点 1

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(line_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)

    return line_set


def create_line_cylinder_with_point_cloud(start_point, end_point, radius=0.02, density=1):
    
    direction = end_point - start_point
    length = np.linalg.norm(direction)
    direction = direction / length  # 单位化方向向量

    cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=length)
    cylinder.compute_vertex_normals()

    color = [1, 0, 0]
    cylinder.paint_uniform_color(color)

    z_axis = np.array([0, 0, 1])  # 初始方向为 Z 轴
    rotation_axis = np.cross(z_axis, direction)
    if np.linalg.norm(rotation_axis) < 1e-6:
        rotation_matrix = np.eye(3)
    else:
        rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
        rotation_angle = np.arccos(np.dot(z_axis, direction))
        rotation_matrix = o3d.geometry.get_rotation_matrix_from_axis_angle(rotation_axis * rotation_angle)

    cylinder.rotate(rotation_matrix, center=np.array([0, 0, 0]))
    cylinder.translate(start_point)

    num_points = int(length * density)  # 根据密度和线段长度确定点的数量
    t = np.linspace(0, 1, num_points)  # 等间距参数
    point_cloud = np.array([start_point + t_i * direction * length for t_i in t])  # 生成点云

    return cylinder, point_cloud


def export_to_txt(data, file_name):
    
    np.savetxt(file_name, data, delimiter=',', fmt='%.6f')  # 使用逗号分隔，保留小数点后 6 位
    print(f"数据已导出到: {file_name}")  # 打印导出的文件路径


root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="选择一个文本文件",
    filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")]
)

if file_path:
    print(f"选择的文件路径: {file_path}")
    
    point_cloud = load_cloud(file_path)
    
    file_name_with_extension = os.path.basename(file_path)
    file_name = os.path.splitext(file_name_with_extension)[0]
else:
    print("未选择文件")
    exit()

pcd = load_cloud(file_path)
visualize(pcd, "Raw points cloud")

centroid, principal_axis = compute_principal_axis(pcd)

slice_ransac_centers = compute_slice_Ransac_circles(pcd, z_interval=1)

centroids_centers = compute_slice_centroids(point_cloud, z_interval=1)

ransac_spheres = create_spheres(slice_ransac_centers, color="blue", radius=2.0)
centroids_spheres = create_spheres(centroids_centers, color="red", radius=2.0)

direction, point_on_line = fit_line_3d(slice_ransac_centers)

line_length = 1000.0
start_point = point_on_line
end_point = point_on_line + direction * line_length
line_set = create_line_set(start_point, direction, length=line_length)

line_cylinder, line_points = create_line_cylinder_with_point_cloud(
    start_point, end_point, radius=2.0, density=1
)

point_cloud = o3d.geometry.PointCloud()

o3d.visualization.draw_geometries(
    [pcd] + ransac_spheres, window_name="Point Cloud and RANSAC Centers"
)

o3d.visualization.draw_geometries(
    ransac_spheres, window_name="RANSAC Centers"
)

filtered_ransac_centers = filter_points(slice_ransac_centers, distance_threshold=20)
filtered_ransac_spheres = create_spheres(filtered_ransac_centers, color="blue", radius=2.0)

o3d.visualization.draw_geometries(
    filtered_ransac_spheres, window_name="Filtered RANSAC Centers"
)

o3d.visualization.draw_geometries(
    [line_cylinder] + ransac_spheres, window_name="RANSAC Centers Fit Line"
)

filtered_direction, filtered_point_on_line = fit_line_3d(filtered_ransac_centers)

print("过滤后的拟合直线向量= "+str(filtered_direction))

line_length = 1000.0
filtered_start_point = filtered_point_on_line
filtered_end_point = filtered_point_on_line + filtered_direction * line_length
filtered_line_set = create_line_set(filtered_start_point, filtered_direction, length=line_length)

filtered_line_cylinder, filtered_line_points = create_line_cylinder_with_point_cloud(
    filtered_start_point, filtered_end_point, radius=2.0, density=1
)
o3d.visualization.draw_geometries(
    [filtered_line_cylinder] + filtered_ransac_spheres, window_name="Filtered RANSAC Centers Fit Line"
)

ransac_spheres_file_name = f"{file_name}_ransac_spheres.txt"
export_to_txt(slice_ransac_centers, ransac_spheres_file_name)

ransac_fit_line_name = f"{file_name}_ransac_fitline.txt"
export_to_txt(line_points, ransac_fit_line_name)

filtered_ransac_fit_line_name = f"{file_name}_filtered_ransac_fitline.txt"
export_to_txt(filtered_line_points, filtered_ransac_fit_line_name)

filtered_ransac_spheres_name = f"{file_name}_filtered_ransac_spheres.txt"
export_to_txt(filtered_ransac_centers, filtered_ransac_spheres_name)