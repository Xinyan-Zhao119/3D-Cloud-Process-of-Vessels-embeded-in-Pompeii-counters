import numpy as np
import open3d as o3d
from numba import jit
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import sys
import os
import tkinter as tk
from tkinter import filedialog

def visualize(geometry, text: str):
    o3d.visualization.draw_geometries([geometry], window_name=text)

def load_cloud(file_path):
    data = np.loadtxt(file_path)
    points = data[:, :3]
    normals = data[:, 3:]
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points)
    point_cloud.normals = o3d.utility.Vector3dVector(normals)
    return point_cloud

def compute_triangle_area(v0, v1, v2):
    edge1 = v1 - v0
    edge2 = v2 - v0
    cross_product = np.cross(edge1, edge2)
    area = 0.5 * np.linalg.norm(cross_product)
    return area

def create_arrow(origin, direction, length=1.0, color=(0, 1, 0)):
    direction = direction / np.linalg.norm(direction)
    arrow = o3d.geometry.TriangleMesh.create_arrow(
        cone_radius=0.02 * length,
        cone_height=0.07 * length,
        cylinder_radius=0.01 * length,
        cylinder_height=0.2 * length
    )
    arrow.paint_uniform_color(color)
    z_axis = np.array([0, 0, 1])  
    rotation_axis = np.cross(z_axis, direction)  
    rotation_angle = np.arccos(np.dot(z_axis, direction)) 
    if np.linalg.norm(rotation_axis) > 1e-6:  
        rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
        R = o3d.geometry.get_rotation_matrix_from_axis_angle(rotation_axis * rotation_angle)
        arrow.rotate(R, center=(0, 0, 0))
    arrow.translate(origin)
    return arrow

def get_rotation_matrix_to_negative_z(vector):
    vector = vector / np.linalg.norm(vector)
    target = np.array([0, 0, -1])
    axis = np.cross(vector, target)
    axis_length = np.linalg.norm(axis)
    if axis_length < 1e-8:
        return np.eye(3)  
    angle = np.arccos(np.clip(np.dot(vector, target), -1.0, 1.0))
    axis = axis / axis_length  
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    I = np.eye(3)
    rotation_matrix = I + np.sin(angle) * K + (1 - np.cos(angle)) * np.dot(K, K)
    return rotation_matrix

root = tk.Tk()
root.withdraw()
# 
file_path = filedialog.askopenfilename(
    title="",
    filetypes=[("Text Files", "*.txt"), ("All Files", "*.*")]
)

if file_path:
    print(f": {file_path}")
    point_cloud = load_cloud(file_path)
    file_name_with_extension = os.path.basename(file_path)
    file_name = os.path.splitext(file_name_with_extension)[0]
else:
    print("")

pcd = load_cloud(file_path)
visualize(pcd, "Raw Point Cloud")

hull, _ = pcd.compute_convex_hull()
vertices = np.asarray(hull.vertices)  
triangles = np.asarray(hull.triangles)  

max_area = 0
max_face_index = -1

for i, tri in enumerate(triangles):
    v0, v1, v2 = vertices[tri[0]], vertices[tri[1]], vertices[tri[2]]
    area = compute_triangle_area(v0, v1, v2)
    if area > max_area:
        max_area = area
        max_face_index = i

max_face = triangles[max_face_index]
v0, v1, v2 = vertices[max_face[0]], vertices[max_face[1]], vertices[max_face[2]]

normal = np.cross(v1 - v0, v2 - v0)
normal = normal / np.linalg.norm(normal)  
center = (v0 + v1 + v2) / 3

arrow = create_arrow(center, normal, length=2000, color=(1, 0, 0))  
hull.paint_uniform_color((0.5, 0.5, 0.5))  

visualize(o3d.geometry.TriangleMesh(hull).paint_uniform_color([0.8, 0.8, 0.8]), "Convex Hull with Maximum Face")
visualize(o3d.geometry.TriangleMesh(hull) + arrow, "Maximum Face with Normal Vector")

print(f"Maximum Face Area: {max_area}")
print(f"Maximum Face Center: {center}")
print(f"Maximum Face Normal: {normal}")

coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5, origin=[0, 0, 0])
o3d.visualization.draw([pcd, coordinate_frame])

rotation_matrix = get_rotation_matrix_to_negative_z(normal)

pcd.rotate(rotation_matrix, center=(0, 0, 0))  #  (0, 0, 0) 

o3d.visualization.draw([pcd, coordinate_frame])

rotated_points = np.asarray(pcd.points)  # 
rotated_normals = np.asarray(pcd.normals)  # 

# 
output_data = np.hstack((rotated_points, rotated_normals))

# 
output_file = file_name+"(z-axis corrected).txt"
np.savetxt(output_file, output_data, fmt="%.6f", comments="")

print(f"Rotated point cloud with normals saved to {output_file}")