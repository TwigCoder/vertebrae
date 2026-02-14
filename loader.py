import json
from typing import Tuple

import numpy as np
import torch


def load_ply(ply_path: str, json_path: str, device: str = 'cuda') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the vertices and faces from a .ply model and the landmarks from the associated .json. Assumes that the
    .json structure is the same as that from MorphSource.

    Args:
        ply_path (str): Path to the .ply model.
        json_path (str): Path to the .json containg landmark data.
        device (str): Device for tensors ('cuda' (default), 'mps', 'cpu').

    Returns:
        torch.Tensor: The extracted vertices from the model.
        torch.Tensor: The extracted faces from the model.
        torch.Tensor: The extracted vertices of the landmarks.
    """
    vertices = []
    faces = []

    reading = False
    vertex_count = 0
    with open(ply_path, mode='r') as model:
        for line in model:
            data = line.split()

            if reading:
                if vertex_count > len(vertices):
                    vertices.append([float(data[0]), float(data[1]), float(data[2])])
                else:
                    faces.append([int(data[1]), int(data[2]), int(data[3])])
            else:
                if data[0] == 'element' and data[1] == 'vertex':
                    vertex_count = int(data[2])
                elif data[0] == 'end_header':
                    reading = True

    vertices_array = np.array(vertices, dtype=np.float32)
    vertices_tensor = torch.from_numpy(vertices_array).to(device)

    faces_array = np.array(faces, dtype=np.int64)
    faces_tensor = torch.from_numpy(faces_array).to(device)

    with open(json_path, mode='r') as f:
        data = json.load(f)

    landmarks_array = np.array([[a['position']['x'], a['position']['y'], a['position']['z']]
        for a in data['annotations']], dtype=np.float32)
    landmarks_tensor = torch.from_numpy(landmarks_array).to(device)

    return vertices_tensor, faces_tensor, landmarks_tensor


def load_obj(obj_path: str, device: str = 'cuda') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the vertices, faces, and landmarks from a .obj model, assuming that the landmarks are
    colored i.e. not white.

    Args:
        obj_path (str): Path to the .obj model.
        device (str): Device for tensors ('cuda' (default), 'mps', 'cpu').

    Returns:
        torch.Tensor: The extracted vertices from the model.
        torch.Tensor: The extracted faces from the model.
        torch.Tensor: The extracted vertices of the landmarks.
    """
    vertices = []
    faces = []
    landmarks = []

    with open(obj_path) as model:
        for line in model:
            data = line.split()
            if data[0] == 'v':
                vertices.append([float(vertex) for vertex in data[1:4]])
                r, g, b = float(data[4]), float(data[5]), float(data[6])
                if (r, g, b) != (1.0, 1.0, 1.0):
                    landmarks.append(vertices[-1])
            elif data[0] == 'f':
                face = [points.split('/') for points in data[1:]]
                faces.append([int(point[0]) - 1 for point in face])

    vertices_array = np.array(vertices, dtype=np.float32)
    vertices_tensor = torch.from_numpy(vertices_array).to(device)

    faces_array = np.array(faces, dtype=np.int64)
    faces_tensor = torch.from_numpy(faces_array).to(device)

    landmarks_array = np.array(landmarks, dtype=np.float32)
    landmarks_tensor = torch.from_numpy(landmarks_array).to(device)

    return vertices_tensor, faces_tensor, landmarks_tensor


def load_fitted_obj(obj_path: str, device: str = 'cuda') -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Returns the vertices and faces from a fitted .obj model.

    Args:
        obj_path: str
            Path to the .obj model.
        device: str
            Device for tensors ('cuda' (default), 'mps', 'cpu').

    Returns:
        torch.Tensor
            The extracted vertices from the model.
        torch.Tensor
            The extracted faces from the model.
    """
    vertices = []
    faces = []

    with open(obj_path) as model:
        for line in model:
            data = line.split()
            if len(data) == 0:
                continue
            if data[0] == 'v':
                vertices.append([float(data[1]), float(data[2]), float(data[3])])
            elif data[0] == 'f':
                faces.append([int(data[1]) - 1, int(data[2]) - 1, int(data[3]) - 1])

    vertices_array = np.array(vertices, dtype=np.float32)
    vertices_tensor = torch.from_numpy(vertices_array).to(device)

    faces_array = np.array(faces, dtype=np.int64)
    faces_tensor = torch.from_numpy(faces_array).to(device)

    return vertices_tensor, faces_tensor


def load_vtk(vtk_path: str, json_path: str, device: str = 'cuda') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns the vertices and faces from a .vtk model and the landmarks from the associated .mrk.json. Assumes that the
    .vtk is binary POLYDATA with big-endian encoding and .mrk.json is Slicer markup format.

    Args:
        vtk_path (str): Path to the .vtk model.
        json_path (str): Path to the .mrk.json containing landmark data.
        device (str): Device for tensors ('cuda' (default), 'mps', 'cpu').

    Returns:
        torch.Tensor: The extracted vertices from the model.
        torch.Tensor: The extracted faces from the model.
        torch.Tensor: The extracted vertices of the landmarks.
    """
    with open(vtk_path, 'rb') as f:
        content = f.read()

    lines_end = content.find(b'\n', content.find(b'POINTS'))
    header = content[:lines_end + 1].decode('ascii')
    header_lines = header.strip().split('\n')

    num_points = 0

    for line in header_lines:
        parts = line.split()
        if len(parts) > 0 and parts[0] == 'POINTS':
            num_points = int(parts[1])

    vertex_start = lines_end + 1
    vertex_end = vertex_start + num_points * 12
    vertices = np.frombuffer(content[vertex_start:vertex_end], dtype='>f4').reshape(num_points, 3)

    polygons_pos = content.find(b'POLYGONS', vertex_end)
    polygons_line_end = content.find(b'\n', polygons_pos)
    polygons_line = content[polygons_pos:polygons_line_end].decode('ascii')
    parts = polygons_line.split()
    num_polys = int(parts[1])
    num_values = int(parts[2])

    offsets_start = content.find(b'\n', content.find(b'OFFSETS', polygons_line_end)) + 1
    offsets_end = offsets_start + num_polys * 8
    offsets = np.frombuffer(content[offsets_start:offsets_end], dtype='>i8')

    connectivity_start = content.find(b'\n', content.find(b'CONNECTIVITY', offsets_end)) + 1
    connectivity_end = connectivity_start + num_values * 8
    connectivity = np.frombuffer(content[connectivity_start:connectivity_end], dtype='>i8')

    faces = connectivity.reshape(-1, 3)

    vertices_tensor = torch.from_numpy(vertices.astype(np.float32)).to(device)
    faces_tensor = torch.from_numpy(faces.astype(np.int64)).to(device)

    with open(json_path, mode='r') as f:
        data = json.load(f)

    landmarks_array = np.array([cp['position'] for cp in data['markups'][0]['controlPoints']],
                               dtype=np.float32)
    landmarks_tensor = torch.from_numpy(landmarks_array).to(device)

    return vertices_tensor, faces_tensor, landmarks_tensor
