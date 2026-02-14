import json
import numpy as np
import torch
from pathlib import Path
from typing import List, Dict, Tuple


def load_vtk(vtk_path: str, json_path: str, device: str = 'cuda') -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load VTK mesh and landmark JSON files."""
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

    connectivity_start = content.find(b'\n', content.find(b'CONNECTIVITY', offsets_end)) + 1
    connectivity_end = connectivity_start + num_values * 8
    connectivity = np.frombuffer(content[connectivity_start:connectivity_end], dtype='>i8')

    faces = connectivity.reshape(-1, 3)

    vertices_tensor = torch.from_numpy(vertices.astype(np.float32)).to(device)
    faces_tensor = torch.from_numpy(faces.astype(np.int64)).to(device)

    with open(json_path, mode='r') as f:
        data = json.load(f)

    landmarks_array = np.array([cp['position'] for cp in data['markups'][0]['controlPoints']], dtype=np.float32)
    landmarks_tensor = torch.from_numpy(landmarks_array).to(device)

    return vertices_tensor, faces_tensor, landmarks_tensor


def extract_position(name: str) -> str:
    """Extract vertebral position code from filename."""
    parts = name.split('_')
    for part in parts:
        if '-' in part:
            subparts = part.split('-')
            for sp in subparts:
                if len(sp) >= 2 and sp[0] in ['C', 'T', 'L', 'S']:
                    if sp[1].isdigit():
                        return sp[:2]
        if len(part) >= 2 and part[0] in ['C', 'T', 'L', 'S'] and part[1].isdigit():
            return part[:2]
    return 'unknown'


def get_anatomical_group(position: str) -> str:
    """Map position code to anatomical region."""
    if not position or position == 'unknown':
        return 'unknown'
    if position[0] == 'C':
        return 'cervical'
    elif position[0] == 'T':
        return 'thoracic'
    elif position[0] == 'L':
        return 'lumbar'
    return 'other'


def load_dataset(dataset_dir: str, device: str = 'mps') -> List[Dict]:
    """Load all vertebrae specimens from directory."""
    dataset_path = Path(dataset_dir)
    vtk_files = sorted(dataset_path.glob('*.vtk'))

    specimens = []
    for vtk_file in vtk_files:
        json_file = vtk_file.with_suffix('.mrk.json')
        if not json_file.exists():
            continue

        name = vtk_file.stem
        position = extract_position(name)
        group = get_anatomical_group(position)
        family = name.split('_')[0]

        _, _, landmarks = load_vtk(str(vtk_file), str(json_file), device)
        specimens.append({
            'name': name,
            'landmarks': landmarks,
            'position': position,
            'group': group,
            'family': family
        })

    return specimens


def group_by_anatomical(specimens: List[Dict]) -> Dict[str, List[Dict]]:
    """Group specimens by anatomical region."""
    groups = {}
    for spec in specimens:
        group = spec['group']
        if group not in groups:
            groups[group] = []
        groups[group].append(spec)
    return groups
