from pathlib import Path
import numpy as np
from loader import load_vtk


def export_obj_with_landmarks(vtk_path: str, json_path: str, output_obj: str):
    """
    Export VTK mesh to OBJ with landmarks as red spheres.

    Args:
        vtk_path: Path to the .vtk file.
        json_path: Path to the .mrk.json file.
        output_obj: Output .obj file path.
    """
    vertices, faces, landmarks = load_vtk(vtk_path, json_path, 'cpu')

    vertices = vertices.numpy()
    faces = faces.numpy()
    landmarks = landmarks.numpy()

    sphere_resolution = 8
    radius = (vertices.max(axis=0) - vertices.min(axis=0)).mean() * 0.01

    with open(output_obj, 'w') as f:
        f.write(f"# Vertebra mesh: {vertices.shape[0]} vertices, {faces.shape[0]} faces, {landmarks.shape[0]} landmarks\n\n")

        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]} 0.7 0.7 0.7\n")

        landmark_start_idx = len(vertices) + 1

        for lm_idx, lm in enumerate(landmarks):
            for theta_i in range(sphere_resolution):
                theta = np.pi * theta_i / (sphere_resolution - 1)
                for phi_i in range(sphere_resolution):
                    phi = 2 * np.pi * phi_i / sphere_resolution
                    x = lm[0] + radius * np.sin(theta) * np.cos(phi)
                    y = lm[1] + radius * np.sin(theta) * np.sin(phi)
                    z = lm[2] + radius * np.cos(theta)
                    f.write(f"v {x} {y} {z} 1.0 0.0 0.0\n")

        f.write("\n")
        for face in faces:
            f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

        f.write("\n")
        for lm_idx in range(len(landmarks)):
            base_idx = landmark_start_idx + lm_idx * sphere_resolution * sphere_resolution
            for i in range(sphere_resolution - 1):
                for j in range(sphere_resolution):
                    j_next = (j + 1) % sphere_resolution
                    v1 = base_idx + i * sphere_resolution + j
                    v2 = base_idx + i * sphere_resolution + j_next
                    v3 = base_idx + (i + 1) * sphere_resolution + j
                    v4 = base_idx + (i + 1) * sphere_resolution + j_next
                    f.write(f"f {v1} {v2} {v4}\n")
                    f.write(f"f {v1} {v4} {v3}\n")


def export_all_vertebrae(meshes_dir: str, output_dir: str):
    """
    Export all VTK vertebrae with landmarks to OBJ files.

    Args:
        meshes_dir: Directory containing .vtk and .mrk.json files.
        output_dir: Directory to save annotated OBJ files.
    """
    meshes_path = Path(meshes_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    vtk_files = sorted(meshes_path.glob('*.vtk'))

    for vtk_file in vtk_files:
        json_file = vtk_file.with_suffix('.mrk.json')

        if not json_file.exists():
            raise Exception

        output_file = output_path / vtk_file.with_suffix('.obj').name

        export_obj_with_landmarks(str(vtk_file), str(json_file), str(output_file))


if __name__ == "__main__":
    export_all_vertebrae('dataset/meshes', 'annotated_vtk')
