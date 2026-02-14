import torch
import torch.nn as nn
from pathlib import Path
from typing import Tuple, Dict
from loader import load_obj, load_vtk


def kabsch(source: torch.Tensor, target: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute optimal rigid alignment using Kabsch algorithm.

    Args:
        source: torch.Tensor
            Source points of shape (N, 3).
        target: torch.Tensor
            Target points of shape (N, 3).

    Returns:
        R: torch.Tensor
            Rotation matrix of shape (3, 3).
        t: torch.Tensor
            Translation vector of shape (3,).
    """
    source_mean = source.mean(dim=0)
    target_mean = target.mean(dim=0)

    source_centered = source - source_mean
    target_centered = target - target_mean

    H = source_centered.T @ target_centered

    H_cpu = H.cpu()
    U, S, Vt = torch.linalg.svd(H_cpu)

    d = torch.det(Vt.T @ U.T)
    correction = torch.diag(torch.tensor([1.0, 1.0, d.sign()]))

    R = (Vt.T @ correction @ U.T).to(source.device)
    t = target_mean - R @ source_mean

    return R, t


def sample_mesh(vertices: torch.Tensor, faces: torch.Tensor, num_samples: int) -> torch.Tensor:
    """
    Sample points from mesh surface.

    Args:
        vertices: torch.Tensor
            Vertex positions of shape (V, 3).
        faces: torch.Tensor
            Face indices of shape (F, 3).
        num_samples: int
            Number of points to sample.

    Returns:
        torch.Tensor
            Sampled points of shape (num_samples, 3).
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    cross = torch.cross(v1 - v0, v2 - v0, dim=1)
    areas = 0.5 * torch.norm(cross, dim=1)

    cumsum = torch.cumsum(areas, dim=0)
    rand_vals = torch.rand(num_samples, device=vertices.device) * cumsum[-1]
    face_indices = torch.searchsorted(cumsum, rand_vals)

    r1 = torch.rand(num_samples, device=vertices.device)
    r2 = torch.rand(num_samples, device=vertices.device)

    sqrt_r1 = torch.sqrt(r1)
    u = 1.0 - sqrt_r1
    v = sqrt_r1 * (1.0 - r2)
    w = sqrt_r1 * r2

    sampled_v0 = vertices[faces[face_indices, 0]]
    sampled_v1 = vertices[faces[face_indices, 1]]
    sampled_v2 = vertices[faces[face_indices, 2]]

    return u.unsqueeze(1) * sampled_v0 + v.unsqueeze(1) * sampled_v1 + w.unsqueeze(1) * sampled_v2


def chamfer_distance(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute bidirectional Chamfer distance.

    Args:
        source: torch.Tensor
            Source point cloud of shape (N, 3).
        target: torch.Tensor
            Target point cloud of shape (M, 3).

    Returns:
        torch.Tensor
            Scalar Chamfer distance.
    """
    dist = torch.cdist(source, target, p=2).pow(2)
    return dist.min(dim=1)[0].mean() + dist.min(dim=0)[0].mean()


def laplacian_loss(vertices: torch.Tensor, faces: torch.Tensor) -> torch.Tensor:
    """
    Compute Laplacian smoothness loss.

    Args:
        vertices: torch.Tensor
            Vertex positions of shape (V, 3).
        faces: torch.Tensor
            Face indices of shape (F, 3).

    Returns:
        torch.Tensor
            Scalar smoothness loss.
    """
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]

    edge1 = v1 - v0
    edge2 = v2 - v0
    edge3 = v2 - v1

    return (edge1.norm(dim=1).pow(2) + edge2.norm(dim=1).pow(2) + edge3.norm(dim=1).pow(2)).mean()


def bernstein_basis_matrix(degree: int, t: torch.Tensor) -> torch.Tensor:
    """
    Compute Bernstein basis matrix.

    Args:
        degree: int
            Polynomial degree.
        t: torch.Tensor
            Parameters of shape (N,).

    Returns:
        torch.Tensor
            Basis matrix of shape (N, degree+1).
    """
    def binom(n: int, k: int) -> int:
        if k > n or k < 0:
            return 0
        if k == 0 or k == n:
            return 1
        k = min(k, n - k)
        result = 1
        for i in range(k):
            result = result * (n - i) // (i + 1)
        return result

    basis = torch.zeros(t.shape[0], degree + 1, device=t.device, dtype=t.dtype)
    for k in range(degree + 1):
        c = float(binom(degree, k))
        basis[:, k] = c * ((1.0 - t) ** (degree - k)) * (t ** k)

    return basis


def trivariate_warp(coeffs: torch.Tensor, params: torch.Tensor, degree: int = 2) -> torch.Tensor:
    """
    Evaluate trivariate Bernstein-Bezier warp.

    Args:
        coeffs: torch.Tensor
            Coefficients of shape (degree+1, degree+1, degree+1, 3).
        params: torch.Tensor
            Parameters of shape (N, 3) in [0, 1]^3.
        degree: int
            Polynomial degree.

    Returns:
        torch.Tensor
            Displacements of shape (N, 3).
    """
    Br = bernstein_basis_matrix(degree, params[:, 0])
    Bs = bernstein_basis_matrix(degree, params[:, 1])
    Bt = bernstein_basis_matrix(degree, params[:, 2])

    return torch.einsum('ni,nj,nk,ijkd->nd', Br, Bs, Bt, coeffs)


class VertebraFitter:
    """
    Fit template mesh to vertebra scan.
    """

    def __init__(self,
                 template_vertices: torch.Tensor,
                 template_faces: torch.Tensor,
                 template_landmarks: torch.Tensor,
                 degree: int = 2,
                 device: str = 'cuda'):
        """
        Initialize fitter.

        Args:
            template_vertices: torch.Tensor
                Template vertices of shape (V, 3).
            template_faces: torch.Tensor
                Template faces of shape (F, 3).
            template_landmarks: torch.Tensor
                Template landmarks of shape (28, 3).
            degree: int
                Bezier degree.
            device: str
                Device for computation.
        """
        self.vertices = template_vertices.to(device)
        self.faces = template_faces.to(device)
        self.landmarks = template_landmarks.to(device)
        self.degree = degree
        self.device = device

        self.landmark_indices = self._find_landmark_indices()
        self.bbox_min = self.landmarks.min(dim=0)[0]
        self.bbox_max = self.landmarks.max(dim=0)[0]

        self.coeffs = torch.zeros(degree + 1, degree + 1, degree + 1, 3, device=device)
        self.R = torch.eye(3, device=device)
        self.t = torch.zeros(3, device=device)

    def _find_landmark_indices(self) -> torch.Tensor:
        """
        Find vertex indices of landmarks.

        Returns:
            torch.Tensor
                Landmark indices of shape (28,).
        """
        indices = torch.zeros(self.landmarks.shape[0], dtype=torch.long, device=self.device)
        for i, lm in enumerate(self.landmarks):
            distances = torch.norm(self.vertices - lm.unsqueeze(0), dim=1)
            indices[i] = torch.argmin(distances)
        return indices

    def _normalize_params(self, points: torch.Tensor, bbox_min: torch.Tensor, bbox_max: torch.Tensor) -> torch.Tensor:
        """
        Normalize points to [0,1]^3.

        Args:
            points: torch.Tensor
                Points of shape (N, 3).
            bbox_min: torch.Tensor
                Bounding box minimum of shape (3,).
            bbox_max: torch.Tensor
                Bounding box maximum of shape (3,).

        Returns:
            torch.Tensor
                Normalized parameters of shape (N, 3).
        """
        return (points - bbox_min) / (bbox_max - bbox_min + 1e-8)

    def fit(self,
            target_vertices: torch.Tensor,
            target_faces: torch.Tensor,
            target_landmarks: torch.Tensor,
            bezier_iters: int = 200,
            bezier_lr: float = 1e-2) -> torch.Tensor:
        """
        Fit template to target vertebra.

        Args:
            target_vertices: torch.Tensor
                Target vertices of shape (V_t, 3).
            target_faces: torch.Tensor
                Target faces of shape (F_t, 3).
            target_landmarks: torch.Tensor
                Target landmarks of shape (28, 3).
            bezier_iters: int
                Bezier optimization iterations.
            bezier_lr: float
                Bezier learning rate.

        Returns:
            torch.Tensor
                Fitted vertices of shape (V, 3).
        """
        self.R, self.t = kabsch(self.landmarks, target_landmarks)
        aligned_lms = (self.R @ self.landmarks.T).T + self.t

        target_bbox_min = target_vertices.min(dim=0)[0]
        target_bbox_max = target_vertices.max(dim=0)[0]

        self.coeffs = nn.Parameter(torch.zeros(
            self.degree + 1, self.degree + 1, self.degree + 1, 3,
            device=self.device
        ))

        optimizer = torch.optim.Adam([self.coeffs], lr=bezier_lr)
        lm_params = self._normalize_params(aligned_lms, target_bbox_min, target_bbox_max)

        for _ in range(bezier_iters):
            optimizer.zero_grad()
            warped_lms = aligned_lms + trivariate_warp(self.coeffs, lm_params, self.degree)
            loss = torch.nn.functional.mse_loss(warped_lms, target_landmarks)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            target_params = self._normalize_params(target_vertices, target_bbox_min, target_bbox_max)
            warped_target = target_vertices + trivariate_warp(self.coeffs, target_params, self.degree)

        return warped_target


def fit_all(template_path: str = 'template.obj',
            dataset_dir: str = 'dataset/meshes',
            output_dir: str = 'fitted',
            device: str = 'cuda') -> Dict[str, float]:
    """
    Fit template to all vertebrae in dataset.

    Args:
        template_path: str
            Path to template OBJ.
        dataset_dir: str
            Directory with VTK meshes.
        output_dir: str
            Output directory.
        device: str
            Device for computation.

    Returns:
        dict
            Landmark RMSE per specimen.

    Outputs:
        {output_dir}/<specimen>_fitted.obj - Fitted mesh for each vertebra
    """
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True, parents=True)

    template_verts, template_faces, template_lms = load_obj(template_path, device)

    fitter = VertebraFitter(template_verts, template_faces, template_lms, device=device)

    dataset_path = Path(dataset_dir)
    vtk_files = sorted(dataset_path.glob('*.vtk'))

    results = {}

    for vtk_file in vtk_files:
        json_file = vtk_file.with_suffix('.mrk.json')
        specimen_name = vtk_file.stem

        target_verts, target_faces, target_lms = load_vtk(str(vtk_file), str(json_file), device)

        fitted_verts = fitter.fit(target_verts, target_faces, target_lms)

        target_lm_indices = torch.zeros(target_lms.shape[0], dtype=torch.long, device=device)
        for i, lm in enumerate(target_lms):
            distances = torch.norm(target_verts - lm.unsqueeze(0), dim=1)
            target_lm_indices[i] = torch.argmin(distances)

        error = torch.norm(
            fitted_verts[target_lm_indices] - target_lms,
            dim=1
        ).mean().item()

        results[specimen_name] = error

        fitted_np = fitted_verts.cpu().numpy()
        faces_np = target_faces.cpu().numpy()

        output_file = output_path / f"{specimen_name}_fitted.obj"
        with open(output_file, 'w') as f:
            for v in fitted_np:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in faces_np:
                f.write(f"f {face[0]+1} {face[1]+1} {face[2]+1}\n")

    return results


if __name__ == '__main__':
    results = fit_all(device='mps')
