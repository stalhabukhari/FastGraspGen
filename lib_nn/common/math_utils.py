import torch
from theseus.geometry import SO3


def sample_so3_r3(batch=1):
    """[batch, 4, 4] poses on the CPU: Haar-uniform rotations (theseus SO3.rand) and
    N(0, I) translations."""
    R = SO3().rand(batch)
    t = torch.randn(batch, 3)
    H = torch.eye(4).unsqueeze(0).repeat(batch, 1, 1).to(t)
    H[:, :3, :3] = R.to_matrix()
    H[:, :3, -1] = t
    return H


def so3_exp_th(omega):
    """[..., 3] → [..., 3, 3] SO(3) exp map via theseus (robust at θ≈0)."""
    BNx = omega.shape[:-1]
    R = SO3.exp_map(omega.reshape(-1, 3)).to_matrix()
    return R.reshape(*BNx, 3, 3)


def so3_log_th(R):
    """[..., 3, 3] → [..., 3] SO(3) log map via theseus.

    Theseus implements the full Log including the θ≈π outer-product branch, so
    this is stable near antipodal rotations (the dominant NaN source with a Haar
    SO(3) prior).
    """
    BNx = R.shape[:-2]
    w = SO3(tensor=R.reshape(-1, 3, 3), disable_checks=True).log_map()
    return w.reshape(*BNx, 3)


def R_update(R, v):
    return torch.matmul(R, so3_exp_th(v))


def r_diff(R1, R2):
    R1_T = R1.transpose(-2, -1)
    return so3_log_th(torch.matmul(R1_T, R2))


def svd_H12d_bnx(H12d):
    """[..., 12] → [..., 4, 4]: decode 9D rotation via SVD + 3D translation.

    Projects the 9 raw rotation values to SO(3) via polar decomposition (SVD),
    then corrects reflections with a sign flip on the last singular vector:
        U, _, Vh = svd(M.reshape(3, 3))
        D = diag(1, 1, sign(det(U @ Vh)))
        R = U @ D @ Vh
    Ref: project_to_SO3 in dongyeop3813/Protein-RMF (models/architecture/meanflow_model.py)
    """
    BNx = H12d.shape[:-1]
    flat = H12d.reshape(-1, 12)
    M = flat[..., :9].reshape(-1, 3, 3)
    U, _, Vh = torch.linalg.svd(M)
    det = torch.det(U @ Vh)
    sign = torch.where(det >= 0, torch.ones_like(det), -torch.ones_like(det))
    D = torch.diag_embed(
        torch.stack([torch.ones_like(sign), torch.ones_like(sign), sign], dim=-1)
    )
    R = U @ D @ Vh
    H = torch.zeros(flat.shape[0], 4, 4, device=flat.device, dtype=flat.dtype)
    H[..., :3, :3] = R
    H[..., :3, 3] = flat[..., 9:]
    H[..., 3, 3] = 1.0
    return H.reshape(*BNx, 4, 4)
