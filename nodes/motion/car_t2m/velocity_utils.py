"""Velocity-space post/pre-processing for SOMA-30 Kimodo features.

Transforms the stock 369-dim KimodoMotionRep layout into a 368-dim
velocity-space layout by rewriting four of the six blocks:

  [0:3]    smooth_root_pos         XYZ abs        -> [dx, y, dz]   (XZ finite-diff; Y abs)
  [3:5]    global_root_heading     [cos, sin]     -> scalar dtheta  (width 2 -> 1)
  [5:95]   local_joints_positions  pelvis-rel     -> unchanged
  [95:275] global_rot_data         global 6D      -> local parent-relative 6D
  [275:365] velocities             global frame   -> local frame (root-heading rotated)
  [365:369] foot_contacts          binary         -> unchanged

Output dim: 3 + 1 + 90 + 180 + 90 + 4 = 368. Frame 0 is dropped so the
stored sequence has length T-1 (velocities are well-defined on frames 1..T-1).

Decoder: inverse_to_kimodo(..., init_heading=0.0, init_xz=(0,0)) integrates
heading from cumulative dtheta, rotates local velocities back to global, and
rebuilds the 369-dim Kimodo feature layout so KimodoMotionRep.inverse can be
applied directly.
"""

from __future__ import annotations

import numpy as np
import torch

# Stock 369-dim Kimodo layout (with 30 joints)
NJOINTS = 30
KIMODO_SLICES = {
    "smooth_root_pos":        slice(0,   3),
    "global_root_heading":    slice(3,   5),
    "local_joints_positions": slice(5,   5 + NJOINTS * 3),        # 5:95
    "global_rot_data":        slice(5 + NJOINTS * 3,
                                    5 + NJOINTS * 3 + NJOINTS * 6),  # 95:275
    "velocities":             slice(5 + NJOINTS * 9,
                                    5 + NJOINTS * 12),              # 275:365
    "foot_contacts":          slice(5 + NJOINTS * 12,
                                    5 + NJOINTS * 12 + 4),          # 365:369
}
KIMODO_DIM = 5 + NJOINTS * 12 + 4  # 369

# Velocity-space 368-dim layout
VEL_DIM = 3 + 1 + NJOINTS * 3 + NJOINTS * 6 + NJOINTS * 3 + 4  # 368
VEL_SLICES = {
    "smooth_root_vel":        slice(0,   3),                        # [dx, y, dz]
    "root_ang_vel":           slice(3,   4),                        # dtheta scalar
    "local_joints_positions": slice(4,   4 + NJOINTS * 3),          # 4:94
    "local_rot_data":         slice(4 + NJOINTS * 3,
                                    4 + NJOINTS * 3 + NJOINTS * 6),  # 94:274
    "local_velocities":       slice(4 + NJOINTS * 9,
                                    4 + NJOINTS * 12),              # 274:364
    "foot_contacts":          slice(4 + NJOINTS * 12,
                                    4 + NJOINTS * 12 + 4),          # 364:368
}


# ---- 6D <-> 3x3 rotation matrix ---------------------------------------------

def _cont6d_to_matrix(cont6d: torch.Tensor) -> torch.Tensor:
    """[..., 6] -> [..., 3, 3]. Same Gram-Schmidt as kimodo.geometry."""
    x_raw = cont6d[..., :3]
    y_raw = cont6d[..., 3:]
    x = x_raw / torch.linalg.norm(x_raw, dim=-1, keepdim=True).clamp_min(1e-8)
    z = torch.cross(x, y_raw, dim=-1)
    z = z / torch.linalg.norm(z, dim=-1, keepdim=True).clamp_min(1e-8)
    y = torch.cross(z, x, dim=-1)
    return torch.stack([x, y, z], dim=-1)


def _matrix_to_cont6d(mat: torch.Tensor) -> torch.Tensor:
    """[..., 3, 3] -> [..., 6]: first two columns."""
    return torch.cat([mat[..., 0], mat[..., 1]], dim=-1)


# ---- forward: Kimodo 369 -> velocity-space 368 ------------------------------

def kimodo_to_velocity(feats369: np.ndarray, joint_parents: np.ndarray) -> np.ndarray:
    """Convert a [T, 369] Kimodo feature block to a [T-1, 368] velocity-space block.

    Args:
        feats369: stock KimodoMotionRep features for one clip, canonicalized.
        joint_parents: length-NJOINTS int array of parent indices (root = -1).

    Returns:
        [T-1, 368] float32. Frame 0 is dropped (finite-diff / cumulative-origin
        is frame 0); output frame i corresponds to kimodo frame i+1.
    """
    if feats369.ndim != 2 or feats369.shape[1] != KIMODO_DIM:
        raise ValueError(f"expected [T, {KIMODO_DIM}], got {feats369.shape}")
    T = feats369.shape[0]
    if T < 2:
        raise ValueError(f"need at least 2 frames, got T={T}")

    feats = torch.from_numpy(feats369.astype(np.float32))

    smooth_root      = feats[:, KIMODO_SLICES["smooth_root_pos"]]         # [T, 3]
    heading_cs       = feats[:, KIMODO_SLICES["global_root_heading"]]     # [T, 2]
    local_joint_pos  = feats[:, KIMODO_SLICES["local_joints_positions"]]  # [T, 90]
    global_rot_6d    = feats[:, KIMODO_SLICES["global_rot_data"]].reshape(T, NJOINTS, 6)
    global_vel       = feats[:, KIMODO_SLICES["velocities"]].reshape(T, NJOINTS, 3)
    foot             = feats[:, KIMODO_SLICES["foot_contacts"]]           # [T, 4]

    # 1) smooth_root_pos: XZ finite-diff velocity; Y kept absolute.
    dx = smooth_root[1:, 0] - smooth_root[:-1, 0]
    dz = smooth_root[1:, 2] - smooth_root[:-1, 2]
    y_abs = smooth_root[1:, 1]
    smooth_root_vel = torch.stack([dx, y_abs, dz], dim=-1)  # [T-1, 3]

    # 2) heading: [cos, sin] -> scalar dtheta via finite-diff wrapped to (-pi, pi].
    theta = torch.atan2(heading_cs[:, 1], heading_cs[:, 0])  # [T]
    dtheta = (theta[1:] - theta[:-1] + np.pi) % (2 * np.pi) - np.pi  # [T-1]
    root_ang_vel = dtheta.unsqueeze(-1)  # [T-1, 1]

    # 3) local_joints_positions: unchanged (already pelvis-relative).
    local_joint_pos_out = local_joint_pos[1:]  # [T-1, 90]

    # 4) global -> local parent-relative 6D rotations.
    g_mats = _cont6d_to_matrix(global_rot_6d)  # [T, J, 3, 3]
    parents = torch.as_tensor(joint_parents, dtype=torch.long)
    parent_mats = g_mats[:, parents]           # [T, J, 3, 3] (root's parent = -1 -> last joint: masked below)
    # Root's parent is itself: use identity so local_rot(root) == global_rot(root).
    eye = torch.eye(3).expand_as(g_mats[:, :1, :, :])  # [T, 1, 3, 3]
    root_mask = (parents == -1)
    if root_mask.sum() != 1:
        raise ValueError(f"expected exactly 1 root joint, parents={parents.tolist()}")
    root_idx = int(torch.nonzero(root_mask, as_tuple=False)[0, 0])
    parent_mats[:, root_idx] = eye[:, 0]
    local_mats = torch.einsum("tjmn,tjno->tjmo", parent_mats.transpose(-1, -2), g_mats)
    local_rot_6d = _matrix_to_cont6d(local_mats).reshape(T, NJOINTS * 6)
    local_rot_6d_out = local_rot_6d[1:]  # [T-1, 180]

    # 5) velocities: rotate by inverse root heading so they live in the root-local frame.
    cos_t, sin_t = heading_cs[1:, 0], heading_cs[1:, 1]  # heading at frame t
    # Inverse rotation about Y: [[cos, 0, -sin],[0,1,0],[sin,0,cos]] -- but this is
    # the inverse of the rotation that maps local->global. Define:
    #   local_v = R(-theta) @ global_v, where R(theta) is rotation about +Y by theta.
    # R(-theta) = [[ cos,  0, sin], [0, 1, 0], [-sin, 0, cos]]
    vx, vy, vz = global_vel[1:, :, 0], global_vel[1:, :, 1], global_vel[1:, :, 2]  # [T-1, J]
    lx = cos_t.unsqueeze(-1) * vx + sin_t.unsqueeze(-1) * vz
    ly = vy
    lz = -sin_t.unsqueeze(-1) * vx + cos_t.unsqueeze(-1) * vz
    local_vel = torch.stack([lx, ly, lz], dim=-1).reshape(T - 1, NJOINTS * 3)

    # 6) foot_contacts: unchanged (sampled at t>=1).
    foot_out = foot[1:]

    out = torch.cat([
        smooth_root_vel,
        root_ang_vel,
        local_joint_pos_out,
        local_rot_6d_out,
        local_vel,
        foot_out,
    ], dim=-1)
    if out.shape[1] != VEL_DIM:
        raise RuntimeError(f"internal: got dim {out.shape[1]}, expected {VEL_DIM}")
    return out.numpy().astype(np.float32)


# ---- inverse: velocity-space 368 -> Kimodo 369 ------------------------------

def velocity_to_kimodo(
    feats368: np.ndarray,
    joint_parents: np.ndarray,
    init_heading: float = 0.0,
    init_xz: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Integrate a [T, 368] velocity-space block back into a [T, 369] Kimodo block.

    Frame 0 of the output corresponds to the initial state (init_heading, init_xz)
    with heading / smooth-root velocities zeroed. Subsequent frames integrate
    dtheta and (dx, dz). Local velocities are rotated back to the global frame
    using the integrated heading. Local rotations are composed with the parent
    chain to recover global rotations (required by KimodoMotionRep.inverse).

    Canonicalized clips should pass init_heading=0.0 and init_xz=(0,0).
    """
    if feats368.ndim != 2 or feats368.shape[1] != VEL_DIM:
        raise ValueError(f"expected [T, {VEL_DIM}], got {feats368.shape}")
    T = feats368.shape[0]

    feats = torch.from_numpy(feats368.astype(np.float32))
    smooth_root_vel = feats[:, VEL_SLICES["smooth_root_vel"]]       # [T, 3] = [dx, y, dz]
    root_ang_vel    = feats[:, VEL_SLICES["root_ang_vel"]].squeeze(-1)  # [T]
    local_joint_pos = feats[:, VEL_SLICES["local_joints_positions"]]
    local_rot_6d    = feats[:, VEL_SLICES["local_rot_data"]].reshape(T, NJOINTS, 6)
    local_vel       = feats[:, VEL_SLICES["local_velocities"]].reshape(T, NJOINTS, 3)
    foot            = feats[:, VEL_SLICES["foot_contacts"]]

    # Integrate heading: theta(t) = init + cumsum(dtheta_1..t). Frame 0 = init.
    theta = torch.empty(T)
    theta[0] = float(init_heading)
    if T > 1:
        theta[1:] = float(init_heading) + torch.cumsum(root_ang_vel[1:], dim=0)
    # Wrap for numerical hygiene; cos/sin don't care, but output stays bounded.
    theta = (theta + np.pi) % (2 * np.pi) - np.pi
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    heading_cs = torch.stack([cos_t, sin_t], dim=-1)  # [T, 2]

    # Integrate XZ: x(t) = init + cumsum(dx_1..t). Y is stored absolute.
    x = torch.empty(T)
    z = torch.empty(T)
    x[0] = float(init_xz[0])
    z[0] = float(init_xz[1])
    if T > 1:
        x[1:] = float(init_xz[0]) + torch.cumsum(smooth_root_vel[1:, 0], dim=0)
        z[1:] = float(init_xz[1]) + torch.cumsum(smooth_root_vel[1:, 2], dim=0)
    y = smooth_root_vel[:, 1]
    smooth_root = torch.stack([x, y, z], dim=-1)  # [T, 3]

    # Local -> global velocities. global_v = R(theta) @ local_v.
    # R(theta) about +Y: [[cos, 0, -sin], [0, 1, 0], [sin, 0, cos]]
    lx, ly, lz = local_vel[..., 0], local_vel[..., 1], local_vel[..., 2]
    gx =  cos_t.unsqueeze(-1) * lx - sin_t.unsqueeze(-1) * lz
    gy = ly
    gz =  sin_t.unsqueeze(-1) * lx + cos_t.unsqueeze(-1) * lz
    global_vel = torch.stack([gx, gy, gz], dim=-1)  # [T, J, 3]

    # Local -> global rotations via parent chain (topological order: parent < child).
    l_mats = _cont6d_to_matrix(local_rot_6d)                # [T, J, 3, 3]
    g_mats = torch.zeros_like(l_mats)
    parents = torch.as_tensor(joint_parents, dtype=torch.long).tolist()
    for j, p in enumerate(parents):
        if p == -1:
            g_mats[:, j] = l_mats[:, j]
        else:
            g_mats[:, j] = torch.einsum("tmn,tno->tmo", g_mats[:, p], l_mats[:, j])
    global_rot_6d = _matrix_to_cont6d(g_mats).reshape(T, NJOINTS * 6)

    out = torch.cat([
        smooth_root,
        heading_cs,
        local_joint_pos,
        global_rot_6d,
        global_vel.reshape(T, NJOINTS * 3),
        foot,
    ], dim=-1)
    if out.shape[1] != KIMODO_DIM:
        raise RuntimeError(f"internal: got dim {out.shape[1]}, expected {KIMODO_DIM}")
    return out.numpy().astype(np.float32)


def skeleton_parents_np(skeleton) -> np.ndarray:
    """Pull parent indices off a kimodo skeleton object as an np int array."""
    parents = skeleton.joint_parents
    # Can be list[Tensor] or Tensor.
    if hasattr(parents, "tolist"):
        parents = parents.tolist()
    return np.array([int(p) for p in parents], dtype=np.int64)


def inflate_pruned(
    feats_pruned: np.ndarray,
    active_dims: np.ndarray,
    const_fill: np.ndarray,
) -> np.ndarray:
    """Re-insert constant dims dropped by prune_constant_dims.

    Args:
      feats_pruned: [T, D_out] pruned velocity-space features.
      active_dims:  [D_out] int64 indices into the original D_in layout.
      const_fill:   [D_in] fill values for the dropped dims (per-dim mean).

    Returns:
      [T, D_in] features in the original velocity-space layout. The returned
      array is identity-equal to the original on active dims and equal to
      const_fill on dropped dims.
    """
    if feats_pruned.ndim != 2:
        raise ValueError(f"feats_pruned must be [T, D_out], got {feats_pruned.shape}")
    T = feats_pruned.shape[0]
    D_in = int(const_fill.shape[0])
    out = np.broadcast_to(const_fill.astype(np.float32), (T, D_in)).copy()
    out[:, active_dims] = feats_pruned.astype(np.float32)
    return out


def recompose_body_with_path(feats310_body, active_dims, const_fill,
                             joint_parents, path_xz, heading=None,
                             face_alpha_offset=None):
    """Merge a body's articulation with an EXTERNAL root trajectory.

    Default (heading=None): keep the body's OWN dtheta — its natural gait
    facing (the body was trained on curvy walks so it already turns with the
    path); only the absolute root position is retargeted to `path_xz`. This
    is the correct decomposition: overwriting dtheta with a path-derived
    heading double-counts the turn and makes the body face the wrong way
    (kimodo true heading is NOT the path tangent — verified, ~29deg std).

    heading given ([T] rad): overwrite dtheta from it (legacy / identity
    test: feeding the body's own GT heading reproduces the original exactly).

    feats310_body : [T, 310] raw (denormalized) pruned velocity features.
    path_xz       : [T, 2] absolute (x, z) the root should follow.
    """
    f = np.asarray(feats310_body, np.float32).copy()
    T = f.shape[0]
    active = np.asarray(active_dims).reshape(-1)
    i_dx = int(np.where(active == 0)[0][0])     # unpruned 0 = dx
    i_dz = int(np.where(active == 2)[0][0])     # unpruned 2 = dz
    pth = np.asarray(path_xz, np.float32)
    # per-frame WORLD deltas; frame 0 is the init state (vel zeroed in decoder)
    ddx = np.zeros(T, np.float32); ddz = np.zeros(T, np.float32)
    ddx[1:] = pth[1:, 0] - pth[:-1, 0]
    ddz[1:] = pth[1:, 1] - pth[:-1, 1]
    f[:, i_dx] = ddx
    f[:, i_dz] = ddz

    if heading is not None:
        # LEGACY passthrough (used by the startup identity guard): only
        # dx/dz/dtheta from the given heading, NO rot6d rotation -> feeding
        # the body's own GT heading reproduces the original exactly.
        heading = np.asarray(heading, np.float32).reshape(-1)
        dthL = np.where(active == 3)[0]
        if dthL.size:
            dtl = np.zeros(T, np.float32)
            dtl[1:] = (np.diff(heading) + np.pi) % (2 * np.pi) - np.pi
            f[:, int(dthL[0])] = dtl
        f368 = inflate_pruned(f, active, const_fill)
        return velocity_to_kimodo(
            f368, joint_parents, init_heading=float(heading[0]),
            init_xz=(float(pth[0, 0]), float(pth[0, 1])))

    # The rendered skeleton orientation comes from the ROOT 6D rotation
    # ([94:100] in pruned-310), NOT dtheta. The decoded body barely turns
    # (VQ ~halves an already-small turn), so facing MUST be imposed here by
    # rotating root rot6d by R_y(alpha) — the IDENTICAL operation
    # build_smooth_curve_walk uses (so the convention is guaranteed). In that
    # generator, base-forward velocity rotated by alpha gives path tangent
    # atan2(dz,dx) = -alpha  =>  alpha(t) = -atan2(dz, dz...) of the path.
    # Convention pinned by analytic calibration (skeleton-forward vs
    # path-tangent, residual 0.00 deg, slope -1.0 confirms 1:1):
    #   alpha = -atan2(dz,dx) + 1.3499 rad   (= pi/2 - 12.7 deg)
    _ALPHA_OFF = 1.3499
    spd = np.hypot(ddx, ddz)
    alpha = (-np.arctan2(ddz, ddx) + _ALPHA_OFF).astype(np.float32)  # [T]
    # frame 0 and near-zero-speed frames: hold the next valid heading
    valid = spd > 1e-6
    if valid.any():
        first = int(np.argmax(valid))
        alpha[:first + 1] = alpha[first]
        for t in range(1, T):
            if not valid[t]:
                alpha[t] = alpha[t - 1]
    # Predicted-facing hook: a per-frame additive offset (radians) on top of
    # the velocity-derived alpha. offset=0 -> identical to the velocity
    # (face-along-travel) behaviour; ~pi -> backward; ~+-pi/2 -> sideways.
    # This is how the controller's predicted heading drives facing.
    if face_alpha_offset is not None:
        off = np.asarray(face_alpha_offset, np.float32).reshape(-1)
        if off.shape[0] != T:                      # tolerate length mismatch
            off = np.resize(off, T)
        alpha = (alpha + off).astype(np.float32)
    rot6d = f[:, 94:100].astype(np.float32).copy()
    x_raw = rot6d[:, :3]; y_raw = rot6d[:, 3:]
    x_n = x_raw / np.maximum(np.linalg.norm(x_raw, axis=-1, keepdims=True), 1e-8)
    z_n = np.cross(x_n, y_raw)
    z_n = z_n / np.maximum(np.linalg.norm(z_n, axis=-1, keepdims=True), 1e-8)
    y_n = np.cross(z_n, x_n)
    R = np.stack([x_n, y_n, z_n], axis=-1)
    ca, sa = np.cos(alpha), np.sin(alpha)
    Ry = np.zeros((T, 3, 3), np.float32)
    Ry[:, 0, 0] = ca;  Ry[:, 0, 2] = sa
    Ry[:, 1, 1] = 1.0
    Ry[:, 2, 0] = -sa; Ry[:, 2, 2] = ca
    R_new = np.einsum("tij,tjk->tik", Ry, R)
    f[:, 94:97]  = R_new[:, :, 0]
    f[:, 97:100] = R_new[:, :, 1]
    # dtheta: keep consistent with the imposed facing (velocity-channel use).
    dth = np.where(active == 3)[0]
    if dth.size:
        dt = np.zeros(T, np.float32)
        dt[1:] = (np.diff(alpha) + np.pi) % (2 * np.pi) - np.pi
        f[:, int(dth[0])] = dt
    f368 = inflate_pruned(f, active, const_fill)
    return velocity_to_kimodo(
        f368, joint_parents,
        init_heading=0.0,
        init_xz=(float(pth[0, 0]), float(pth[0, 1])))
