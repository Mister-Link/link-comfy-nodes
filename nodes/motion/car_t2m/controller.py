"""Closed-loop trajectory controller (inference subset of CAR-T2M
training/train_trajectory_controller.py)."""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _rot(theta):  # [B] -> [B,2,2] world<-local (R(theta)); local<-world = R(-theta)
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack([torch.stack([c, -s], -1),
                        torch.stack([s,  c], -1)], -2)


class TrajController(nn.Module):
    def __init__(self, W=4, hidden=256, layers=1,
                 speed_max=0.12, turn_max_rad=0.2094,  # ~12 deg/frame
                 use_exhausted_flag=False,
                 use_caption=False, clip_dim=512, arrive_r=0.0,
                 predict_yaw0=True, heading_abs=False):
        super().__init__()
        self.W = W
        self.speed_max = float(speed_max)
        self.turn_max = float(turn_max_rad)
        self.predict_yaw0 = bool(predict_yaw0)
        self.heading_abs = bool(heading_abs)
        # Optional caption conditioning: a CLIP text embedding projected and
        # added to the GRU pre-activation each step. Zero-initialized so at
        # iter 0 the model is BIT-IDENTICAL to the no-caption controller
        # (can't destabilize the solved closed-loop dynamics).
        self.use_caption = bool(use_caption)
        if self.use_caption:
            self.cap_proj = nn.Linear(clip_dim, hidden)
            nn.init.zeros_(self.cap_proj.weight)
            nn.init.zeros_(self.cap_proj.bias)
        # +1 input bit = "constraints exhausted" (no future waypoint). When
        # set, the reached-waypoint window is zeroed (kills the orbit signal)
        # and the model is trained (post-exhaustion reg) to walk straight.
        # Gated for backward-compat: old ckpts have no flag -> old in_dim.
        self.use_exhausted_flag = bool(use_exhausted_flag)
        self.arrive_r = float(arrive_r)   # §7.4: >0 => spatial waypoint release
        in_dim = 2 + 3 * W + 1 + (1 if self.use_exhausted_flag else 0)
        self.inp = nn.Linear(in_dim, hidden)
        self.cell = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        # Output = (speed_logit, turn_logit). Bounded via sigmoid/tanh so the
        # path is a physically-plausible locomotion curve BY CONSTRUCTION:
        # step in [0, speed_max], heading change in [-turn_max, +turn_max].
        # No free (dx,dz) -> no teleporty / erratic / backtracking paths.
        # out[:2] = (speed_logit, turn_logit) as before.
        # out[2]  = predicted FACING offset (radians) relative to travel
        #           direction, bounded [-pi,pi] via pi*tanh. 0 => face along
        #           travel (== old behaviour); ~pi => backward; +-pi/2 => side.
        #           This row is zero-init at warm-start so iter0 == old.
        # out[3]  = predicted ABSOLUTE initial body-yaw (radians, pi*tanh).
        #           Read ONLY at t=0 and supervised ONLY on frame 0 against
        #           GT body-yaw fphi(0). Fixes start-of-motion facing: the
        #           travel-relative offset (out[2]) is undefined at t=0 (no
        #           travel) so it can never set a correct standing facing;
        #           this gives a travel-INDEPENDENT initial orientation.
        #           Zero-init -> iter0 identical; load_controller's generic
        #           width-tolerant copy absorbs old 3-wide ckpts (row 3=0).
        self.predict_facing = True
        # output rows: 0=speed, 1=turn, 2=facing (rel offset OR abs yaw),
        #              3=yaw0 (only if predict_yaw0). Drop row 3 (smaller
        #              model) when init_head_gt is used at inference.
        out_dim = 3 + (1 if self.predict_yaw0 else 0)
        self.out = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.out.weight[2:])   # zero-init the facing rows
        nn.init.zeros_(self.out.bias[2:])     # (and yaw0 if present)

    def step(self, feat, h, cap=None):
        pre = self.inp(feat)
        if self.use_caption and cap is not None:
            pre = pre + self.cap_proj(cap)                  # zero-init: no-op @ iter0
        z = torch.relu(pre).unsqueeze(1)                    # [B,1,H]
        y, h = self.cell(z, h)
        return self.out(y.squeeze(1)), h                   # [B,2], h

    def rollout(self, gt, wpx, wpf, T, ss_gt_prob, tbptt=0, cap_feat=None,
                init_head=None, init_face_abs=None,
                still_clamp=False, still_eps=0.005):
        """Closed-loop unroll. ss_gt_prob = P(anchor relative feats on GT pos).
        tbptt>0: detach recurrent state every `tbptt` steps (truncated BPTT)
        so the 200-step closed-loop backprop can't blow up as ss->small.
        init_head: if given ([B] rad), seed the integrated heading with the
        KNOWN start heading (GT first travel dir) instead of 0 -> the path /
        head-faced render is correctly oriented from frame 0 (no prediction)."""
        B = gt.shape[0]; dev = gt.device
        h = torch.zeros(self.cell.num_layers, B, self.cell.hidden_size, device=dev)
        p = gt[:, 0, :].clone()                            # start at GT origin
        head = (torch.zeros(B, device=dev) if init_head is None
                else init_head.to(dev).float().clone())    # known start heading
        s_prev = torch.zeros(B, device=dev)                # last speed
        w_prev = torch.zeros(B, device=dev)                # last turn-rate
        P = [p]
        s_seq, w_seq, ex_seq = [], [], []
        delta_seq = [torch.zeros(B, device=dev)]            # facing offset; f0=0
        head_seq = [head]                                   # frame-0 heading
        face0 = (head.clone() if init_face_abs is None
                 else init_face_abs.to(dev).float().clone())
        face_abs_seq = [face0]                              # abs body-yaw (used when heading_abs=True)
        Wd = self.W
        ar = torch.arange(Wd, device=dev)
        PAD_F = 10 * T                                          # collate pad frame
        n_real = (wpf < PAD_F).sum(dim=1)                       # [B] #real waypoints
        reached = torch.zeros(B, dtype=torch.long, device=dev)  # §7.4 spatially-consumed prefix
        yaw0 = None                                             # abs initial body-yaw, set @t=0
        for t in range(T - 1):
            use_gt = (torch.rand(B, device=dev) < ss_gt_prob).float().unsqueeze(-1)
            anchor = use_gt * gt[:, t, :] + (1 - use_gt) * p   # closed-loop feedback
            # receding-horizon window: frame cursor (+ §7.4 spatial release)
            fcur = (wpf < t).sum(dim=1)                         # [B] frame cursor
            cursor = (torch.maximum(fcur, reached)
                      if self.arrive_r > 0.0 else fcur)         # [B]
            idx = (cursor.unsqueeze(1) + ar).clamp(max=wpf.shape[1] - 1)  # [B,W]
            wx = torch.gather(wpx, 1, idx.unsqueeze(-1).expand(-1, -1, 2))  # [B,W,2]
            wf = torch.gather(wpf, 1, idx).float()                          # [B,W]
            Rm = _rot(-head)                                   # local<-world
            rel = torch.einsum("bij,bwj->bwi", Rm, wx - anchor.unsqueeze(1))  # [B,W,2]
            dt = ((wf - t) / T).clamp(-1, 2).unsqueeze(-1)      # [B,W,1]
            if self.arrive_r > 0.0:
                # §7.4: consume current target on SPATIAL arrival; reaching
                # the last real wp -> exhausted now (no end-orbit till f_last).
                tgt = wx[:, 0, :]                              # [B,2] current target (world)
                is_real = (cursor < n_real)                    # slot 0 is a real wp
                d0 = torch.linalg.norm(tgt - anchor, dim=-1)   # [B] dist->target
                reached = torch.minimum(
                    reached + (is_real & (d0 < self.arrive_r)).long(), n_real)
                ex = (torch.maximum(fcur, reached) >= n_real)  # [B] bool
            else:
                # exhausted = no real (non-pad) waypoint at frame >= t.
                ex = ~(((wpf >= t) & (wpf < PAD_F)).any(dim=1))  # [B] bool
            ex_seq.append(ex.float())
            if self.use_exhausted_flag:
                keep = (~ex).float().view(B, 1, 1)              # zero window if exhausted
                rel = rel * keep
                dt = dt * keep
                feat = torch.cat([
                    torch.stack([s_prev / self.speed_max,
                                 w_prev / self.turn_max], -1),
                    torch.cat([rel, dt], -1).reshape(B, -1),
                    torch.full((B, 1), t / T, device=dev),
                    ex.float().unsqueeze(-1)], -1)
            else:
                feat = torch.cat([
                    torch.stack([s_prev / self.speed_max,
                                 w_prev / self.turn_max], -1),
                    torch.cat([rel, dt], -1).reshape(B, -1),
                    torch.full((B, 1), t / T, device=dev)], -1)
            raw, h = self.step(feat, h, cap_feat)
            if t == 0 and self.predict_yaw0 and raw.shape[1] > 3:
                yaw0 = math.pi * torch.tanh(raw[:, 3])          # [B] in [-pi,pi]
            # Bounded kinematics: speed in [0, speed_max], turn in
            # [-turn_max, +turn_max]. Step along the (turned) heading.
            s = self.speed_max * torch.sigmoid(raw[:, 0])      # [B]
            w = self.turn_max * torch.tanh(raw[:, 1])          # [B]
            if still_clamp:
                # inference-only: zero turn-rate when essentially still AND
                # the waypoint queue is exhausted (per run_constraints_benchmark.md
                # fix #3 — gating on `ex` avoids the speed-zero/turn-clamped
                # degenerate fixed-point that would otherwise stall the path
                # mid-trajectory if speed momentarily dips near a waypoint).
                w = torch.where(ex & (s.abs() < still_eps),
                                torch.zeros_like(w), w)
            w = w
            head = head + w
            dfac = math.pi * torch.tanh(raw[:, 2])             # facing offset [B]
            d_world = s.unsqueeze(-1) * torch.stack(
                [torch.cos(head), torch.sin(head)], dim=-1)    # [B,2]
            p = p + d_world
            P.append(p); s_seq.append(s); w_seq.append(w)
            if self.heading_abs:
                # dfac is interpreted as the ABSOLUTE world-frame body yaw
                # at frame t (not a travel-relative offset).
                face_abs_seq.append(dfac)
                delta_seq.append(torch.zeros_like(dfac))
            else:
                face_abs_seq.append(torch.zeros_like(dfac))
                delta_seq.append(dfac)
            head_seq.append(head)
            s_prev, w_prev = s, w
            # Truncated BPTT: periodically cut the gradient path through the
            # recurrent state + fed-back position so closed-loop training is
            # stable (the divergence at step ~2400 was unbounded BPTT here).
            if tbptt and ((t + 1) % tbptt == 0):
                h = h.detach(); p = p.detach(); head = head.detach()
                s_prev = s_prev.detach(); w_prev = w_prev.detach()
        aux = {"s": torch.stack(s_seq, 1), "w": torch.stack(w_seq, 1),
               "ex": torch.stack(ex_seq, 1),                    # [B,T-1]
               "head": torch.stack(head_seq, 1),                # [B,T] travel head
               "delta": torch.stack(delta_seq, 1),              # [B,T] facing offset (relative)
               "face_abs": (torch.stack(face_abs_seq, 1)
                            if self.heading_abs else None),     # [B,T] abs body yaw
               "yaw0": yaw0}                                    # [B] abs init yaw or None
        return torch.stack(P, dim=1), aux                       # [B,T,2], aux
