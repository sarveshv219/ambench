# Copyright (c) 2026, The AM-Bench Contributors.
#
# SPDX-License-Identifier: Apache-2.0

"""Live USD geometry in Viser. Import after Isaac Lab's AppLauncher bootstrap."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import trimesh
import viser
from pxr import Usd, UsdGeom, UsdShade

if TYPE_CHECKING:
    from ambench.tasks.base.base_env import BaseEnv


class ViserScene:
    """Mirror one PPO environment using simulator body-link poses.

    USD supplies visual geometry and local transforms once; Isaac Lab supplies
    live rigid-body poses. Collision/guide meshes are excluded. Materials use
    solid diffuse colors; textures and animated propeller visuals are not copied.
    """

    def __init__(self, server: viser.ViserServer, task: BaseEnv) -> None:
        self.server = server
        self.task = task
        self.body_frames: list[tuple[object, int, viser.FrameHandle]] = []
        self.mesh_count = 0
        self.vertex_count = 0
        server.scene.set_up_direction("+z")
        server.scene.add_grid("/ground", width=10, height=8, plane="xy")
        stage = task.sim.stage
        cache = UsdGeom.XformCache()
        self.assets = {**task.scene.articulations, **task.scene.rigid_objects}
        for asset_name, asset in self.assets.items():
            fallback_color = (65, 170, 210) if asset_name == "robot" else (155, 165, 180)
            paths = getattr(asset.root_physx_view, "link_paths", None)
            paths = paths[0] if paths is not None else asset.root_physx_view.prim_paths[: asset.num_bodies]
            for body_idx, (body_name, path) in enumerate(zip(asset.body_names, paths, strict=True)):
                frame_path = f"/sim/{asset_name}/{body_name}"
                frame = server.scene.add_frame(frame_path, show_axes=False)
                self.body_frames.append((asset, body_idx, frame))
                body_prim = stage.GetPrimAtPath(path)
                # Body-link poses have no scale. Retain inherited USD scale in
                # the baked mesh, including the randomized button dimensions.
                body_inverse = cache.GetLocalToWorldTransform(body_prim).RemoveScaleShear().GetInverse()
                for prim in Usd.PrimRange(body_prim, Usd.TraverseInstanceProxies()):
                    if not prim.IsA(UsdGeom.Gprim):
                        continue
                    imageable = UsdGeom.Imageable(prim)
                    if imageable.ComputePurpose() in ("guide", "proxy") or imageable.ComputeVisibility() == "invisible":
                        continue
                    mesh = visual_mesh(prim)
                    transform = cache.GetLocalToWorldTransform(prim) * body_inverse
                    mesh.apply_transform(np.asarray(transform).T)
                    server.scene.add_mesh_simple(
                        f"{frame_path}/visual_{self.mesh_count}",
                        vertices=np.asarray(mesh.vertices, dtype=np.float32),
                        faces=np.asarray(mesh.faces, dtype=np.uint32),
                        color=visual_color(prim, fallback_color),
                        side="double",
                    )
                    self.mesh_count += 1
                    self.vertex_count += len(mesh.vertices)
        if not self.mesh_count:
            raise RuntimeError("The environment has no visible USD geometry to show in Viser.")
        self.ee_frame = server.scene.add_frame("/markers/ee", axes_length=0.12, axes_radius=0.003)
        self.goal_frame = server.scene.add_frame("/markers/goal", axes_length=0.18, axes_radius=0.004)
        server.scene.add_icosphere("/markers/goal/point", radius=0.018, color=(70, 230, 125))
        self.tip_marker = server.scene.add_icosphere("/markers/tool_tip", radius=0.012, color=(255, 180, 50))
        self.error_line = server.scene.add_line_segments(
            "/markers/goal_error", points=np.zeros((1, 2, 3), dtype=np.float32), colors=(80, 220, 150), line_width=2
        )
        self.trail = server.scene.add_line_segments(
            "/markers/ee_trail", points=np.zeros((1, 2, 3), dtype=np.float32), colors=(70, 170, 250), line_width=2
        )
        self.trail_points: list[np.ndarray] = []
        low = np.array(task.cfg.failure_position_min)
        high = np.array(task.cfg.failure_position_max)
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        edges = [(a, b) for a in range(8) for b in range(a + 1, 8) if (a ^ b) in (1, 2, 4)]
        self.workspace = server.scene.add_line_segments(
            "/workspace", points=corners[np.array(edges)].astype(np.float32), colors=(240, 185, 75), line_width=1
        )
        self.update()

    def update(self, *, append_trail: bool = True) -> float:
        """Send current body/goal poses and return EE-link goal distance in meters."""
        task = self.task
        states = {id(asset): asset.data.body_link_state_w[0].detach().cpu().numpy() for asset in self.assets.values()}
        origin = task.scene.env_origins[0].cpu().numpy()
        with self.server.atomic():
            for asset, body_idx, handle in self.body_frames:
                pose = states[id(asset)][body_idx]
                handle.position = pose[:3] - origin
                handle.wxyz = pose[3:7]
            ee = states[id(task.robot)][task.ee_link_idx]
            if hasattr(task, "_goal_pose"):
                goal_pos, goal_quat = task._goal_pose()
            else:
                goal_pos = task.button.data.body_link_pos_w[:, task.button_plunger_idx] + task.actions.new_tensor(
                    task.cfg.target_offset
                )
                goal_quat = task.robot_io.command_to_link_quat(task.wall.data.root_quat_w)
            goal = goal_pos[0].cpu().numpy() - origin
            ee_pos = ee[:3] - origin
            self.ee_frame.position, self.ee_frame.wxyz = ee_pos, ee[3:7]
            self.goal_frame.position = goal
            self.goal_frame.wxyz = goal_quat[0].cpu().numpy()
            tip = task.robot_io.compute_tool_tip_pos_w(task.robot.data.body_link_state_w[:, task.ee_link_idx])
            self.tip_marker.position = tip[0].cpu().numpy() - origin
            self.error_line.points = np.array([[ee_pos, goal]], dtype=np.float32)
            if append_trail:
                self.trail_points.append(ee_pos.copy())
                self.trail_points = self.trail_points[-300:]
            points = np.asarray(self.trail_points, dtype=np.float32)
            self.trail.points = (
                np.stack((points[:-1], points[1:]), axis=1) if len(points) > 1 else np.array([[ee_pos, ee_pos]])
            )
        return float(np.linalg.norm(goal - ee_pos))

    def reset_trail(self) -> None:
        """Clear the path when a new episode or checkpoint starts."""
        self.trail_points.clear()


def visual_mesh(prim: Usd.Prim) -> trimesh.Trimesh:
    """Read visible geometry in its authored local coordinates."""
    if prim.IsA(UsdGeom.Mesh):
        source = UsdGeom.Mesh(prim)
        vertices = np.asarray(source.GetPointsAttr().Get(), dtype=np.float64)
        counts = np.asarray(source.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(source.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        if np.all(counts == 3):
            faces = indices.reshape(-1, 3)
        else:
            starts = np.cumsum(np.r_[0, counts[:-1]])
            faces = np.array([
                (indices[start], indices[start + j], indices[start + j + 1])
                for start, count in zip(starts, counts, strict=True)
                for j in range(1, count - 1)
            ])
        if source.GetOrientationAttr().Get() == "leftHanded":
            faces = faces[:, ::-1]
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=True)
    if prim.IsA(UsdGeom.Cylinder):
        source = UsdGeom.Cylinder(prim)
        mesh = trimesh.creation.cylinder(
            radius=source.GetRadiusAttr().Get(), height=source.GetHeightAttr().Get(), sections=48
        )
        axis = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[source.GetAxisAttr().Get()]
        mesh.apply_transform(trimesh.geometry.align_vectors((0, 0, 1), axis))
        return mesh
    if prim.IsA(UsdGeom.Cube):
        return trimesh.creation.box(extents=(UsdGeom.Cube(prim).GetSizeAttr().Get(),) * 3)
    if prim.IsA(UsdGeom.Sphere):
        return trimesh.creation.icosphere(subdivisions=2, radius=UsdGeom.Sphere(prim).GetRadiusAttr().Get())
    raise ValueError(f"Unsupported visible USD geometry: {prim.GetPath()} ({prim.GetTypeName()}).")


def visual_color(prim: Usd.Prim, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    """Prefer authored display/diffuse color, falling back to an asset color."""
    color = UsdGeom.Gprim(prim).GetDisplayColorAttr().Get()
    if color:
        return tuple(int(c) for c in np.clip(np.asarray(color[0]) * 255, 0, 255))
    material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
    if material:
        surface = material.ComputeSurfaceSource()
        if surface and surface[0]:
            for name in ("diffuseColor", "diffuse_color_constant"):
                value = surface[0].GetInput(name).Get()
                if value is not None:
                    return tuple(int(c) for c in np.clip(np.asarray(value) * 255, 0, 255))
    return fallback
