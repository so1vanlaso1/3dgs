"""Known-geometry, known-pose fixture for Split or Rescan mechanism tests."""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from run_split_or_rescan_stage3 import f32


SIZE = (480, 320)
BOARD = (984, 516)
TEXT_BOXES = ((140, 37, 844, 166), (140, 183, 844, 312))
MOTIF_BOX = (56, 337, 928, 487)
FONT = Path('C:/Windows/Fonts/consolab.ttf')


@dataclass
class Surface:
    origin: tuple
    u: tuple
    v: tuple
    color: tuple

    def geometry(self):
        origin, u, v = map(np.asarray, (self.origin, self.u, self.v))
        unit_u = u / np.linalg.norm(u)
        unit_v = v / np.linalg.norm(v)
        return origin, u, v, np.cross(unit_u, unit_v)


SURFACES = (
    Surface((-.82, -.43, 2.4), (1.64, 0, 0), (0, .86, 0), (247, 242, 223)),
    Surface((-1.5, -.95, 2.46), (3, 0, 0), (0, 1.9, 0), (135, 156, 168)),
    Surface((-1.5, .95, 2.46), (3, 0, 0), (0, 0, -2.05), (129, 103, 82)),
    Surface((-1.5, -.95, .41), (0, 0, 2.05), (0, 1.9, 0), (142, 141, 143)),
    Surface((1.5, -.95, 2.46), (0, 0, -2.05), (0, 1.9, 0), (125, 137, 147)),
    Surface((-1.5, -.95, .41), (3, 0, 0), (0, 0, 2.05), (187, 189, 184)),
)


@dataclass
class View:
    name: str
    pose: np.ndarray
    k: np.ndarray
    rgb: np.ndarray
    surface: np.ndarray

    @property
    def size(self):
        return self.rgb.shape[1::-1]

    @property
    def board(self):
        return self.surface == 0

    def sample(self, offset_px=0., blur=0.):
        pose = self.pose.copy()
        if offset_px:
            distance = (np.asarray([0, 0, 2.4]) @ pose[:3, :3].T + pose[:3, 3])[2]
            pose[0, 3] += offset_px * distance / self.k[0, 0]
        rgb = cv2.GaussianBlur(self.rgb, (0, 0), blur) if blur else self.rgb
        return f32(pose), f32(self.k), f32(rgb)[None] / 255., None


def make_texture():
    rng = np.random.default_rng(51391)
    alphabet = np.asarray(list('ACDEFHKNPRTVWXY'))
    digits = np.asarray(list('34678'))
    answers = [''.join(rng.choice(alphabet, 5)) + ''.join(rng.choice(digits, 2)) for _ in TEXT_BOXES]
    image = Image.new('RGB', BOARD, SURFACES[0].color)
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(str(FONT), 106)
    for box, answer in zip(TEXT_BOXES, answers):
        x0, y0, x1, y1 = box
        a, b, c, d = font.getbbox(answer)
        draw.text(((x0 + x1 - a - c) / 2, (y0 + y1 - b - d) / 2), answer,
                  font=font, fill=(25, 34, 40))
    draw.rectangle((15, 15, 968, 500), outline=(52, 83, 95), width=6)
    for i, width in enumerate((2, 3, 4, 5, 7, 10, 13)):
        x = 72 + 26 * i
        draw.line((x, 369, x + 32, 456), fill=(28, 38, 45), width=width)
    draw.ellipse((310, 366, 400, 456), outline=(141, 54, 33), width=12)
    draw.polygon([(458, 454), (502, 370), (546, 454)], outline=(43, 111, 96), width=11)
    draw.line([(598, 412), (682, 412), (645, 378), (682, 412), (645, 444)], fill=(35, 64, 92), width=11)
    for row in range(7):
        for col in range(11):
            shade = int(115 + 55 * np.sin(col * .8 + row) + rng.integers(-18, 19))
            x, y = 730 + 15 * col, 357 + 15 * row
            draw.rectangle((x, y, x + 14, y + 14), fill=(shade + 21, shade, shade + 11))
    return np.array(image), answers


def camera(center, aim, focal):
    center = np.asarray(center, dtype=float)
    forward = np.asarray(aim) - center
    forward /= np.linalg.norm(forward)
    right = np.cross([0, 1, 0], forward)
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(forward, right), forward))
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = -rotation @ center
    k = np.array([[focal, 0, SIZE[0] / 2], [0, focal, SIZE[1] / 2], [0, 0, 1.]])
    return pose, k


def texture_rgb(surface_id, u, v, texture):
    if surface_id == 0:
        h, w = texture.shape[:2]
        return cv2.remap(texture, (u * w - .5).astype(np.float32), (v * h - .5).astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    checker = (np.floor(u * 11) + np.floor(v * 8)) % 2 if surface_id == 2 else 0
    band = 11 * np.sin((u * 2 + v) * np.pi) + 14 * checker + 6 * np.sin(v * 31)
    return np.clip(np.asarray(SURFACES[surface_id].color) + band[..., None], 0, 255)


def trace(name, center, aim, focal, texture, supersample=2):
    pose, k = camera(center, aim, focal)
    w, h = SIZE
    y, x = (np.moveaxis(np.indices((h * supersample, w * supersample)), 0, -1) + .5).transpose(2, 0, 1) / supersample
    rays = np.stack(((x - k[0, 2]) / focal, (y - k[1, 2]) / focal, np.ones_like(x)), -1) @ pose[:3, :3]
    best = np.full(x.shape, np.inf)
    labels = np.full(x.shape, 255, dtype=np.uint8)
    rgb = np.zeros((*x.shape, 3), dtype=np.uint8)
    center = np.asarray(center)
    for surface_id, surface in enumerate(SURFACES):
        origin, u_axis, v_axis, normal = surface.geometry()
        denominator = rays @ normal
        depth = np.divide((origin - center) @ normal, denominator,
                          out=np.full_like(best, -1.), where=np.abs(denominator) > 1e-10)
        relative = (center - origin) + rays * depth[..., None]
        u, v = relative @ u_axis / (u_axis @ u_axis), relative @ v_axis / (v_axis @ v_axis)
        visible = (depth > .05) & (depth < best) & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        best[visible] = depth[visible]
        labels[visible] = surface_id
        rgb[visible] = texture_rgb(surface_id, u, v, texture)[visible]
    return View(name, pose, k, cv2.resize(rgb, SIZE, interpolation=cv2.INTER_AREA),
                cv2.resize(labels, SIZE, interpolation=cv2.INTER_NEAREST_EXACT))


def low_resolution(view, factor):
    size = tuple(d // factor for d in view.size)
    k = view.k.copy()
    k[:2, :] /= factor
    return View(view.name, view.pose, k, cv2.resize(view.rgb, size, interpolation=cv2.INTER_AREA),
                cv2.resize(view.surface, size, interpolation=cv2.INTER_NEAREST_EXACT))


def fixture():
    texture, answers = make_texture()
    fit = [trace(f'i{i:02}', (x, .10 * np.sin(i * 2), z), (0, .07, 2.4), 405, texture)
           for i, (x, z) in enumerate(zip(np.linspace(-.54, .54, 10), [-.06, .03, .11, -.09, .08] * 2))]
    target = [trace(f't{i}', (x, y, .96), (0, 0, 2.4), 378, texture)
              for i, (x, y) in enumerate(((-.18, .04), (.19, -.04)))]
    wide = [trace(f'w{i}', (x, y, 0.), (0, .05, 2.4), 405, texture)
            for i, (x, y) in enumerate(((-.33, -.11), (.34, .11)))]
    score = [trace(f's{i}', (x, y, .84), (0, .01, 2.4), 389, texture)
             for i, (x, y) in enumerate(((-.06, -.055), (.055, .045)))]
    room = [trace(f'r{i}', (x, y, z), (0, .09, 2.4), 382, texture)
            for i, (x, y, z) in enumerate(((-.39, .13, -.12), (.0, -.19, -.025), (.45, .13, .06)))]
    return texture, answers, fit, target, wide, score, room


def project(points, view):
    xyz = points @ view.pose[:3, :3].T + view.pose[:3, 3]
    xy = xyz @ view.k.T
    return (xy[:, :2] / xyz[:, 2:3]) - .5, xyz[:, 2]


def rectification(view, box):
    x0, y0, x1, y1 = box
    span = np.array([x1 - x0, y1 - y0])
    texture_xy = np.array([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]) / BOARD
    origin, u, v, _ = SURFACES[0].geometry()
    points = origin + texture_xy[:, :1] * u + texture_xy[:, 1:] * v
    src, _ = project(points, view)
    dst = (np.array([(0, 0), (1, 0), (1, 1), (0, 1)]) * span * .48 - .5).astype(np.float32)
    return cv2.getPerspectiveTransform(src.astype(np.float32), dst), tuple(np.round(span * .48).astype(int))


def seed_room(fit, count, board_count, seed):
    # Stratified exact surface samples; colors are sampled from initial RGB only.
    room_count = count - board_count
    counts = [board_count, room_count * 48 // 100, room_count * 29 // 100,
              room_count * 9 // 100, room_count * 9 // 100]
    counts.append(count - sum(counts))
    positions, scales, quats, colors = [], [], [], []
    for surface_id, (surface, n) in enumerate(zip(SURFACES, counts)):
        rng = np.random.default_rng([seed, surface_id])
        origin, u, v, normal = surface.geometry()
        w, h = np.linalg.norm(u), np.linalg.norm(v)
        cols = int(np.ceil(np.sqrt(n * w / h)))
        rows = int(np.ceil(n / cols))
        cells = rng.permutation(rows * cols)[:n]
        jitter = rng.uniform(.20, .80, size=(n, 2))
        uv = (np.column_stack((cells % cols, cells // cols)) + jitter) / [cols, rows]
        pos = origin + uv[:, :1] * u + uv[:, 1:] * v
        spacing = .66 * np.sqrt(w * h / n)
        # Diagonal covariances in world axes suffice for the axis-aligned fixture.
        scale = np.where(normal == 0, spacing, .0012)
        color = np.zeros((n, 3))
        visible_count = np.zeros(n)
        for view in fit:
            xy, z = project(pos, view)
            x, y = np.rint(xy).astype(int).T
            w_px, h_px = view.size
            inside = (x >= 0) & (x < w_px) & (y >= 0) & (y < h_px) & (z > .05)
            visible = inside & (view.surface[y.clip(0, h_px - 1), x.clip(0, w_px - 1)] == surface_id)
            samples = cv2.remap(view.rgb, xy[:, 0, None].astype(np.float32), xy[:, 1, None].astype(np.float32),
                                cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[:, 0]
            color[visible] += samples[visible] / 255.
            visible_count[visible] += 1
        colors.append(np.where(visible_count[:, None] > 0, color / np.maximum(visible_count[:, None], 1), .55))
        positions.append(pos)
        scales.append(np.broadcast_to(scale, (n, 3)))
        quats.append(np.broadcast_to([1., 0., 0., 0.], (n, 4)))
    return torch.nn.ParameterDict({
        'means': f32(np.concatenate(positions)), 'quats': f32(np.concatenate(quats)),
        'scales': f32(np.log(np.concatenate(scales))), 'opacities': torch.full((count,), -0.65, device='cuda'),
        'sh0': ((f32(np.concatenate(colors)) - .5) / .28209479177387814)[:, None],
        'shN': torch.zeros((count, 0, 3), device='cuda'),
    })
