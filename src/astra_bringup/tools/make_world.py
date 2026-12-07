import argparse
import json
import math
from pathlib import Path

PAPER_PACK_SCALE = 40.0 / 55.0
ITEMS = {
    'can_slim': (True, [(0.053, 0.053, 0.0, 0.134)]),
    'pet_bottle': (True, [(0.065, 0.065, 0.0, 0.160), (0.044, 0.044, 0.160, 0.175), (0.030, 0.030, 0.175, 0.210)]),
    'paper_pack': (False, [(0.055 * PAPER_PACK_SCALE, 0.055 * PAPER_PACK_SCALE, 0.0, 0.095 * PAPER_PACK_SCALE)]),
}
ITEM_Z = 0.002
BIN = (0.196, 0.246, 0.16)
BIN_PARTS = (
    ('floor', 0.0, 0.0, 0.0015, 0.196, 0.246, 0.003),
    ('lip', 0.0965, 0.0, 0.0125, 0.003, 0.24, 0.025),
    ('back', -0.0965, 0.0, 0.08, 0.003, 0.246, 0.16),
    ('left', 0.0, 0.1215, 0.08, 0.196, 0.003, 0.16),
    ('right', 0.0, -0.1215, 0.08, 0.196, 0.003, 0.16),
)
OBSTACLE = (0.3, 0.2, 0.2)
OBSTACLE_SET = 'set_1'
LAYOUT_FILE = 'project3_arena_quad_layout.json'
PROPS_FILE = 'mission_props.json'
RES = 0.0125
PAD = 0.3
HEIGHT = 0.4


def arena_boxes(layout):
    boxes = []
    for b in layout['collision_boxes']:
        boxes.append((b['name'], *b['center'], 0.0, *b['size'], False))
    for m in layout['mounts']:
        h = max(m['h'], m.get('top_h', m['h']))
        boxes.append((f"mount_{m['node']}_{m['type']}", *m['xy'], h / 2.0, 0.0, 2 * m['r'], 2 * m['r'], h, True))
    return boxes


def bin_boxes(layout, props):
    boxes = []
    for sid, info in layout['sets'].items():
        ox, oy = info['origin_sim_m']
        for b in props['bins']:
            x, y = ox + b['xy_mm'][0] / 1000.0, oy + b['xy_mm'][1] / 1000.0
            boxes.append((f"{sid}/{b['name']}", x, y, BIN[2] / 2.0, math.radians(b['yaw_deg']), *BIN, False))
    return boxes


def fixed_boxes(layout, props):
    return arena_boxes(layout) + bin_boxes(layout, props)


def bin_wall_boxes(layout, props):
    boxes = []
    for sid, info in layout['sets'].items():
        ox, oy = info['origin_sim_m']
        for b in props['bins']:
            bx, by = ox + b['xy_mm'][0] / 1000.0, oy + b['xy_mm'][1] / 1000.0
            yaw = math.radians(b['yaw_deg'])
            c, s = math.cos(yaw), math.sin(yaw)
            for part, lx, ly, lz, sx, sy, sz in BIN_PARTS:
                boxes.append((f"{sid}/{b['name']}/{part}", bx + lx * c - ly * s, by + lx * s + ly * c, lz, yaw, sx,
                              sy, sz, False))
    return boxes


def item_boxes(layout, props):
    boxes = []
    for sid, info in layout['sets'].items():
        ox, oy = info['origin_sim_m']
        for it in props['default_items']:
            round_, parts = ITEMS[it['asset']]
            x, y = ox + it['xy_mm'][0] / 1000.0, oy + it['xy_mm'][1] / 1000.0
            yaw = math.radians(it.get('yaw_deg', 0.0))
            for sx, sy, z0, z1 in parts:
                boxes.append((f"{sid}/{it['name']}", x, y, ITEM_Z + (z0 + z1) / 2.0, yaw, sx, sy, z1 - z0, round_))
    return boxes


def obstacle_boxes(layout, props):
    ox, oy = layout['sets'][OBSTACLE_SET]['origin_sim_m']
    return {name: (f'{OBSTACLE_SET}/Obstacle', ox + o['xy_mm'][0] / 1000.0, oy + o['xy_mm'][1] / 1000.0,
                   0.001 + OBSTACLE[2] / 2.0, math.radians(o.get('yaw_deg', 0.0)), *OBSTACLE, False)
            for name, o in props['obstacles'].items()}


def write_map(boxes, layout, out, name, res=RES, pad=PAD, height=HEIGHT):
    sx, sy = layout['size_m'][:2]
    x0, y0 = -sx / 2.0 - pad, -sy / 2.0 - pad
    w, h = int(math.ceil((sx + 2 * pad) / res)), int(math.ceil((sy + 2 * pad) / res))
    grid = bytearray([254]) * (w * h)
    hr = 0.5 * res
    for _, cx, cy, cz, yaw, bx, by, bz, is_round in boxes:
        if cz - bz / 2.0 > height:
            continue
        if is_round:
            r = max(bx, by) / 2.0
            r2 = r * r
            hx = hy = r
        else:
            rx, ry = bx / 2.0, by / 2.0
            c, s = math.cos(yaw), math.sin(yaw)
            ac, as_ = abs(c), abs(s)
            hx = rx * ac + ry * as_
            hy = rx * as_ + ry * ac
            cell_proj = hr * (ac + as_)
            lim_x, lim_y = hx + hr, hy + hr
            lim_u, lim_v = rx + cell_proj, ry + cell_proj
        i0 = max(0, math.floor((cx - hx - x0) / res))
        i1 = min(w - 1, math.floor((cx + hx - x0) / res))
        j0 = max(0, math.floor((cy - hy - y0) / res))
        j1 = min(h - 1, math.floor((cy + hy - y0) / res))
        if is_round:
            for j in range(j0, j1 + 1):
                ymin = y0 + j * res
                dy = cy - min(max(cy, ymin), ymin + res)
                dy2 = dy * dy
                row = (h - 1 - j) * w
                for i in range(i0, i1 + 1):
                    xmin = x0 + i * res
                    dx = cx - min(max(cx, xmin), xmin + res)
                    if dx * dx + dy2 <= r2:
                        grid[row + i] = 0
        else:
            for j in range(j0, j1 + 1):
                dy = y0 + (j + 0.5) * res - cy
                if abs(dy) > lim_y:
                    continue
                row = (h - 1 - j) * w
                for i in range(i0, i1 + 1):
                    dx = x0 + (i + 0.5) * res - cx
                    if abs(dx) <= lim_x and abs(dx * c + dy * s) <= lim_u and abs(-dx * s + dy * c) <= lim_v:
                        grid[row + i] = 0
    out.mkdir(parents=True, exist_ok=True)
    (out / f'{name}.pgm').write_bytes(f'P5\n{w} {h}\n255\n'.encode() + bytes(grid))
    (out / f'{name}.yaml').write_text(
        f'image: {name}.pgm\nmode: trinary\nresolution: {res}\norigin: [{x0:.4f}, {y0:.4f}, 0.0]\n'
        'negate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n')


def values(boxes):
    return [round(v, 5) for b in boxes for v in b[1:8]]


def write_world(boxes, obstacles, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        'grasp_server:\n  ros__parameters:\n    world_frame: world\n'
        f'    world_ids: {json.dumps([b[0] for b in boxes])}\n'
        f'    world_boxes: {json.dumps(values(boxes))}\n'
        f'    world_round: {json.dumps(sorted({b[0] for b in boxes if b[8]}))}\n'
        f'    obstacle_variants: {json.dumps(list(obstacles))}\n'
        f'    obstacle_boxes: {json.dumps(values(obstacles.values()))}\n')


def main():
    parser = argparse.ArgumentParser(description='Nav2 maps and grasp planning world from the sim mission layout')
    parser.add_argument('--layout', type=Path, required=True)
    parser.add_argument('--props', type=Path, required=True)
    parser.add_argument('--map-dir', type=Path, required=True)
    parser.add_argument('--world', type=Path, required=True)
    parser.add_argument('--res', type=float, default=RES)
    parser.add_argument('--pad', type=float, default=PAD)
    parser.add_argument('--height', type=float, default=HEIGHT)
    args = parser.parse_args()

    layout = json.loads(args.layout.read_text())
    props = json.loads(args.props.read_text())
    fixed, items = fixed_boxes(layout, props), item_boxes(layout, props)
    write_map(fixed, layout, args.map_dir, 'arena', args.res, args.pad, args.height)
    write_map(fixed + items, layout, args.map_dir, 'items', args.res, args.pad, args.height)
    write_world(arena_boxes(layout) + bin_wall_boxes(layout, props) + items, obstacle_boxes(layout, props), args.world)


if __name__ == '__main__':
    main()
