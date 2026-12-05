"""Test direct RGB projection and fixed-count planar initialization on Counter development images."""

import cv2
import numpy as np
import torch

import run_split_or_rescan_stage5_counter as counter
from register_split_or_rescan_stage2 import read, sha, write
from run_split_or_rescan_booth_joint import ordered_grid
from run_split_or_rescan_stage3 import csv_rows, f32, render
from score_split_or_rescan_stage2 import centered_crop, cer
from screen_split_or_rescan_stage5_third_room import transcript


OUT = counter.OUT.with_name('stage5_counter_plane_dev_20261201')
DEV = {'carton': [82, 117, 130, 140], 'jar': [56, 58, 59, 67]}
ROWS = 1282


def sample_rectified(room, side, frame):
    record = room.screen[side][frame]
    return centered_crop(room.rgb(frame), np.asarray(record['crop_h']), tuple(record['crop_size']))


def project_photo(room, side, source, target):
    records = room.screen[side]
    dims = tuple(records[target]['crop_size'])
    src_h, dst_h = (np.asarray(records[i]['crop_h']) for i in (source,target))
    pixels = room.quad(side,target)
    x, y, w, h = cv2.boundingRect(pixels.astype(np.float32))
    shift = np.array([[1.,0.,-x+2],[0.,1.,-y+2],[0.,0.,1.]])
    projection = shift @ np.linalg.inv(dst_h) @ src_h
    native = centered_crop(room.rgb(source),projection,(w+4,h+4))
    return centered_crop(native,dst_h @ np.linalg.inv(shift),dims)


def read_text(patch, side):
    gray = cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY)
    return transcript(gray,bright=side=='jar')


def layer(room, side, frames, cols=91, scale=.7, opacity=.9):
    world = room.quads[side].copy()
    middle = world.mean(axis=0)
    normal = np.linalg.svd(world-middle)[2][-1]
    pose = room.poses[frames[0]]
    if normal @ (-pose[:, :3].T @ pose[:, 3]-middle) < 0:
        normal *= -1
    plane = world - ((world-middle)@normal)[:,None]*normal + .004*normal
    n = ROWS//cols
    points, scales, quats = ordered_grid(plane,cols,n)
    needed = ROWS-len(points)
    u = (np.arange(needed)+.5)/max(1,needed)
    points = np.concatenate([points, (1-u[:,None])*plane[0] + u[:,None]*plane[1]])
    scales = np.concatenate([scales,np.tile(scales[0],(needed,1))])
    scales[:,:2] += np.log(scale/.7)
    quats = np.concatenate([quats,np.tile(quats[0],(needed,1))])
    rgb_values = []
    for frame in frames:
        p = room.k @ room.poses[frame] @ np.c_[points,np.ones(ROWS)].T
        xy = (p[:2]/p[2]).T - .5
        rgb_values.append(cv2.remap(room.rgb(frame),xy[:,:1].astype('f'),xy[:,1:].astype('f'),cv2.INTER_LINEAR)[:,0]/255.)
    return {'means':f32(points),'scales':f32(scales),'quats':f32(quats),
            'opacities':f32(np.full(ROWS,np.log(opacity/(1-opacity)))),
            'sh0':f32(((np.mean(rgb_values,axis=0)-.5)/.28209479177387814)[:,None]),
            'shN':f32(np.zeros((ROWS,0,3)))}


@torch.no_grad()
def raster(room, model, side, frame, background=None):
    (pose, k, _, _), size = room.photo_sample(side,frame)
    rgb, alpha, _ = render(model,pose,k,size)
    if background is not None:
        rgb += (1-alpha)*f32(background)
    origin = (room.native_t[:2,2]-k[:2,2]).cpu().numpy()
    h = np.eye(3)
    h[:2,2] = origin
    row = room.screen[side][frame]
    image = (rgb[0].clamp(0,1)*255).round().byte().cpu().numpy()
    return centered_crop(image,np.asarray(row['crop_h'])@h,tuple(row['crop_size']))


def replace(model, fitted, ids):
    return {key:value.index_copy(0,ids,fitted[key]) for key,value in model.items()}


@torch.no_grad()
def run():
    OUT.mkdir(exist_ok=True)
    room = counter.CounterRoom(OUT)
    rows = []
    for side,frames in DEV.items():
        counter.matrix.require(set(frames) <= set(room.fit), 'Counter probe is development-only')
        reference = {frame:sample_rectified(room,side,frame) for frame in frames}
        answer = room.screen[side][frames[0]]['answer']

        def record(frame, mode, patch, seed=0):
            observed = read_text(patch,side)
            path = OUT/f'{side}_{frame}_{seed}_{mode}.png'
            cv2.imwrite(str(path),cv2.cvtColor(patch,cv2.COLOR_RGB2BGR))
            rows.append({'side':side,'frame':frame,'seed':seed,'mode':mode,'exact':int(observed==answer),
                         'ocr':observed,'cer':cer(observed,answer),'sha256':sha(path)})

        for package in ('targeted','wide'):
            photos = counter.ROLES[side][package]
            for frame in frames:
                if package=='targeted':
                    record(frame,'reference',reference[frame])
                for photo in photos:
                    record(frame,f'photo{photo}',project_photo(room,side,photo,frame))
            for cols in (64,91,128):
                fitted = layer(room,side,photos,cols=cols)
                for frame in frames:
                    base = np.median(reference[frame],axis=(0,1))/255.
                    record(frame,f'{package}{cols}_isolated',raster(room,fitted,side,frame,base))
                for seed in counter.matrix.SEEDS:
                    root = counter.OUT/f'seed{seed}'
                    path = counter.matrix.check_file(root/'state.pt',read(root/'warm.json')['checkpoint_sha256'])
                    model = torch.load(path,map_location='cuda',weights_only=True)['params']
                    donors = (model['opacities'].sigmoid()*model['scales'].exp().amax(dim=1).square()).argsort()[:ROWS]
                    current = replace(model,fitted,donors)
                    for frame in frames:
                        record(frame,f'{package}{cols}_full',raster(room,current,side,frame),seed)
    csv_rows(OUT/'scores.csv',rows)
    summary = []
    for side,mode in dict.fromkeys((r['side'],r['mode']) for r in rows):
        values = [r for r in rows if r['side']==side and r['mode']==mode]
        summary.append({'side':side,'mode':mode,'n':len(values),'exact':sum(r['exact'] for r in values),
                        'cer':float(np.mean([r['cer'] for r in values]))})
    csv_rows(OUT/'summary.csv',summary)
    write(OUT/'verification.json',{'updates':0,'development':DEV,'holds_out':room.room,
          'source_protocol_sha256':sha(counter.OUT/'protocol.json'),'gaussians':counter.matrix.CAP,
          'sha256':{p.name:sha(p) for p in OUT.iterdir() if p.is_file() and p.name!='verification.json'}})


if __name__ == '__main__':
    cv2.setNumThreads(2)
    run()
