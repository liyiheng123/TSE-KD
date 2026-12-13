#!/usr/bin/env python3
"""Image-only cloudy candidate selection; no forecast-error selection."""
import csv,json
from pathlib import Path
import cv2
import h5py
import numpy as np
from PIL import Image,ImageDraw

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]


def main():
    cfg=json.loads((ROOT/'paper_experiments/single_horizon_transfer_h120/protocol.json').read_text())
    split=cfg['splits']['test'];raw=np.asarray(split['indices']);st=np.asarray(split['timestamps']);dates=np.asarray(st,dtype='datetime64[D]')
    rng=np.random.default_rng(20261117);positions=[]
    for day in np.unique(dates):
        candidates=np.flatnonzero(dates==day)
        positions.extend(rng.choice(candidates,min(7,len(candidates)),replace=False).tolist())
    positions=sorted(positions);cache=HERE/'candidate_images';cache.mkdir(exist_ok=True)
    yy,xx=np.mgrid[:256,:256];circle=(xx-127.5)**2+(yy-127.5)**2<103**2
    rows=[]
    with h5py.File(cfg['dataset'],'r',locking=False) as h:
        for k,pos in enumerate(positions):
            index=int(raw[pos]);rgb=h['test/image_log'][index,0][...,::-1].copy();v=rgb.astype(float)/255
            gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(float)/255
            # Sun/glare exclusion only for weather selection, never for CAM.
            glare=(np.min(v,axis=-1)>.91)&circle
            glare=cv2.dilate(glare.astype(np.uint8),np.ones((17,17),np.uint8)).astype(bool)
            mask=circle&~glare
            ratio=v[...,0]/np.maximum(v[...,2],.02)
            clouds=(ratio>.82)&(gray>.30)&mask
            blue=(ratio<.76)&(v[...,2]>.20)&mask
            cloud_fraction=float(clouds.sum()/max(1,mask.sum()));blue_fraction=float(blue.sum()/max(1,mask.sum()))
            blur=cv2.GaussianBlur(gray.astype(np.float32),(0,0),2)
            contrast=float(np.std((gray-blur)[mask]))
            edge=cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3)**2+cv2.Sobel(gray,cv2.CV_64F,0,1,ksize=3)**2
            texture=float(np.sqrt(edge[mask]).mean())
            # Both clouds and blue sky, with visible cloud structure. No use
            # of prediction/target errors, CAMs or the future image sequence.
            passed=.12<cloud_fraction<.85 and blue_fraction>.10 and .005<contrast<.095 and texture>.035
            score=float(2*min(cloud_fraction,.65)+2*min(blue_fraction,.4)+min(texture,.20)+min(contrast*5,.25))
            row=dict(h5_index=index,test_position=int(pos),origin_timestamp=str(st[pos]),cloud_proxy_fraction=cloud_fraction,
                blue_proxy_fraction=blue_fraction,highpass_std=contrast,texture=texture,candidate_pass=bool(passed),cloud_score=score)
            rows.append(row)
            if passed:Image.fromarray(rgb).save(cache/f'{index:05d}.jpg',quality=97)
            if (k+1)%300==0:print('SELECTION scanned',k+1,'/',len(positions),flush=True)
    ranked=sorted([r for r in rows if r['candidate_pass']],key=lambda r:r['cloud_score'],reverse=True)
    # Select diverse dates and separate nearby origins before any model CAM.
    shortlist=[];perday={};taken={}
    for row in ranked:
        stamp=np.datetime64(row['origin_timestamp']);day=row['origin_timestamp'][:10]
        if perday.get(day,0)>=2:continue
        if any(abs((stamp-t).astype('timedelta64[m]').astype(int))<60 for t in taken.get(day,[])):continue
        shortlist.append(row);perday[day]=perday.get(day,0)+1;taken.setdefault(day,[]).append(stamp)
        if len(shortlist)>=160:break
    assert len(shortlist)>=100,f'Only {len(shortlist)} cloudy candidates'
    for i,row in enumerate(shortlist):row['candidate_rank']=i+1
    (HERE/'cloudy_candidates.json').write_text(json.dumps(dict(all_scanned=rows,shortlist=shortlist,seed=20261117),indent=2)+'\n')
    for page in range((len(shortlist)+24)//25):
        tile=256;canvas=Image.new('RGB',(5*tile,5*(tile+30)),'white');draw=ImageDraw.Draw(canvas)
        for j,row in enumerate(shortlist[page*25:(page+1)*25]):
            x=j%5*tile;y=j//5*(tile+30);canvas.paste(Image.open(cache/f"{row['h5_index']:05d}.jpg"),(x,y))
            draw.text((x+3,y+257),f"#{row['candidate_rank']} ID{row['h5_index']} {row['origin_timestamp'][5:16]}",fill='black')
        canvas.save(HERE/f'candidate_page_{page+1:02d}.jpg',quality=95)
    print(json.dumps(dict(scanned=len(rows),passed=len(ranked),shortlist=len(shortlist),dates=len(perday)),indent=2),flush=True)


if __name__=='__main__':main()
