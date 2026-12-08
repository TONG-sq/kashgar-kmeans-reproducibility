"""Pixel-level validation of five-color palettes against 60 source images.

Required files:
  Kashgar_RGB_Dataset.xlsx
  KASHGAR-COLOR-2.zip
  Y_filename_mapping.csv

Run:
  python phase2_color_validation_512.py --images-zip KASHGAR-COLOR-2.zip

The script resizes each image proportionally (maximum side 512 px) using
Pillow LANCZOS, evaluates every pixel in the resized image, converts sRGB
values to CIELAB (D65/2-degree observer), and calculates nearest-palette
CIEDE2000 distances with kL=kC=kH=1.
"""
from pathlib import Path
import argparse, zipfile, os, re, json
import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2lab, deltaE_ciede2000

parser = argparse.ArgumentParser()
parser.add_argument('--rgb-xlsx', default='Kashgar_RGB_Dataset.xlsx')
parser.add_argument('--images-zip', default='KASHGAR-COLOR-2.zip')
parser.add_argument('--y-mapping', default='Y_filename_mapping.csv')
parser.add_argument('--outdir', default='phase2_validation_results')
args = parser.parse_args()
OUT = Path(args.outdir); OUT.mkdir(parents=True, exist_ok=True)
D = pd.read_excel(args.rgb_xlsx)
D.columns = [str(c).strip() for c in D.columns]
required = {'图片编号','类别名称','色号序号','R','G','B'}
if not required.issubset(D.columns):
    raise ValueError(f'Missing columns: {sorted(required-set(D.columns))}')
if len(D) != 300 or D['图片编号'].nunique() != 60:
    raise ValueError('Expected 300 RGB records from 60 images.')
if not (D.groupby('图片编号').size() == 5).all():
    raise ValueError('Each image must contain exactly five color records.')
if not (D.groupby('图片编号')['色号序号'].nunique() == 5).all():
    raise ValueError('Each image must contain five unique swatch indices.')
if not (D.groupby('图片编号')['类别名称'].nunique() == 1).all():
    raise ValueError('Each image ID must belong to exactly one category.')
category_image_counts = D.groupby('类别名称')['图片编号'].nunique()
if len(category_image_counts) != 5 or not (category_image_counts == 12).all():
    raise ValueError('Expected 12 images in each of five categories.')

ymap_df = pd.read_csv(args.y_mapping)
y_map = dict(zip(ymap_df['Excel_ID'].astype(str), ymap_df['matched_archive_file'].astype(str)))

with zipfile.ZipFile(args.images_zip) as z:
    names = [n for n in z.namelist() if n.lower().endswith(('.jpg','.jpeg','.png'))]
    def find_path(imgid):
        prefix, num = imgid[0], int(imgid[1:])
        folder = {'M':'M001-M012','X':'X001-X012','S':'S001-S012','L':'L001-L012','Y':'Y001-Y012'}[prefix]
        candidates = [n for n in names if f'/{folder}/' in n]
        if prefix == 'Y':
            target = os.path.basename(y_map.get(imgid, ''))
            return next((n for n in candidates if os.path.basename(n) == target), None)
        if prefix in ('M','X'):
            return next((n for n in candidates if re.match(rf'{imgid}(?:-|\.)', os.path.basename(n)) and '裁剪' not in os.path.basename(n)), None)
        return next((n for n in candidates if (m:=re.match(r'(\d+)',os.path.basename(n))) and int(m.group(1))==num), None)

    rows=[]
    for imgid,g in D.groupby('图片编号', sort=True):
        imgid=str(imgid); path=find_path(imgid)
        if path is None:
            raise FileNotFoundError(f'No image found for {imgid}')
        with Image.open(z.open(path)) as im0:
            original_size=im0.size
            im=im0.convert('RGB')
            im.thumbnail((512,512), Image.Resampling.LANCZOS)
            pix=np.asarray(im,dtype=np.uint8).reshape(-1,3)
        cols=g.sort_values('色号序号')[['R','G','B']].to_numpy(dtype=np.uint8)
        pix_lab=rgb2lab(pix.reshape(-1,1,3)/255.0).reshape(-1,3)
        col_lab=rgb2lab(cols.reshape(-1,1,3)/255.0).reshape(-1,3)
        de=np.stack([deltaE_ciede2000(pix_lab, np.broadcast_to(col_lab[i],pix_lab.shape)) for i in range(5)],axis=1)
        nearest=de.min(axis=1)
        rows.append({
            '图片编号':imgid,'类别名称':g['类别名称'].iloc[0],'archive_path':path,
            'original_width':original_size[0],'original_height':original_size[1],
            'evaluated_pixels':len(pix),'mean_nearest_DeltaE00':float(nearest.mean()),
            'median_nearest_DeltaE00':float(np.median(nearest)),
            'coverage_DeltaE00_le_10':float(np.mean(nearest<=10)),
            'coverage_DeltaE00_le_20':float(np.mean(nearest<=20)),
            'coverage_DeltaE00_le_30':float(np.mean(nearest<=30))})

res=pd.DataFrame(rows)
res.to_csv(OUT/'per_image_validation.csv',index=False,encoding='utf-8-sig')
summary=res.groupby('类别名称').agg(
    n_images=('图片编号','count'),
    mean_DeltaE=('mean_nearest_DeltaE00','mean'),
    mean_coverage_10=('coverage_DeltaE00_le_10','mean'),
    mean_coverage_20=('coverage_DeltaE00_le_20','mean'),
    mean_coverage_30=('coverage_DeltaE00_le_30','mean')).reset_index()
summary.to_csv(OUT/'category_summary.csv',index=False,encoding='utf-8-sig')
print('Images validated:',len(res))
print('Overall mean nearest ΔE00:',res['mean_nearest_DeltaE00'].mean())
print('Overall coverage ≤10/20/30:',*[res[c].mean() for c in ['coverage_DeltaE00_le_10','coverage_DeltaE00_le_20','coverage_DeltaE00_le_30']])
print(summary.to_string(index=False))
