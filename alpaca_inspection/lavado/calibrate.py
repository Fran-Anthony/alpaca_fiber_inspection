#!/usr/bin/env python3
"""Proponer umbrales a partir de fotografías. No reemplaza validación textil."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .config import DEFAULT_CONFIG_PATH, load_config, validate_config
from .pipeline import FajaPipeline
from ..infer_tiling import image_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images',type=Path)
    parser.add_argument('--config',type=Path,default=DEFAULT_CONFIG_PATH)
    parser.add_argument('--device')
    parser.add_argument('--weights')
    parser.add_argument('--write',action='store_true',help='Guardar propuestas como umbrales provisionales en el JSON.')
    args = parser.parse_args()
    config = load_config(args.config)
    if args.weights:
        config['detection']['weights'] = args.weights
    if args.device:
        config['detection']['device'] = args.device
    pipeline = FajaPipeline(config)
    _, paths = image_paths(args.images)
    samples = []
    for path in paths:
        frame = cv2.imdecode(np.fromfile(path,dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f'Imagen ilegible: {path}')
        _, state = pipeline.process(frame,0.,static=True)
        if state['coverage'] >= config['coverage']['min_coverage']:
            samples.append((state['doi'],state['d_straw']))
    if len(samples) < 4:
        raise ValueError('Se necesitan al menos cuatro fotos con fibra; usar un conjunto representativo mayor para calibrar.')
    percentiles = np.percentile(samples,[40,75],axis=0)
    t1,s1 = np.maximum(percentiles[0],.1)
    t2,s2 = np.maximum(percentiles[1],np.array([t1,s1])+.1)
    proposal = dict(T1_apta=float(t1),T2_reproceso=float(t2),S1_straw_obs=float(s1),S2_straw_reproceso=float(s2))
    print(json.dumps({'photos':len(samples),'proposal':proposal,
                      'note':'Propuesta estadística provisional; validar con especialista y videos anotados.'},indent=2,ensure_ascii=False))
    if args.write:
        config['scoring'].update(proposal)
        validate_config(config)
        # Reemplazo atómico junto al original para evitar un JSON parcialmente escrito.
        target = args.config.with_suffix(args.config.suffix+'.tmp')
        target.write_text(json.dumps(config,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
        target.replace(args.config)


if __name__ == '__main__':
    main()
