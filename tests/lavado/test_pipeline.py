"""Pruebas offline: no abren cámara/serial ni cargan YOLO."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from alpaca_inspection.lavado.config import DEFAULT_CONFIG, load_config, validate_config
from alpaca_inspection.lavado.report import DirtinessSession
from alpaca_inspection.lavado.pipeline import MotionCoverage, FajaPipeline, LavadoDetector
from alpaca_inspection.lavado.sources import SyntheticBelt, FileSource
from alpaca_inspection.lavado.tracker import FajaTracker
from alpaca_inspection.tiler_detector import tile_grid, TiledImpurityDetector


def detection(x=100,y=100,cls=0,score=.8):
    return dict(bbox_xyxy=(x,y,x+20,y+20),class_id=cls,score=score)


class TrackerTests(unittest.TestCase):
    def setUp(self):
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        self.tracker = FajaTracker(self.config)

    def test_low_detections_never_create_tracks(self):
        for _ in range(10):
            self.tracker.update([detection(score=.09)])
        self.assertEqual(self.tracker.summary()['particle'],0)
        self.assertEqual(len(self.tracker.tracks),0)

    def test_low_keeps_high_track_alive(self):
        self.tracker.update([detection()])
        for _ in range(4):
            summary = self.tracker.update([detection(score=.09)])
        self.assertEqual(summary['particle'],1)
        self.assertEqual(summary['tracks'][0]['id'],1)

    def test_large_motion_keeps_id_without_iou(self):
        for i in range(20):
            summary = self.tracker.update([detection(y=100+180*i)],motion=(0,180) if i else (0,0),dt=.2)
        self.assertEqual(summary['particle'],1)
        self.assertEqual(summary['tracks'][0]['id'],1)
        self.assertLess(abs(self.tracker.tracks[0].kf.state[3]),1.)

    def test_stopped_and_recovered_objects_are_not_counted_twice(self):
        for _ in range(20):
            self.tracker.update([detection()])
        for _ in range(12):
            self.tracker.update([])
        for _ in range(10):
            summary = self.tracker.update([detection()])
        self.assertEqual(summary['particle'],1)
        self.assertEqual(summary['tracks'][0]['id'],1)

    def test_majority_class_and_freeze_after_count(self):
        self.tracker.update([detection(cls=1)])
        self.tracker.update([detection(cls=0)])
        summary = self.tracker.update([detection(cls=0)])
        self.assertEqual((summary['particle'],summary['straw']),(1,0))
        for _ in range(10):
            summary = self.tracker.update([detection(cls=1)])
        self.assertEqual((summary['particle'],summary['straw']),(1,0))


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.config = copy.deepcopy(DEFAULT_CONFIG)

    def test_area_includes_initial_view_and_advancing_strip(self):
        session = DirtinessSession(self.config)
        session.update(1.,dict(particle=10,straw=0),(10,0),0.,(0,0),True,(1000,1000))
        for i in range(1,11):
            state=session.update(1.,dict(particle=10+i,straw=0),(10,0),.1,(0,100),True,(1000,1000),1.)
        self.assertAlmostEqual(state['area'],2.)
        self.assertAlmostEqual(state['doi'],10.)

    def test_slow_motion_is_accumulated_before_axis_lock(self):
        session=DirtinessSession(self.config)
        for _ in range(10):
            state=session.update(1.,dict(particle=0,straw=0),(0,0),.1,(0,1.),True,(1000,1000),1.)
        self.assertAlmostEqual(state['area'],1.010)

    def test_empty_does_not_dilute_and_final_without_fiber_is_not_green(self):
        session = DirtinessSession(self.config)
        for _ in range(4):
            state=session.update(0.,dict(particle=0,straw=0),(0,0),.5,(0,0),True,(1000,1000))
        self.assertEqual(state['area'],0.)
        self.assertEqual(session.finish()['verdict'],'SIN MUESTRA')
        self.assertEqual(state['empty_seconds'],2.)

    def test_invalid_motion_and_reverse_do_not_issue_apt_verdict(self):
        session = DirtinessSession(self.config)
        state=session.update(1.,dict(particle=0,straw=0),(0,0),.1,(0,0),False,(1000,1000))
        self.assertEqual(state['verdict'],'MEDICIÓN INCOMPLETA')
        session = DirtinessSession(self.config)
        session.update(1.,dict(particle=0,straw=0),(0,0),.1,(0,20),True,(1000,1000))
        state=session.update(1.,dict(particle=0,straw=0),(0,0),.1,(0,-20),True,(1000,1000))
        self.assertIn('REVERSA',state['verdict'])

    def test_report_utf8_idempotent_and_frozen(self):
        session = DirtinessSession(self.config,{'source':'PRUEBA SINTÉTICA'})
        session.update(.5,dict(particle=3,straw=2),(3,2),.1,(0,0),True,(1000,1000))
        with tempfile.TemporaryDirectory() as directory:
            path=session.write_report(directory)
            self.assertEqual(path,session.write_report(directory))
            text=path.read_text(encoding='utf-8')
            self.assertIn('PRUEBA SINTÉTICA',text)
            self.assertIn('Configuración de la evaluación',text)
            state=session.update(1.,dict(particle=99,straw=99),(99,99),1.,(0,100),True,(1000,1000))
            self.assertEqual(state['particle'],3)

    def test_new_packet_area_and_short_session_quality(self):
        session=DirtinessSession(self.config)
        state=session.update(.5,dict(particle=0,straw=0),(0,0),.1,(0,0),True,(1000,1000))
        self.assertEqual(state['verdict'],'MUESTRA INSUFICIENTE')
        session.update(0.,dict(particle=0,straw=0),(0,0),.1,(0,0),True,(1000,1000))
        state=session.update(.6,dict(particle=0,straw=0),(0,0),.1,(0,0),True,(1000,1000),new_segment=True)
        self.assertAlmostEqual(state['area'],1.1)
        self.assertEqual(state['segments'],2)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.config=copy.deepcopy(DEFAULT_CONFIG)
        self.config['camera'].update(width=640,height=640,backend='synthetic',fps=15)
        self.config['coverage']['mode']='fixed_threshold'

    def test_phase_correlation_recovers_native_displacement(self):
        source=SyntheticBelt(self.config)
        source.speed=300
        analysis=MotionCoverage(self.config)
        first=source.read()[0]
        analysis.observe(first)
        obs=analysis.observe(source.read()[0])
        self.assertTrue(obs['valid_motion'])
        self.assertAlmostEqual(obs['motion'][1],20,delta=2)

    def test_stopped_synthetic_end_to_end(self):
        source=SyntheticBelt(self.config)
        source.speed=0
        pipeline=FajaPipeline(self.config)
        pipeline.reset(counting=True)
        for _ in range(25):
            frame,stamp,dets=source.read()
            canvas,state=pipeline.process(frame,stamp,detections=dets)
            if source.index==8:
                previous=state['total'],state['area']
        self.assertEqual(state['total'],previous[0])
        self.assertAlmostEqual(state['area'],previous[1],places=3)
        self.assertLessEqual(canvas.shape[1],1280)
        pipeline.reset(counting=True)
        self.assertEqual(pipeline.tracker.summary()['particle'],0)
        self.assertEqual(pipeline.session.frames,0)

    def test_empty_with_otsu(self):
        self.config['coverage']['mode']='otsu'
        obs=MotionCoverage(self.config).observe(np.full((640,640,3),30,np.uint8))
        self.assertEqual(obs['coverage'],0.)

    def test_empty_to_fiber_does_not_generate_false_motion_failure(self):
        analysis=MotionCoverage(self.config)
        analysis.observe(np.full((640,640,3),30,np.uint8))
        source=SyntheticBelt(self.config)
        self.assertTrue(analysis.observe(source.read()[0])['valid_motion'])

    def test_static_photo_does_not_start_tracking_session(self):
        source=SyntheticBelt(self.config)
        frame,stamp,dets=source.read()
        pipeline=FajaPipeline(self.config)
        _,state=pipeline.process(frame,stamp,detections=dets,static=True)
        self.assertTrue(state['static'])
        self.assertIsNone(pipeline.session)
        self.assertFalse(pipeline.tracker.tracks)

    def test_image_sequence_natural_order_and_timestamps(self):
        with tempfile.TemporaryDirectory() as folder:
            for name,value in [('frame10.png',10),('frame2.png',2),('frame1.png',1)]:
                cv2.imwrite(str(Path(folder)/name),np.full((640,640,3),value,np.uint8))
            source=FileSource(folder,fps=5)
            for index,value in enumerate((1,2,10)):
                frame,stamp,_=source.read()
                self.assertEqual(int(frame[0,0,0]),value)
                self.assertEqual(stamp,index/5)
            self.assertIsNone(source.read())

    def test_geometry_and_invalid_config(self):
        self.assertEqual(len(tile_grid(2048,2448)),20)
        self.config['camera']['roi']=[0,0,320,640]
        with self.assertRaises(ValueError):
            validate_config(self.config)

    def test_defaults_creation(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'config.json'
            self.assertEqual(load_config(path),DEFAULT_CONFIG)
            self.assertTrue(path.is_file())


class DetectorContractTests(unittest.TestCase):
    def test_low_scores_preserved_only_when_requested(self):
        detector=TiledImpurityDetector.__new__(TiledImpurityDetector)
        detector.warmup_batches=0
        detector.tile_batch_size=4
        inferred=[]
        detector._predict=lambda tiles,conf,iou: inferred.append(conf) or [None]*len(tiles)
        detector._merge=lambda *args: [detection(score=.09),detection(cls=1,score=.14),detection(cls=1,score=.20)]
        frame=np.zeros((640,640,3),np.uint8)
        low,_=detector.predict_frame(frame,conf_particle=.10,conf_straw=.15,base_conf=.08,retain_low=True)
        high,_=detector.predict_frame(frame,conf_particle=.10,conf_straw=.15)
        self.assertEqual(inferred,[.08,.10])
        self.assertEqual(len(low),3)
        self.assertEqual(len(high),1)

    def test_fixed_batch_padding_does_not_duplicate_results(self):
        detector=TiledImpurityDetector.__new__(TiledImpurityDetector)
        detector.engine_batch_size=4
        detector.precision={'half':False}
        detector.device='cpu'
        seen=[]
        detector.model=SimpleNamespace(predict=lambda tiles,**kwargs: seen.append(len(tiles)) or list(range(len(tiles))))
        output=detector._predict([np.zeros((640,640,3),np.uint8)]*2,.08,.45)
        self.assertEqual(seen,[4])
        self.assertEqual(output,[0,1])

    def test_incompatible_engine_falls_back_to_pt(self):
        config=copy.deepcopy(DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'best.pt'
            path.touch()
            path.with_suffix('.engine').touch()
            config['detection']['weights']=str(path)
            loaded=[]
            def factory(weights,**kwargs):
                loaded.append(weights.suffix)
                if weights.suffix=='.engine':
                    raise RuntimeError('engine de otra GPU')
                return SimpleNamespace(device='cpu',predict_frame=lambda *args,**kwargs:([],{'tiles':[(0,0)]}))
            with patch('alpaca_inspection.lavado.pipeline.TiledImpurityDetector',factory):
                with self.assertWarns(UserWarning):
                    detector=LavadoDetector(config)
                    detector.predict(np.zeros((640,640,3),np.uint8))
            self.assertEqual(loaded,['.engine','.pt'])
            self.assertIn('PyTorch',detector.description)


if __name__=='__main__':
    unittest.main()
