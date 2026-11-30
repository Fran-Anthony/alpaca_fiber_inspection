"""Ciclo Qt offline: finalizar, resetear y parar sin periféricos."""
import copy
from pathlib import Path
import tempfile
import time
import unittest

from PyQt5.QtCore import QCoreApplication

from alpaca_inspection.lavado.config import DEFAULT_CONFIG
from alpaca_inspection.lavado.worker import FajaWorker


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app=QCoreApplication.instance() or QCoreApplication([])

    def wait_for(self,predicate,timeout=5):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(.005)
        self.fail('Timeout esperando al worker offline')

    def test_session_finalization_reset_and_stop(self):
        with tempfile.TemporaryDirectory() as folder:
            config=copy.deepcopy(DEFAULT_CONFIG)
            config['camera'].update(backend='synthetic',width=640,height=640,fps=50)
            config['coverage']['mode']='fixed_threshold'
            config['report']['output_dir']=folder
            worker=FajaWorker(config,start_counting=True)
            notices=[]
            worker.notice.connect(lambda kind,data:notices.append((kind,data)))
            worker.start()
            try:
                self.wait_for(lambda:worker.latest is not None and worker.latest[1].get('total',0)>0)
                worker.command('speed',0)
                worker.command('finish')
                self.wait_for(lambda:any(kind=='report' for kind,_ in notices))
                report=next(data for kind,data in notices if kind=='report')
                self.assertTrue(Path(report['path']).is_file())
                frozen=report['state']['total']
                self.wait_for(lambda:worker.latest is not None and not worker.latest[1]['counting'])
                self.assertEqual(worker.latest[1]['total'],frozen)
                worker.command('reset',False)
                self.wait_for(lambda:any(kind=='reset' for kind,_ in notices))
                worker.command('start')
                self.wait_for(lambda:any(kind=='started' for kind,_ in notices))
            finally:
                worker.request_stop()
                self.wait_for(lambda:not worker.isRunning())
                worker.wait(1000)
            self.assertFalse(any(kind=='error' for kind,_ in notices),notices)


if __name__=='__main__':
    unittest.main()
