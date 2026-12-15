"""等待本次测试正常结束，再复核、生成报告和归档；失败即停止。"""
import argparse
import json
import logging
from pathlib import Path
import sys
import time

import psutil

HERE=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test-pid',type=int,required=True)
    args=parser.parse_args()
    out=HERE/'outputs';temporary=HERE/'tmp';temporary.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(temporary/'completion_controller.log',encoding='utf-8'),logging.StreamHandler(sys.stdout)])
    protocol=json.loads((out/'test/test_protocol.json').read_text(encoding='utf-8'))
    expected_key=protocol['run_key']
    process=psutil.Process(args.test_pid)
    command=process.cmdline()
    if not any('run_experiment.py' in part for part in command) or 'test' not in command:
        raise ValueError('指定PID不是当前实验测试进程')
    started=process.create_time()
    logging.info('Waiting for own test process pid=%s run_key=%s',args.test_pid,expected_key)
    while psutil.pid_exists(args.test_pid):
        try:
            if psutil.Process(args.test_pid).create_time()!=started:
                break
        except psutil.NoSuchProcess:
            break
        time.sleep(5)
    summary_path=out/'test/summary.json'
    if not summary_path.exists():
        raise RuntimeError('测试进程结束但没有完整汇总；保留断点，停止后续归档')
    summary=json.loads(summary_path.read_text(encoding='utf-8'))
    if summary.get('run_key')!=expected_key:
        raise RuntimeError('测试汇总来自另一运行，停止归档')
    logging.info('Full test ended; starting independent raster recheck and report')
    from finish_results import main as finish
    finish(['--out',str(out)])
    logging.info('Full raster recheck and report succeeded; validating and packaging')
    from package_results import main as package
    package(['--project',str(HERE)])
    # 日志位于tmp，避免打包后再写入导致交付清单中的文件哈希发生变化。
    logging.info('Complete: verified archive and SHA256 generated')


if __name__=='__main__':
    main()
