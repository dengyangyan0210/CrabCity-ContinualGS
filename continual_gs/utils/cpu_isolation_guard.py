#!/usr/bin/env python3
"""Require this host's existing global CPU10/11 isolation; never change CPU state."""
from __future__ import annotations

import json
import os
from pathlib import Path


def require_isolated(root=Path('/sys/devices/system/cpu')):
    state = {name: (root/name).read_text().strip() for name in ('present', 'online')}
    state['states'] = {str(cpu): (root/f'cpu{cpu}/online').read_text().strip()
                       for cpu in (10, 11)}
    if (state['present'] != '0-31' or state['online'] != '0-9,12-31'
            or state['states'] != {'10': '0', '11': '0'}):
        raise RuntimeError('CPU10/11 isolation is absent or differs from the verified host: '
                           + json.dumps(state) + '. No CPU state was changed.')
    state['process_affinity'] = sorted(os.sched_getaffinity(0))
    state['boot_id'] = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    return state


def main():
    try:
        state = require_isolated()
    except (OSError, RuntimeError) as error:
        helper = Path(__file__).with_name('offline_cpu10_11.sh')
        raise SystemExit(str(error) + '\nTraining/preparation blocked before CUDA or data loading. '
                         + '\nRestore isolation using the existing helper: sudo bash ' + str(helper))
    print(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
