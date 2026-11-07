"""Usable DDR on the two physical memory nodes, including clean file cache.

Unlike the historical inactive-file-only estimate, hot clean model-file cache
is reclaimable too. Dirty/writeback and shared-memory pages remain excluded.
This does not change the8GiB floor or count virtual/other memory nodes.
"""
import re
from pathlib import Path


def node_values(node):
    fields={}
    for line in Path('/sys/devices/system/node/node%d/meminfo'%node).read_text().splitlines():
        m=re.match(r'Node\s+\d+\s+(\S+):\s+(\d+)\s+kB',line)
        if m:fields[m.group(1)]=int(m.group(2))
    for key in ('MemTotal','MemFree','Active(file)','Inactive(file)','Shmem'):
        if key not in fields:raise RuntimeError('missing physical memory field '+key)
    return fields


def available_kib(fields):
    dirty=fields.get('FileDirty',fields.get('Dirty',0))+fields.get('Writeback',0)
    clean_file=max(0,fields['Active(file)']+fields['Inactive(file)']-dirty)
    return max(0,fields['MemFree']+clean_file-fields['Shmem'])


def available_mib():
    return sum(available_kib(node_values(n)) for n in (0,8))/1024


if __name__=='__main__':
    print('node0+8 bound = %.0f MiB (free+clean file cache; dirty/shared excluded)'%available_mib())
