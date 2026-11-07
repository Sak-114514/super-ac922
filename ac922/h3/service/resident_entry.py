"""Run the accepted native engine with the fleet's live physical-DDR measure."""
import importlib.util
import os
from pathlib import Path
import sys
import time

RUNTIME=Path('/home/debian/research/h3-fleet-20261102')
DEFAULT_DAEMON=RUNTIME/'larry-native/candidate/resident_sampler_daemon.py'


def bind_live_ddr(base_module, available_mib_fn=None):
    sys.path.insert(0,str(RUNTIME/'control'))
    from ddr_available import available_mib,node_values
    measure=available_mib if available_mib_fn is None else available_mib_fn
    def snapshot():
        # Preserve the actual8GiB admission floor. No historical reclaim-proof
        # timestamp is rewritten or represented as a new experiment.
        return {'nodes':[0,8],'available_bound_mib':float(measure()),'floor_mib':8192,
            'mode':'free_plus_clean_active_inactive_file_cache',
            'meminfo_kib':[node_values(0),node_values(8)],'hbm_nodes_counted':False,
            'measurement_unix':time.time(),'measurement_source':'live sysfs DDR nodes0+8; dirty/shared excluded',
            'legacy_reclaim_proof_used':False}
    snapshot._h3_fleet_ddr_mode='free_plus_clean_active_inactive_file_cache'
    base_module._ddr_gate_snapshot=snapshot


def main():
    path=Path(os.environ.get('H3_RESIDENT_DAEMON', str(DEFAULT_DAEMON))).resolve(strict=True)
    spec=importlib.util.spec_from_file_location('h3_service_native_resident',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
    module._bind_private_fleet_ddr_accounting=bind_live_ddr
    return module.main()

if __name__=='__main__':raise SystemExit(main())
