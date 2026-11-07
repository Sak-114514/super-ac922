"""Use the existing native latent handoff with an explicit per-worker receipt."""
import importlib.util
import os
from pathlib import Path
import sys

SOURCE=Path('/home/debian/research/h3-fleet-20261102/larry-native/post/dynamic_handoff.py')

def main():
    receipt=Path(os.environ['H3_POST_ASSET_RECEIPT']).resolve(strict=True)
    spec=importlib.util.spec_from_file_location('native_profile_handoff',SOURCE)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    original=module.require_asset_receipt
    module.ASSET_RECEIPT=receipt
    module.require_asset_receipt=lambda profile:original(profile,receipt)
    return module.main()

if __name__=='__main__':raise SystemExit(main())
