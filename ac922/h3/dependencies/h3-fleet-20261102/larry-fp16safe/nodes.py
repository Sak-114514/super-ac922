"""Comfy node map for the private Larry FP16-safe V100 path."""
from . import fp16safe_native
from . import MiniMaxH3LarryFP16Safe

NODE_CLASS_MAPPINGS = {"MiniMaxH3LarryFP16Safe": MiniMaxH3LarryFP16Safe}
NODE_DISPLAY_NAME_MAPPINGS = {"MiniMaxH3LarryFP16Safe": "MiniMax H3 Larry FP16 Safe"}
