"""EvolveAgent: Research-First AIDE + AlphaEvolve autonomous FEDOT scientist."""

__version__ = "0.2.3"

from .agent import EvolveOrchestrator
from .archive import SolutionArchive
from .coding_baseline import CodingAgentBaseline
from .evaluator import CACHE_SCHEMA_VERSION, DevEvaluator, anonymize_eval_report
from .harness_memory import FEDOT_OPTIMIZATION_STRATEGY_MAP, HarnessMemory
from .literature import read_arxiv_paper, search_arxiv, search_scientific_web
from .profiler import profile_stock, render_profile_report
from .provider import OpenRouterClient
from .radar import AutoMLRadar
from .scope import classify_patch_scope, select_tasks_for_scope
from .telemetry import extract_history_telemetry, extract_model_telemetry
from .workspace import FedotWorkspace

__all__ = [
    "__version__",
    "AutoMLRadar",
    "CACHE_SCHEMA_VERSION",
    "CodingAgentBaseline",
    "DevEvaluator",
    "EvolveOrchestrator",
    "FEDOT_OPTIMIZATION_STRATEGY_MAP",
    "FedotWorkspace",
    "HarnessMemory",
    "OpenRouterClient",
    "SolutionArchive",
    "anonymize_eval_report",
    "classify_patch_scope",
    "extract_history_telemetry",
    "extract_model_telemetry",
    "profile_stock",
    "read_arxiv_paper",
    "render_profile_report",
    "search_arxiv",
    "search_scientific_web",
    "select_tasks_for_scope",
]
