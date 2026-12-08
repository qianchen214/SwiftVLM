from pathlib import Path

import yaml

from llava.model.language_model.swiftvlm_kvcache import SwiftVLMConfig

DEFAULT_SETTINGS = str(Path(__file__).resolve().parents[2] / "configs" / "paper_settings.yaml")


def build_swiftvlm_config(args):
    overrides = {k: getattr(args, k) for k in ("r1", "r2", "r3", "r4", "layers")}
    if args.method == "vanilla":
        given = [k for k, v in overrides.items() if v is not None]
        if args.budget is not None:
            given.append("budget")
        if given:
            raise ValueError(f"--{', --'.join(given)} require --method swiftvlm")
        return None, None

    with open(Path(args.settings).expanduser(), "r", encoding="utf-8") as f:
        settings = yaml.safe_load(f)["swiftvlm"]
    budget = args.budget if args.budget is not None else settings["default_budget"]
    if budget not in settings["budgets"]:
        raise ValueError(f"unknown --budget {budget}; available: {', '.join(settings['budgets'])}")
    values = {**settings["budgets"][budget], "layers": settings["layers"]}
    values.update({k: v for k, v in overrides.items() if v is not None})
    return SwiftVLMConfig(**values), budget
