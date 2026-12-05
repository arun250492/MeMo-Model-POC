"""Talk to Smaran-0.5B, the tuned MeMo memory model, on your own machine.

    python try_smaran.py "Who manages the plant that builds the Kestrel-7?"
    python try_smaran.py --memo "Who founded the company that supplies the Heron-2's sensor?"
    python try_smaran.py            # interactive

Without --memo the memory model answers on its own. With --memo, a frozen executive
(Qwen2.5-1.5B-Instruct by default, see config.json) runs MeMo's 3-stage protocol and
queries Smaran-0.5B, printing every sub-question and memory reply.

Uses the adapter in model/smaran-0.5b-memo (committed by the GitHub Actions run), or
outputs/memory_adapter if you trained it yourself.
"""
import argparse
import shutil
import sys
from pathlib import Path

from memo.common import OUT, ROOT, load_config, setup_torch

CANDIDATES = [ROOT / "model" / "smaran-0.5b-memo", OUT / "memory_adapter"]


def find_adapter():
    for p in CANDIDATES:
        if (p / "adapter_model.safetensors").exists():
            return p
    sys.exit("No trained adapter found. Pull the latest repo (model/smaran-0.5b-memo) or run: python run_all.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="?")
    ap.add_argument("--memo", action="store_true", help="answer through the frozen executive + MeMo protocol")
    ap.add_argument("--executive", help="override config.json, e.g. same or ollama:qwen2.5:7b")
    ap.add_argument("--smoke", action="store_true", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = load_config({"executive": a.executive, "smoke": a.smoke})
    setup_torch(cfg)

    adapter = find_adapter()
    target = OUT / "smaran_adapter"
    if adapter != target:                       # Memory() loads adapters from outputs/<name>
        target.mkdir(parents=True, exist_ok=True)
        for f in adapter.iterdir():
            if f.is_file():
                shutil.copy2(f, target / f.name)
    if not (target / "train_stats.json").exists():
        (target / "train_stats.json").write_text('{"mode": "lora"}', encoding="utf-8")

    from memo.pipeline import Executive, Memory, memo
    print(f"Loading Smaran-0.5B (Qwen2.5-0.5B-Instruct + adapter from {adapter.relative_to(ROOT)}) ...")
    mem = Memory(cfg, "smaran_adapter")
    ex = Executive(cfg, mem) if a.memo else None

    def answer(q):
        if not a.memo:
            print("Smaran:", mem.ask(q))
            return
        ans, trace = memo(ex, mem, q, cfg)
        for sq, sa in trace["notes"]:
            print(f"  memory <- {sq}\n  memory -> {sa}")
        print("Answer:", ans)

    if a.question:
        answer(a.question)
        return
    print("Ask about Zephyra Labs (empty line to quit).")
    while True:
        q = input("> ").strip()
        if not q:
            break
        answer(q)


if __name__ == "__main__":
    main()
