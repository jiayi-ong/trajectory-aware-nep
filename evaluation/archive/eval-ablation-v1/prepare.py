"""Build uploadable Colab copies without editing the shared pipeline templates."""
from pathlib import Path
import nbformat
from nep_eval.config import InferenceConfig, apply_overrides, load_config

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/ablation'
BASE = 'evaluation/configs/inference/synth-qwen2.5-coder-1.5b-cap3.yaml'
REV = 'a48373ba6e885c01f0d5f87a37e9112854fa818a'
MODELS = {
    'qwen': ('Qwen/Qwen2.5-Coder-1.5B', 'df3ce67c0e24480f20468b6ef2894622d69eb73b'),
    'mistral': ('mistralai/Mistral-7B-v0.3', 'caa1feb0e54d415e2df31207e5f4e273e33509b1'),
    'deepseek': ('deepseek-ai/deepseek-coder-6.7b-base', 'ce2207a8bfef3ee92bd7dd4cc31c52cfa0046912'),
}


def build(template, settings):
    nb = nbformat.read(ROOT / f'evaluation/notebooks/{template}.ipynb', as_version=4)
    cell = next(c for c in nb.cells if c.cell_type == 'code')
    cell.source += f'\n# Ablation settings supersede template defaults above.\nBRANCH = "{REV}"\n' + settings
    for c in nb.cells:
        if c.cell_type == 'code':
            compile(c.source, template, 'exec')
            if '.[hf,quant]' in c.source:
                c.source = c.source.replace('".[hf,quant]"', '".[hf,quant]", "accelerate"')
    nbformat.validate(nb)
    nbformat.write(nb, OUT / f'{template}.ipynb')


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    conditions = {}
    for name, (model, sha) in MODELS.items():
        overrides = dict(condition_id=f'ablation-{name}-cap3-q4', batch_size=1,
                         model=dict(model_id=model, tokenizer_id=model, revision=sha,
                                    tokenizer_revision=sha, precision='float16', quantization='4bit'))
        apply_overrides(load_config(ROOT / BASE, InferenceConfig), overrides)
        conditions[name] = overrides

    common = """assert IN_COLAB, 'Use Google Colab'
MODEL = "qwen"  # qwen, mistral or deepseek
DATASET_ROOT = DRIVE_ROOT / "datasets/CHANGE_ME/version"
assert "CHANGE_ME" not in str(DATASET_ROOT), "Set the shared dataset folder above"
RUN_ID = f"ablation_{MODEL}_cap3_q4"
"""
    build('inference', common + f'CONFIG_PATH = REPO / "{BASE}"\n'
          f'CONDITIONS = {conditions!r}\nOVERRIDES = CONDITIONS[MODEL]\nOPERATOR = "ablation"')
    build('scoring_v1', common + 'DATASET_PATH = DATASET_ROOT / "trajectories.jsonl"')
    build('analysis_v1', """SELECT = None
SELECT_IDS = [(f"ablation_{m}_cap3_q4", "CHANGE_ME") for m in ("qwen", "mistral", "deepseek")]
assert all(s != "CHANGE_ME" for _, s in SELECT_IDS), "Enter scoring IDs from the three runs"
BASELINE = False
NOVEL = ["stable_f1_k3"]""")
