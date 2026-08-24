
"""Load a saved BalMorph model + tokenizer + label mappings and run inference on Balochi words."""
import json, torch
from transformers import AutoTokenizer, AutoModel
from .model import BalMorphModel

def load_balmorph(model_dir):
    with open(f"{model_dir}/label_mappings.json", encoding="utf-8") as f:
        mappings = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    backbone = AutoModel.from_pretrained(model_dir)
    attr_counts = {a: len(mappings["ATTR2ID"][a]) for a in mappings["ATTRS_PRESENT"]}
    model = BalMorphModel(backbone, backbone.config.hidden_size, len(mappings["LEMMA2ID"]), attr_counts)
    state = torch.load(f"{model_dir}/pytorch_model.bin", map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer, mappings
