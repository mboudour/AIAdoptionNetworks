"""Variant dictionary shared by the sentence harvester (06) and the use classifier (07).
A variant matches at a left word boundary and may be followed by letters, digits, '+' or '-' (ResNet-50, GPT-4o, LSTMs)."""
import re
FAM = {"LSTM": ["LSTM", "long short-term memory"], "GPT": ["ChatGPT", "GPT-3", "GPT-3.5", "GPT-4"], "XGBoost": ["XGBoost"],
       "ResNet": ["ResNet"], "U-Net": ["U-Net"], "AlphaFold": ["AlphaFold", "AlphaFold2"], "VGG": ["VGG16", "VGG19", "VGGNet"],
       "ViT": ["vision transformer"]}
FAMS = list(FAM)
PAT = {f: re.compile(r"(?<![A-Za-z0-9])(" + "|".join(re.escape(t) for t in ts) + r")", re.I) for f, ts in FAM.items()}
# the same variants as a token for use inside larger patterns
TOKEN = {f: r"(?<![A-Za-z0-9])(?:" + "|".join(re.escape(t) for t in sorted(ts, key=len, reverse=True)) + r")[A-Za-z0-9+\-]*" for f, ts in FAM.items()}
