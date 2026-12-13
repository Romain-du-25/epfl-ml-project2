import json
TEAM = "Group 178"
p = "submission/data_card.json"
d = json.load(open(p))
d["team"] = TEAM
use = {
 "finemath": "Pretraining (weight 0.6 of the pretraining mixture), 5 shards, sampled in proportion to the weight and repeated over several epochs.",
 "codeparrot": "Pretraining (weight 0.4 of the pretraining mixture), 4 shards, sampled in proportion to the weight and repeated over several epochs.",
 "gsm8k": "SFT, train split only (weight 4 in the SFT mixture).",
 "mbpp": "SFT, train split only (weight 8 in the SFT mixture).",
 "tinygsm": "SFT, first 200,000 documents (weight 1 in the SFT mixture).",
 "metamathqa": "SFT, GSM8K-derived MetaMathQA subset (weight 4 in the SFT mixture, four passes).",
}
for s in d["sources"]:
    s["how_used"] = use[s["name"]]
d["notes"] = ("Pretraining mixture: 0.6 FineMath / 0.4 CodeParrot, no FineWeb in the final model "
 "(ablations at d8 to d14 showed FineWeb-heavy mixtures scored lower on the validation set). "
 "Model d12 (110M params), 6720 steps of 512 sequences of 1024 tokens (about 32 tokens per parameter), "
 "so the pretraining data is seen several times. SFT mixture gsm8k:4, mbpp:8, tinygsm:1, metamathqa:4, "
 "fresh optimizer state, 522 steps. No extra filtering or dedup of our own: the only data selection is the "
 "catalog build and the mandatory decontamination of the standard pipeline. "
 "The tokenizer is the course tokenizer, trained on FineWeb only. "
 "No pretrained weights and no validation data were used for training. C_data = 0.")
json.dump(d, open(p, "w"), indent=2)
print("ok")
