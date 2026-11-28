import open_clip

cache = "/home/cccp/23d0385/vlmrm/clip_cache"   # same path as cache_dir in your YAML

models = [
    ("RN50",         "openai"),               # CLIP (OpenAI)
    ("ViT-L-14",     "laion2b_s32b_b82k"),    # OpenCLIP      
    ("ViT-H-14",     "laion2b_s32b_b79k"),    # OpenCLIP     
    ("ViT-bigG-14",  "laion2b_s39b_b160k"),   # OpenCLIP      
]

for name, tag in models:
    print(f"Downloading {name} / {tag} ...")
    open_clip.create_model(name, pretrained=tag, cache_dir=cache)
    print(f"Done: {name}/{tag}")

for m in ['RN50','ViT-L-14','ViT-H-14','ViT-bigG-14']:
    print(m, open_clip.list_pretrained_tags_by_model(m))


#unset HF_HUB_OFFLINE
#/home/cccp/23d0385/vlmrm/.venv/bin/python /home/cccp/23d0385/vlmrm/download_model.py
