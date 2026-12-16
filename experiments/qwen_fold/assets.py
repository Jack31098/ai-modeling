"""Offline-only Qwen3 base asset verification. No remote model code."""
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
DIR=Path(__file__).parent
REV="da87bfb608c14b7cf20ba1ce41287e8de496c0cd"
REPO="Qwen/Qwen3-0.6B-Base"
SHA="cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"
SIZE=1192135096
TOK={"tokenizer.json":"443909a61d429dff23010e5bddd28ff530edda00",
     "tokenizer_config.json":"6a3829ee9491f36113e64df37573be81df0366f5"}
LOCAL=ROOT/"models"/"Qwen3-0.6B-Base"/REV
DEPS=ROOT/"models/cola2/deps"
if DEPS.is_dir():
    sys.path.insert(0,str(DEPS))
os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
from experiments.hnet_rocm.bootstrap import RUNTIME   # process-local Windows DLL preload only
import torch
import transformers
from transformers import Qwen2TokenizerFast,Qwen3Config,Qwen3ForCausalLM,DynamicCache

def git_id(path):
    b=path.read_bytes()
    return hashlib.sha1(f"blob {len(b)}\0".encode()+b).hexdigest()


def locations():
    yield LOCAL
    yield LOCAL.parent
    yield Path.home()/".cache/huggingface/hub/models--Qwen--Qwen3-0.6B-Base/snapshots"/REV


def tokenizer():
    # Verified byte-identical tokenizer files also exist in a different local
    # model's asset cache. Never read its weights or its special-token overrides.
    for home in (*locations(),ROOT/"models/cola2/hf-db876b905cf7"):
        if all((home/k).is_file() and git_id(home/k)==v for k,v in TOK.items()):
            with tempfile.TemporaryDirectory() as tmp:
                for k in TOK:
                    shutil.copyfile(home/k,Path(tmp)/k)
                tok=Qwen2TokenizerFast.from_pretrained(tmp,local_files_only=True)
            assert tok.eos_token_id==151643 and tok.is_fast
            return tok
    raise FileNotFoundError("Pinned tokenizer.json and tokenizer_config.json are required")


def weight_file():
    for root in locations():
        path=root/"model.safetensors"
        if path.is_file():
            assert path.stat().st_size==SIZE
            with path.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest()==SHA
            return path
    raise FileNotFoundError(f"Missing {REPO}@{REV} model.safetensors ({SIZE} bytes, SHA256 {SHA})")


def config():
    c=Qwen3Config(vocab_size=151936,hidden_size=1024,intermediate_size=3072,
        num_hidden_layers=28,num_attention_heads=16,num_key_value_heads=8,
        head_dim=128,attention_bias=False,attention_dropout=0.,hidden_act="silu",
        max_position_embeddings=32768,rms_norm_eps=1e-6,initializer_range=.02,
        use_sliding_window=False,sliding_window=None,max_window_layers=28,
        rope_theta=1_000_000.,rope_scaling=None,tie_word_embeddings=True,
        bos_token_id=151643,eos_token_id=151643,use_cache=True)
    c._attn_implementation="eager"
    return c


def network(path,*,structure_only):
    if transformers.__version__!="4.57.6":
        raise RuntimeError("Use the tested Transformers 4.57.6 cache API")
    if structure_only:
        assert path is None
        torch.manual_seed(120615)
        model=Qwen3ForCausalLM(config())
    else:
        if path is None:
            raise FileNotFoundError("Trained checkpoint required")
        model=Qwen3ForCausalLM.from_pretrained(path.parent,config=config(),
             local_files_only=True,use_safetensors=True,dtype=torch.float32,attn_implementation="eager")
    assert sum(p.numel() for p in model.parameters())==596049920
    assert model.lm_head.weight is model.model.embed_tokens.weight
    return model.eval().requires_grad_(False).to("cuda")
