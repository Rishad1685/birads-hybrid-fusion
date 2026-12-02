"""
birads_model.py - CPU inference for the hybrid BI-RADS model (seed 42).

Same preprocessing and architecture as test_eval.py (validated against the
training runs). Two views of one breast (CC + MLO) -> 5 BI-RADS probabilities
from three models: token-M1 (paper's MedSigLIP framework + our changes +
DINOv2-guided token), b0 (DINOv2 alone) and the HYBRID (their average).

Precision: float32 by default (exact; on 2 CPU threads ~13 s per case). bfloat16 halves
weight memory but was ~3x slower on CPU in our check (42 s per case).
"""
import copy, io, os, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import timm
from PIL import Image

MODEL_ID = "google/medsiglip-448"
DINO_NAME = "vit_small_patch14_dinov2.lvd142m"
MED_HW, DINO_HW = (588, 364), (742, 448)          # (height, width), as trained
CLASSES = ["BI-RADS 1", "BI-RADS 2", "BI-RADS 3", "BI-RADS 4", "BI-RADS 5"]
WEIGHT_FILES = ["m1_final.pt", "m3s2_final.pt", "b0_final.pt", "stage1_prompts_vindr5.pt"]

# ------------------------------------------------------------------ images
def decode_image(data: bytes, filename: str = "") -> np.ndarray:
    """PNG/JPG (8 or 16 bit) or DICOM bytes -> 2-D array (original dtype)."""
    if filename.lower().endswith((".dcm", ".dicom")) or data[128:132] == b"DICM":
        import pydicom
        from pydicom.pixel_data_handlers.util import apply_voi_lut
        ds = pydicom.dcmread(io.BytesIO(data))
        img = apply_voi_lut(ds.pixel_array, ds).astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            img = img.max() - img
        img = (img - img.min()) / max(img.max() - img.min(), 1) * 255
        return img.astype(np.uint8)
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not read the image file.")
    return img

def to_uint8(img):
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY if img.shape[2] == 4 else cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        img = img.astype(np.float32)
        img = ((img - img.min()) / max(img.max() - img.min(), 1) * 255).astype(np.uint8)
    return img

def crop_breast(img, min_pixel=10, pad=10):
    _, bw = cv2.threshold(img, min_pixel, 255, cv2.THRESH_BINARY)
    cs, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return img
    x, y, w, h = cv2.boundingRect(max(cs, key=cv2.contourArea))
    x, y = max(0, x - pad), max(0, y - pad)
    w, h = min(img.shape[1] - x, w + 2 * pad), min(img.shape[0] - y, h + 2 * pad)
    return img[y:y + h, x:x + w]

def preprocess(img, laterality):
    """-> (MedSigLIP view uint8 588x364, DINOv2 view uint8 742x448)."""
    raw = to_uint8(img)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    d = np.array(Image.fromarray(clahe.apply(raw)).resize((DINO_HW[1], DINO_HW[0]), Image.BILINEAR))
    m = np.ascontiguousarray(raw[:, ::-1]) if laterality == "R" else raw
    m = clahe.apply(crop_breast(m))
    m = cv2.resize(m, (MED_HW[1], MED_HW[0]), interpolation=cv2.INTER_AREA)
    return m, d

def med_tensor(u8, dtype):
    x = torch.from_numpy(u8).float().div(255).sub(0.5).div(0.5)
    return x[None, None].repeat(1, 3, 1, 1).to(dtype)

def dino_tensor(u8):
    x = torch.from_numpy(u8).float().div(255)[None, None].repeat(1, 3, 1, 1)
    m = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    s = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - m) / s

# ------------------------------------------------------------------ model parts
def call_layer(layer, h):
    out = layer(h, None)
    return out[0] if isinstance(out, (tuple, list)) else out

class FusionBlock(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.attn = nn.MultiheadAttention(E, 4, dropout=0.1, batch_first=True)
        self.ln_cc, self.ln_mlo = nn.LayerNorm(E), nn.LayerNorm(E)
    def forward(self, cc, mlo):
        c, m = self.ln_cc(cc), self.ln_mlo(mlo)
        a_cc, _ = self.attn(c, m, m); a_mlo, _ = self.attn(m, c, c)
        return torch.cat([a_cc.mean(1, keepdim=True), cc], 1), torch.cat([a_mlo.mean(1, keepdim=True), mlo], 1)

class GuidedToken(nn.Module):
    def __init__(self, E, Ed):
        super().__init__()
        self.q_proj = nn.Linear(Ed, E)
        self.ln_q, self.ln_kv = nn.LayerNorm(E), nn.LayerNorm(E)
        self.attn = nn.MultiheadAttention(E, 4, dropout=0.1, batch_first=True)
    def forward(self, h, dtok):
        a, _ = self.attn(self.ln_q(self.q_proj(dtok)), self.ln_kv(h), h)
        return torch.cat([a.mean(1, keepdim=True), h], 1)

class TokenM1(nn.Module):
    """Paper's frozen-MedSigLIP framework (prompts, fusion tokens at 23/26) + M1 + DINOv2-guided token."""
    def __init__(self, vm, shallow, deep):
        super().__init__()
        self.vm, D = vm, vm.config.hidden_size
        self.D = D
        gh, gw = MED_HW[0] // 14, MED_HW[1] // 14
        pos = vm.embeddings.position_embedding.weight.detach().float()
        n = int(round(pos.shape[0] ** 0.5))
        pos = F.interpolate(pos.reshape(1, n, n, D).permute(0, 3, 1, 2), size=(gh, gw),
                            mode="bicubic", align_corners=False).permute(0, 2, 3, 1).reshape(1, gh * gw, D)
        self.register_buffer("pos", pos.clone())
        self.register_buffer("shallow", shallow.reshape(1, 1, D).clone())
        self.register_buffer("deep", deep.clone())
        self.fusion = nn.ModuleList([FusionBlock(D) for _ in (23, 26)])
        self.head = copy.deepcopy(vm.head)
        self.classifier = nn.Linear(2 * D, 5)
        self.xtoken = GuidedToken(D, 384)
    def run(self, h, a, b, prompts):
        for i in range(a, b):
            if prompts and i < self.deep.shape[0]:
                h = torch.cat([self.deep[i].expand(h.shape[0], 1, self.D).to(h.dtype), h[:, 1:]], 1)
            h = call_layer(self.vm.encoder.layers[i], h)
        return h
    def forward(self, cc, mlo, dtok):
        vm, D = self.vm, self.D
        x = vm.embeddings.patch_embedding(torch.cat([cc, mlo]))
        h = x.flatten(2).transpose(1, 2) + self.pos.to(x.dtype)
        h = torch.cat([self.shallow.expand(2, 1, D).to(h.dtype), h], 1)
        h = self.run(h, 0, 24, True)
        hc, hm = self.fusion[0](h[:1], h[1:])
        hc, hm = self.xtoken(hc, dtok[:1]), self.xtoken(hm, dtok[1:])
        hc, hm = self.run(hc, 24, 27, False), self.run(hm, 24, 27, False)
        hc, hm = self.fusion[1](hc, hm)
        zc = F.normalize(self.head(vm.post_layernorm(hc)), dim=-1)
        zm = F.normalize(self.head(vm.post_layernorm(hm)), dim=-1)
        return self.classifier(torch.cat([zc, zm], -1))

class B0(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(DINO_NAME, pretrained=False, num_classes=0, img_size=DINO_HW)
        d = self.backbone.num_features
        self.mlp = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, 384), nn.GELU(), nn.Dropout(0.2),
                                 nn.Linear(384, 256), nn.GELU(), nn.Dropout(0.2))
        self.head = nn.Linear(256, 5)
    def forward(self, cc, mlo):
        f = self.backbone.forward_features(torch.cat([cc, mlo]))
        return self.head(self.mlp(torch.cat([f[:1, 0], f[1:, 0]], -1))), f[:, self.backbone.num_prefix_tokens:]

# ------------------------------------------------------------------ the predictor
class HybridBIRADS:
    """weights_dir: folder holding WEIGHT_FILES; or weights_repo: a Hugging Face model repo id."""
    def __init__(self, weights_dir=None, weights_repo=None, hf_token=None, dtype="fp32", threads=None):
        if threads: torch.set_num_threads(threads)
        self.dtype = torch.bfloat16 if dtype == "bf16" else torch.float32
        path = lambda f: (os.path.join(weights_dir, f) if weights_dir else
                          __import__("huggingface_hub").hf_hub_download(weights_repo, f, token=hf_token))
        files = {f: path(f) for f in WEIGHT_FILES}
        hf_token = hf_token.strip() if hf_token else hf_token
        from transformers import SiglipVisionModel
        try:
            m = SiglipVisionModel.from_pretrained(MODEL_ID, token=hf_token, dtype=self.dtype)
        except TypeError:
            m = SiglipVisionModel.from_pretrained(MODEL_ID, token=hf_token, torch_dtype=self.dtype)
        vm = next(x for x in m.modules() if all(hasattr(x, a) for a in ("embeddings", "encoder", "post_layernorm", "head")))
        vm.eval()
        for p in vm.parameters(): p.requires_grad = False
        D = vm.config.hidden_size
        ck = torch.load(files["stage1_prompts_vindr5.pt"], map_location="cpu", weights_only=False)
        deep = torch.stack([p.float().reshape(1, D) for p in ck["deep_prompts"]])
        self.tok = TokenM1(vm, ck["shallow_prompt"].float(), deep)
        for f in ("m1_final.pt", "m3s2_final.pt"):           # M1 parts, then token + classifier
            sd = torch.load(files[f], map_location="cpu", weights_only=False)
            sd = {("head." + k[8:] if k.startswith("vm.head.") else k): v for k, v in sd.items()}
            _, unexpected = self.tok.load_state_dict(sd, strict=False)
            assert not unexpected, (f, unexpected)
        self.tok = self.tok.to(self.dtype).eval()
        self.b0 = B0()
        sd = torch.load(files["b0_final.pt"], map_location="cpu", weights_only=False)["model"]
        self.b0.load_state_dict({k: v for k, v in sd.items() if not k.startswith("dens_head")})
        self.b0.eval()

    @torch.inference_mode()
    def predict(self, cc_img, mlo_img, laterality):
        assert laterality in ("L", "R")
        t0 = time.time()
        (cm, cd), (mm, md) = preprocess(cc_img, laterality), preprocess(mlo_img, laterality)
        lb, dtok = self.b0(dino_tensor(cd), dino_tensor(md))
        lt = self.tok(med_tensor(cm, self.dtype), med_tensor(mm, self.dtype), dtok.to(self.dtype))
        p_b0 = torch.softmax(lb.float(), 1)[0].numpy()
        p_tok = torch.softmax(lt.float(), 1)[0].numpy()
        p = (p_b0 + p_tok) / 2
        return dict(probs=p, pred=int(p.argmax()), confidence=float(p.max()),
                    probs_token_m1=p_tok, probs_b0=p_b0, seconds=time.time() - t0,
                    previews=dict(cc_med=cm, mlo_med=mm, cc_dino=cd, mlo_dino=md))
