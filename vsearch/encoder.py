"""Image and text encoders. Only the tower that is needed gets loaded."""
import os
import warnings

# We only use PyTorch. Without this, transformers imports any TensorFlow or Flax it can see,
# which is slow and crashes if that install is broken.
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
# Checkpoints that only ship a .bin file otherwise trigger an online conversion that can hang.
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"

import cv2
import numpy as np
import torch

# name -> (Hugging Face repo, pinned commit, input size, family)
MODELS = {
    "clip-b32-laion": ("laion/CLIP-ViT-B-32-laion2B-s34B-b79K", "1a25a446712ba5ee05982a381eed697ef9b435cf", 224, "clip"),
    "clip-b16-openai": ("openai/clip-vit-base-patch16", "57c216476eefef5ab752ec549e440a49ae4ae5f3", 224, "clip"),
    "siglip-b16": ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed", 224, "siglip"),
    "siglip2-b16": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2", 224, "siglip"),
}
_NORM = {
    "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
    "siglip": ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
}


def pick_device(name="auto"):
    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


class Encoder:
    def __init__(self, model, tower, device="auto", precision="float32"):
        import transformers as tf

        self.repo, self.revision, self.size, self.family = MODELS[model]
        self.device = pick_device(device)
        cls = {
            ("clip", "image"): tf.CLIPVisionModelWithProjection,
            ("clip", "text"): tf.CLIPTextModelWithProjection,
            ("siglip", "image"): tf.SiglipVisionModel,
            ("siglip", "text"): tf.SiglipTextModel,
        }[self.family, tower]
        self.net = cls.from_pretrained(self.repo, revision=self.revision).eval().to(self.device)
        self.precision = precision if self.device == "cpu" else "float32"
        if self.device == "cpu":
            torch.set_num_threads(os.cpu_count() or 4)  # ~20% faster than physical cores only
        if self.precision == "mixed":
            self._quantize()
        if tower == "text":
            self.tokenizer = tf.AutoTokenizer.from_pretrained(self.repo, revision=self.revision)
        mean, std = _NORM[self.family]
        self.mean = np.array(mean, np.float32)
        self.std = np.array(std, np.float32)

    def _quantize(self):
        """int8 for most linear layers. Each MLP's output layer (fc2) stays float32.

        Dynamic int8 takes its scale from the whole batch, so a crop's vector depends on what
        it is batched with. With fc2 in int8, vectors drifted to 0.91 cosine from float32,
        enough to reorder answers that differ by 0.01. Without it they stay near 0.97.
        """
        from torch.ao import quantization as aq

        layers = {n: aq.per_channel_dynamic_qconfig for n, m in self.net.named_modules()
                  if type(m) is torch.nn.Linear and ".head." not in n and not n.endswith("fc2")}
        with warnings.catch_warnings():  # deprecated API; torch is pinned in requirements.txt
            warnings.simplefilter("ignore")
            self.net = aq.quantize_dynamic(self.net, layers, dtype=torch.qint8)

    def prepare(self, bgr):
        """Resize to a square without cropping: CLIP's default centre crop would discard
        44% of a 16:9 frame, including anything near the left and right edges."""
        img = cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return ((img - self.mean) / self.std).transpose(2, 0, 1)

    @torch.inference_mode()
    def images(self, prepared):
        x = torch.from_numpy(np.stack(prepared)).to(self.device)
        return self._unit(self.net(pixel_values=x))

    @torch.inference_mode()
    def texts(self, texts):
        if self.family == "siglip":  # trained on lower-case text padded to 64 tokens
            tok = self.tokenizer([t.lower() for t in texts], padding="max_length", max_length=64,
                                 truncation=True, return_tensors="pt")
            return self._unit(self.net(input_ids=tok["input_ids"].to(self.device)))
        tok = self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt").to(self.device)
        return self._unit(self.net(**tok))

    def _unit(self, out):
        e = out.pooler_output if self.family == "siglip" else (
            out.image_embeds if hasattr(out, "image_embeds") else out.text_embeds)
        return torch.nn.functional.normalize(e.float(), dim=-1).cpu().numpy()
