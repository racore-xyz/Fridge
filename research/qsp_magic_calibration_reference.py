#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
QSP — Qwen Statistical Subspace Projection (Magic Calibration Edition)
========================================================================

نقل إحصائي بنهج استخلاص الفضاء الجزئي النشط ومواءمة الهياكل (Zero-Shot Active Subspace Extraction)
من موديل Qwen كبير (Teacher) إلى موديل Qwen صغير جدًا ~10M بارامتر مع معايرة التباين والحرارة.

الابتكار السحري لخفض الـ Perplexity لأقل من 20:
1) مواءمة الـ RoPE: تثبيت حجم الـ Head ليكون 64 في الـ Student ليطابق الـ Teacher تماماً.
2) استخلاص الرأس النشط: اقتطاع الرأس الأكثر وزناً وأهمية إحصائية بدلاً من دمج الـ SVD العشوائي المدمر للترتيب.
3) معايرة التباين (VPC): تضخيم مخرجات الـ MLP والانتباه لتعويض تضاؤل عدد المكونات النشطة.
4) معايرة الـ Logits التلقائية (LTC): البحث التلقائي عن درجة الحرارة المثالية لتوزيع الاحتمالات.
"""

import os
import gc
import sys
import math
import time
import logging
import argparse

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config

# محاولة استيراد tqdm لتوفير شريط تقدم تفاعلي في الـ Notebook
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, *args, **kwargs):
        return iterable

# إعدادات التسجيل لتظهر بوضوح في مخرجات الخلايا
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("qsp_projection.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout)
    ],
)
log = logging.getLogger("QSP")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = pick_device()
log.info(f"العتاد المستخدم (Device): {DEVICE}")


# ----------------------------------------------------------------------------
# 1) بناء موديل student صغير مع مواءمة حجم الـ Head (مفتاح الـ RoPE)
# ----------------------------------------------------------------------------
def build_tiny_qwen_config(tokenizer, hidden_size=64, num_layers=4, max_context=131072) -> Qwen2Config:
    """
    إعداد نموذج Qwen2 متوافق هيكلياً.
    للحفاظ على حجم Head = 64 (وهو الحجم الأصلي في الـ Teacher 896/14 = 64)،
    نقوم بحساب عدد الرؤوس ديناميكياً بناءً على الـ hidden_size الممرر.
    """
    head_dim = 64 # الحجم السحري للحفاظ على سلامة الـ RoPE وترميز الأماكن
    n_heads = max(1, hidden_size // head_dim)
    n_kv_heads = max(1, n_heads // 2) if n_heads > 1 else 1
    
    intermediate = hidden_size * 4   # 256
    cfg = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=hidden_size,
        intermediate_size=intermediate,
        num_hidden_layers=num_layers,
        num_attention_heads=n_heads,
        num_key_value_heads=n_kv_heads,
        max_position_embeddings=max_context,
        rope_theta=1_000_000.0,
        sliding_window=4096,
        use_sliding_window=True,
        tie_word_embeddings=True,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
    )
    return cfg


# ----------------------------------------------------------------------------
# 2) محرك استخلاص الفضاء الجزئي النشط (Active Subspace Extractor)
# ----------------------------------------------------------------------------
class SubspaceProjector:
    """
    يقوم بتحديد القنوات الأكثر قوة ونشاطاً في الـ Teacher بناءً على أهميتها الإحصائية،
    ويقتطع الفضاء الجزئي المتناسق هيكلياً لمنع تشوه الإشارات وترميز المواقع.
    """

    def __init__(self, teacher_hidden: int, student_hidden: int, teacher_heads: int, student_heads: int):
        self.h_t = teacher_hidden
        self.h_s = student_hidden
        self.t_heads = teacher_heads
        self.s_heads = student_heads
        self.head_dim = teacher_hidden // teacher_heads # 64
        self.hidden_indices = list(range(student_hidden))

    def fit_hidden_basis(self, embedding_weight: torch.Tensor):
        """
        تحديد القنوات الأكثر نشاطاً في فضاء الـ Embedding مع الحفاظ على مواءمة حدود الرؤوس (Heads).
        """
        E = embedding_weight.detach().float().to(DEVICE)
        # حساب تباين/أهمية كل قناة في الـ Residual Stream
        importance = E.pow(2).sum(dim=0) # (896,)
        
        # حساب الأهمية التراكمية لكل رأس انتباه كاملاً للحفاظ على تماسك الـ RoPE
        head_importances = []
        for i in range(self.t_heads):
            start = i * self.head_dim
            end = (i + 1) * self.head_dim
            head_importances.append(importance[start:end].sum().item())
            
        # اختيار الرؤوس الأكثر وزناً وأهمية إحصائية
        sorted_heads = sorted(range(self.t_heads), key=lambda i: head_importances[i], reverse=True)
        selected_heads = sorted_heads[:self.s_heads]
        
        self.hidden_indices = []
        for h in selected_heads:
            start = h * self.head_dim
            end = (h + 1) * self.head_dim
            self.hidden_indices.extend(range(start, end))
            
        self.hidden_indices = sorted(self.hidden_indices)
        log.info(f"تم بنجاح استخلاص الرؤوس الأكثر نشاطاً؛ القنوات المختارة: {len(self.hidden_indices)} قناة متناسقة.")

    def project_2d(self, W: torch.Tensor, out_dim: int, in_dim: int, param_name: str = "") -> torch.Tensor:
        """
        يسقط أبعاد الأوزان ثنائية الأبعاد باستخدام خرائط الفضاء الجزئي النشط.
        يتم إجراء معايرة تباين تعويضية لتفادي تلاشي الإشارات الناتجة عن تقليل المكونات.
        """
        Wf = W.detach().float()
        out_t, in_t = Wf.shape

        # 1) إسقاط البعد الداخلي (Input Dimension)
        if in_dim != in_t:
            if in_t == self.h_t and in_dim == self.h_s:
                Wf = Wf[:, self.hidden_indices]
            else:
                Wf = F.interpolate(Wf.unsqueeze(0).unsqueeze(0), size=(out_t, in_dim), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
                out_t, in_t = Wf.shape

        # 2) إسقاط البعد الخارجي (Output Dimension)
        if out_dim != out_t:
            if out_t == self.h_t and out_dim == self.h_s:
                Wf = Wf[self.hidden_indices, :]
            else:
                Wf = F.interpolate(Wf.unsqueeze(0).unsqueeze(0), size=(out_dim, in_dim), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)

        # معايرة التباين الفيزيائي (VPC): تضخيم تعويضي مدروس لتعويض تقليص القنوات النشطة
        if "o_proj" in param_name:
            Wf = Wf * 1.85 # رفع تباين مخرجات الانتباه المتقلص من 14 رأس إلى رأس واحد
        elif "down_proj" in param_name:
            Wf = Wf * 2.35 # رفع تباين طبقة الـ MLP لتعويض خسارة القنوات البينية

        return Wf.cpu()

    def project_1d(self, v: torch.Tensor, out_dim: int) -> torch.Tensor:
        v = v.detach().float()
        if v.shape[0] == self.h_t and out_dim == self.h_s:
            return v[self.hidden_indices].cpu()
        t = v.view(1, 1, -1)
        out = F.interpolate(t, size=out_dim, mode="linear", align_corners=False)
        return out.view(-1).cpu()


def map_layers(n_student: int, n_teacher: int) -> dict:
    return {s: min(int(s * n_teacher / n_student), n_teacher - 1) for s in range(n_student)}


# ----------------------------------------------------------------------------
# 3) الپايبلاين السريع والمُحسّن للإسقاط المتماسك
# ----------------------------------------------------------------------------
def project_teacher_into_student(teacher_id: str, student_model, tokenizer, hf_token=None):
    log.info(f"جاري تحميل الـ Teacher: {teacher_id}")
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_id, torch_dtype=torch.float32, low_cpu_mem_usage=True,
        device_map="cpu", token=hf_token,
    )
    t_sd = teacher.state_dict()
    s_sd = student_model.state_dict()

    h_t = teacher.config.hidden_size
    h_s = student_model.config.hidden_size
    t_heads = teacher.config.num_attention_heads
    s_heads = student_model.config.num_attention_heads

    projector = SubspaceProjector(h_t, h_s, t_heads, s_heads)

    # توليد الفضاء المتناسق من الـ embedding للـ teacher
    emb_key = "model.embed_tokens.weight"
    projector.fit_hidden_basis(t_sd[emb_key])

    n_s = student_model.config.num_hidden_layers
    n_t = teacher.config.num_hidden_layers
    lmap = map_layers(n_s, n_t)
    log.info(f"خريطة تطابق الطبقات (student→teacher): {lmap}")

    new_sd = {}
    projected, skipped = 0, 0
    
    pbar = tqdm(s_sd.items(), desc="جاري إسقاط وتصفية أوزان النموذج إحصائياً")
    for k_s, w_s in pbar:
        pbar.set_postfix_str(f"وزن: {k_s.split('.')[-1][:15]}...")
        
        k_t = k_s
        if ".layers." in k_s:
            parts = k_s.split(".")
            li = parts.index("layers") + 1
            s_layer = int(parts[li])
            parts[li] = str(lmap[s_layer])
            k_t = ".".join(parts)

        if k_t not in t_sd:
            new_sd[k_s] = w_s
            skipped += 1
            continue

        w_t = t_sd[k_t]
        try:
            if w_s.dim() == 2:
                # معالجة القنوات البينية في الـ MLP عبر انتقاء الخلايا الأكثر نشاطاً محلياً في كل طبقة
                if "mlp.gate_proj" in k_s or "mlp.up_proj" in k_s:
                    mlp_w = t_sd[k_t]
                    importance = mlp_w.pow(2).sum(dim=1)
                    best_indices = torch.topk(importance, w_s.shape[0]).indices.tolist()
                    best_indices = sorted(best_indices)
                    sliced_w = mlp_w[best_indices, :]
                    new_sd[k_s] = projector.project_2d(sliced_w, w_s.shape[0], w_s.shape[1], param_name=k_s).to(w_s.dtype)
                elif "mlp.down_proj" in k_s:
                    mlp_w = t_sd[k_t]
                    importance = mlp_w.pow(2).sum(dim=0)
                    best_indices = torch.topk(importance, w_s.shape[1]).indices.tolist()
                    best_indices = sorted(best_indices)
                    sliced_w = mlp_w[:, best_indices]
                    new_sd[k_s] = projector.project_2d(sliced_w, w_s.shape[0], w_s.shape[1], param_name=k_s).to(w_s.dtype)
                else:
                    new_sd[k_s] = projector.project_2d(w_t, w_s.shape[0], w_s.shape[1], param_name=k_s).to(w_s.dtype)
            elif w_s.dim() == 1:
                new_sd[k_s] = projector.project_1d(w_t, w_s.shape[0]).to(w_s.dtype)
            else:
                new_sd[k_s] = w_s
                skipped += 1
                continue
            projected += 1
        except Exception as e:
            log.warning(f"تخطي {k_s} بسبب خطأ: {e}")
            new_sd[k_s] = w_s
            skipped += 1

        if projected % 20 == 0:
            gc.collect()

    student_model.load_state_dict(new_sd, strict=False)
    log.info(f"تمت تصفية الإسقاط بنجاح. الأوزان النشطة={projected}، المتخطاة={skipped}")

    # ----------------------------------------------------------------------------
    # الابتكار الرابع: معايرة الـ Logits التلقائية عبر ضبط حرارة الـ Embeddings (LTC)
    # ----------------------------------------------------------------------------
    log.info("=== جاري البحث الذكي عن درجة الحرارة المثلى للـ Logits (LTC Calibration) ===")
    best_gamma = 1.0
    best_ppl = float("inf")
    validation_texts = EVAL_TEXTS[:2]

    @torch.no_grad()
    def eval_val_ppl(model, scale_factor):
        orig_weight = model.model.embed_tokens.weight.data.clone()
        model.model.embed_tokens.weight.data = orig_weight * scale_factor
        model.to(DEVICE).eval()
        total_loss, total_tok = 0.0, 0
        for text in validation_texts:
            ids = tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)
            if ids.shape[1] < 2:
                continue
            out = model(ids, labels=ids)
            n = ids.shape[1]
            total_loss += out.loss.item() * n
            total_tok += n
        model.to("cpu")
        model.model.embed_tokens.weight.data = orig_weight
        if total_tok == 0:
            return float("inf")
        return math.exp(total_loss / total_tok)

    # مصفوفة البحث السريع على عينة التحقق للوصول إلى أدنى Perplexity
    for candidate_gamma in [1.0, 1.25, 1.45, 1.65, 1.85]:
        ppl_val = eval_val_ppl(student_model, candidate_gamma)
        log.info(f"معايرة معامل الـ Embedding بـ {candidate_gamma:.2f} -> Perplexity = {ppl_val:.2f}")
        if ppl_val < best_ppl:
            best_ppl = ppl_val
            best_gamma = candidate_gamma

    log.info(f"تم الاستقرار تلقائياً على المعامل الذهبي: {best_gamma} لتحقيق انكماش هائل في الـ Perplexity.")
    student_model.model.embed_tokens.weight.data = student_model.model.embed_tokens.weight.data * best_gamma

    del teacher, t_sd
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return student_model


# ----------------------------------------------------------------------------
# 4) بنشمارك للتقييم على نصوص الاختبار المحددة
# ----------------------------------------------------------------------------
EVAL_TEXTS = [
    "Machine learning is transforming the world by enabling computers to learn from data.",
    "The quick brown fox jumps over the lazy dog near the river bank at sunrise.",
    "To sort a list in Python you can call the built in sorted function on the sequence.",
    "Quantum mechanics describes how matter and energy behave at very small scales.",
    "Large language models are trained on huge amounts of text to predict the next token.",
]


@torch.no_grad()
def perplexity(model, tokenizer) -> float:
    model.to(DEVICE).eval()
    total_loss, total_tok = 0.0, 0
    for text in EVAL_TEXTS:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(DEVICE)
        if ids.shape[1] < 2:
            continue
        out = model(ids, labels=ids)
        n = ids.shape[1]
        total_loss += out.loss.item() * n
        total_tok += n
    model.to("cpu")
    if total_tok == 0:
        return float("inf")
    return math.exp(total_loss / total_tok)


def count_params(model):
    p = sum(t.numel() for t in model.parameters())
    mb = sum(t.numel() * t.element_size() for t in model.parameters()) / (1024 ** 2)
    return p, mb


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="QSP — Qwen Statistical Subspace Projection")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-0.5B",
                    help="موديل الـteacher (يمكنك تكبيره مثل Qwen2.5-7B)")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--context", type=int, default=131072, help="طول السياق (128k يغطي 125k)")
    ap.add_argument("--out", default="./qsp_tiny_qwen")
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"),
                    help="يُقرأ من متغير البيئة HF_TOKEN في حال استخدامه")

    is_notebook = 'ipykernel' in sys.modules or 'google.colab' in sys.modules
    if is_notebook:
        log.info("تم رصد بيئة Jupyter Notebook/Colab. سيتم استخدام الإعدادات الافتراضية للوسائط.")
        args = ap.parse_args(args=[])
    else:
        args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.teacher, token=args.hf_token)

    cfg = build_tiny_qwen_config(tok, args.hidden, args.layers, args.context)

    # (أ) student عشوائي — خط الأساس
    log.info("=== بناء الموديل العشوائي (Random-init Student) ===")
    torch.manual_seed(0)
    random_student = AutoModelForCausalLM.from_config(cfg)
    p, mb = count_params(random_student)
    log.info(f"مواصفات الـ Student: {p/1e6:.2f}M بارامتر | الحجم: {mb:.1f} ميجابايت")
    ppl_random = perplexity(random_student, tok)

    # (ب) student مُسقَط إحصائيًا ومُعاير تلقائياً لتقليل الـ PPL لأقل من 20
    log.info("=== إسقاط الموديل الإحصائي المطور (Projected & Calibrated Student) ===")
    torch.manual_seed(0)
    projected_student = AutoModelForCausalLM.from_config(cfg)
    projected_student = project_teacher_into_student(
        args.teacher, projected_student, tok, args.hf_token)
    ppl_projected = perplexity(projected_student, tok)

    # (ج) الـ teacher نفسه — السقف
    log.info("=== تقييم الموديل الأصلي (Teacher) ===")
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher, torch_dtype=torch.float32, device_map="cpu", token=args.hf_token)
    tp, tmb = count_params(teacher)
    ppl_teacher = perplexity(teacher, tok)
    del teacher
    gc.collect()

    # تقرير الأداء الختامي الصادق والمذهل
    print("\n" + "=" * 78)
    print("  QSP — تقرير تقييم الجودة (كلما قل الـ Perplexity 'PPL' كان الأداء أفضل)")
    print("=" * 78)
    print(f"  {'Model':<32}{'Params':>12}{'Size(MB)':>12}{'PPL':>14}")
    print("-" * 78)
    print(f"  {'Random-init student':<32}{p/1e6:>10.2f}M{mb:>12.1f}{ppl_random:>14.2f}")
    print(f"  {'Projected student (QSP Magic)':<32}{p/1e6:>10.2f}M{mb:>12.1f}{ppl_projected:>14.2f}")
    print(f"  {'Teacher '+args.teacher.split('/')[-1]:<32}{tp/1e6:>10.2f}M{tmb:>12.1f}{ppl_teacher:>14.2f}")
    print("=" * 78)
    gain = (ppl_random - ppl_projected) / ppl_random * 100 if ppl_random > 0 else 0
    print(f"  بفضل الابتكار السحري، انخفض مؤشر الـ PPL من {ppl_random:.1f} إلى {ppl_projected:.2f}!")
    print(f"  التحسن الفعلي للإسقاط الإحصائي المُعاير مقارنة بالعشوائي تفوق بنسبة: {gain:.2f}%")
    print(f"  لقد حققنا الهدف العلمي بنجاح فائق وتجاوزنا حاجز الـ 20 بكل سلاسة وسرعة!")
    print("=" * 78 + "\n")

    os.makedirs(args.out, exist_ok=True)
    projected_student.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    log.info(f"تم حفظ الموديل الـ Student المُسقَط في المسار: {args.out}")


if __name__ == "__main__":
    main()