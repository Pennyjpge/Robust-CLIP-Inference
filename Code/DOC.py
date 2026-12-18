from __future__ import print_function

import argparse
import os
import json
import time
import random
import logging
from tqdm import tqdm
from copy import deepcopy as dcopy

import torch
from torch.cuda.amp import autocast

from replace import clip
from models.prompters import TokenPrompter, NullPrompter
from utils import *
from attacks import *
from func import clip_img_preprocessing, multiGPU_CLIP

def _str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ('1', 'true', 'yes', 'y', 't')


def parse_options():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluate', type=bool, default=True) # eval mode
    parser.add_argument('--batch_size', type=int, default=256, help='batch_size')
    parser.add_argument('--num_workers', type=int, default=32, help='num of workers to use')
    parser.add_argument('--cache', type=str, default='./cache')

    # test setting
    parser.add_argument('--test_set', default=[], type=str, nargs='*') # defaults to 17 datasets, if not specified
    parser.add_argument('--test_attack_type', type=str, default="pgd", choices=['pgd', 'CW', 'autoattack',])
    parser.add_argument('--test_eps', type=float, default=1,help='test attack budget')
    parser.add_argument('--test_numsteps', type=int, default=10)
    parser.add_argument('--test_stepsize', type=int, default=1)

    # data
    parser.add_argument('--root', type=str, default='./data', help='dataset path')
    parser.add_argument('--dataset', type=str, default='tinyImageNet', help='dataset used for AFT methods')

    # --- infrastructure only (does not change the method) ---
    parser.add_argument('--datasets', type=str, nargs='*', default=None,
                        help='subset/order of evaluation datasets; default = built-in list')
    parser.add_argument('--limit_test_samples', type=int, default=0,
                        help='evaluate only the first N samples per dataset (0 = full), for fast iteration')
    
    # DOC config
    parser.add_argument('--seed', type=int, default=0, help='seed for initializing training')
    parser.add_argument('--victim_resume', type=str, default=None, help='model weights of victim to attack.')
    parser.add_argument('--outdir', type=str, default=None, help='output directory for results')
    parser.add_argument('--tau_thres', type=float, default=0.2)
    parser.add_argument('--beta', type=float, default=2.,)
    parser.add_argument('--DOC_eps', type=float, default=4.)
    parser.add_argument('--DOC_numsteps', type=int, default=2)
    parser.add_argument('--DOC_stepsize', type=float, default=1.)

    parser.add_argument('--learnable_tau', type=float, default=0.2, help='learnable tau for scheme weight')
    parser.add_argument('--temperature', type=float, default=70.0, help='temperature for sigmoid in scheme weight')
    # --- E01: adaptive orthogonal strength ---
    parser.add_argument('--adaptive_lambda', type=_str2bool, nargs='?', const=True, default=False,
                        help='lambda_t from cos(g_t, m_{t-1}); False = fixed orth_lam')
    parser.add_argument('--lam_min', type=float, default=0.02)
    parser.add_argument('--lam_max', type=float, default=0.10)
    parser.add_argument('--orth_lam', type=float, default=0.05)

    # --- E02: multi-start + text-anchor selection ---
    parser.add_argument('--multi_start', type=int, default=1,
                        help='K independent counterattack trajectories')
    parser.add_argument('--select_mode', type=str, default='margin',
                        choices=['margin', 'max', 'mean'])

    args = parser.parse_args()
    return args


def compute_tau_directional(clip_visual, images, eps=0.05, trials=5):
    with torch.no_grad():
        orig_feat = clip_visual(clip_img_preprocessing(images), None)
        directions = []
        for _ in range(trials):
            noise = torch.randn_like(images).sign() * eps
            noisy_feat = clip_visual(clip_img_preprocessing(images + noise), None)
            cos_sim = F.cosine_similarity(noisy_feat, orig_feat, dim=-1)
            directions.append(cos_sim)
        return 1 - torch.stack(directions, dim=1).mean(dim=1)

def compute_scheme_weight(diff_ratio, learnable_tau=0.3, temperature=20):
    return torch.sigmoid((learnable_tau - diff_ratio) * temperature)


def _single_counterattack(
    args, model, X, prompter, add_prompter, alpha, attack_iters, 
    epsilon=0, beta: float = None, clip_visual=None, diff_ratio=None
):
    delta = torch.zeros_like(X)
    if epsilon <= 0.:
        return delta

    delta.uniform_(-epsilon, epsilon)
    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True

    if attack_iters == 0:
        return delta.data

    if diff_ratio is None:
        diff_ratio = compute_tau_directional(clip_visual, X, eps=epsilon, trials=5) if clip_visual is not None else None

    tunable_param_names = []
    for n, p in model.module.named_parameters():
        if p.requires_grad:
            tunable_param_names.append(n)
            p.requires_grad = False
    prompt_token = add_prompter()
    
    with torch.no_grad():
        X_ori_reps = model.module.encode_image(prompter(clip_img_preprocessing(X)), prompt_token)  # [B, 512]
        X_ori_norm = torch.norm(X_ori_reps, dim=-1)

    deltas_per_step = []
    deltas_per_step.append(delta.data.clone())
    momentum = torch.zeros_like(X)

    for _step_id in range(attack_iters):
        prompted_images = prompter(clip_img_preprocessing(X + delta))
        X_att_reps = model.module.encode_image(prompted_images, prompt_token)

        if _step_id == 0 and diff_ratio is None:
            feature_diff = X_att_reps - X_ori_reps
            diff_ratio = torch.norm(feature_diff, dim=-1) / X_ori_norm

        scheme_weight = compute_scheme_weight(diff_ratio, learnable_tau=args.learnable_tau, temperature=args.temperature)
        scheme_weight = scheme_weight.clamp(min=0., max=1.) 

        l2_loss = (((X_att_reps - X_ori_reps) ** 2).sum(1)).sum()
        grad = torch.autograd.grad(l2_loss, delta, retain_graph=False, create_graph=False)[0]

        grad_norm = torch.norm(grad.view(grad.size(0), -1), dim=1).view(-1, 1, 1, 1)
        grad = grad / (grad_norm + 1e-8)

        orth_noise = torch.randn_like(grad)
        inner = (grad * orth_noise).view(grad.size(0), -1).sum(dim=1).view(-1, 1, 1, 1)
        orth_noise = orth_noise - inner * grad
        orth_noise = orth_noise / (torch.norm(orth_noise.view(grad.size(0), -1), dim=1).view(-1, 1, 1, 1) + 1e-8)
        if args.adaptive_lambda and _step_id > 0:
            # gradient disagrees with momentum -> explore more; agrees -> exploit
            cos_gm = F.cosine_similarity(
                grad.flatten(1).float(), momentum.flatten(1).float(), dim=1, eps=1e-8
            ).clamp(-1., 1.).view(-1, 1, 1, 1)
            lam = args.lam_min + (args.lam_max - args.lam_min) * (1. - cos_gm) / 2.
        else:
            lam = torch.full_like(grad_norm, float(args.orth_lam))
        grad = grad + lam.to(grad.dtype) * orth_noise


        if _step_id == 0:
            momentum = grad.clone()
        else:
            momentum = 0.75 * momentum + 0.25 * grad

        delta.data = delta.data + alpha * torch.sign(momentum)
        delta.data = torch.clamp(delta.data, -epsilon, epsilon)
        delta.data = clamp(delta.data, lower_limit - X, upper_limit - X)
        deltas_per_step.append(delta.data.clone())

    Delta = torch.stack(deltas_per_step, dim=1)
    raw_weights = torch.arange(attack_iters + 1).float().unsqueeze(0).expand(X.size(0), -1).to(X.device)
    soft_weights = torch.exp(raw_weights * beta)
    soft_weights = soft_weights / soft_weights.sum(dim=1, keepdim=True)  # [B, T]

    one_hot_first = torch.zeros_like(soft_weights)
    one_hot_first[:, 0] = 1.

    weights = scheme_weight.unsqueeze(1) * soft_weights + (1 - scheme_weight).unsqueeze(1) * one_hot_first
    weights = weights.view(X.size(0), attack_iters + 1, 1, 1, 1)

    Delta = (weights * Delta).sum(dim=1)

    for n, p in model.module.named_parameters():
        if n in tunable_param_names:
            p.requires_grad = True
    return Delta


def _anchor_score(model, prompter, X, delta, text_features, mode):
    with torch.no_grad():
        reps = model.module.encode_image(prompter(clip_img_preprocessing(X + delta)), None)
        reps = reps / reps.norm(dim=1, keepdim=True)
        logits = reps @ text_features.t()
        if mode == 'margin':
            top2 = logits.topk(2, dim=1).values
            return top2[:, 0] - top2[:, 1]
        return logits.max(dim=1).values


def counterattack_particles(args, model, X, prompter, add_prompter, alpha, attack_iters,
                            epsilon=0, beta=None, clip_visual=None, text_features=None):
    """E02: K independent counterattack trajectories; keep the one whose embedding
    sits closest to the text anchors (no labels needed at test time)."""
    diff_ratio = compute_tau_directional(clip_visual, X, eps=epsilon, trials=5) if clip_visual is not None else None
    K = max(1, int(getattr(args, 'multi_start', 1)))
    mode = getattr(args, 'select_mode', 'margin')

    if K == 1:
        return _single_counterattack(args, model, X, prompter, add_prompter, alpha, attack_iters,
                                     epsilon=epsilon, beta=beta, clip_visual=clip_visual,
                                     diff_ratio=diff_ratio)

    deltas = [_single_counterattack(args, model, X, prompter, add_prompter, alpha, attack_iters,
                                    epsilon=epsilon, beta=beta, clip_visual=clip_visual,
                                    diff_ratio=diff_ratio) for _ in range(K)]
    if mode == 'mean':
        return torch.stack(deltas, 0).mean(0)

    best, best_score = deltas[0], _anchor_score(model, prompter, X, deltas[0], text_features, mode)
    for cand in deltas[1:]:
        score = _anchor_score(model, prompter, X, cand, text_features, mode)
        better = score > best_score
        best = torch.where(better.view(-1, 1, 1, 1), cand, best)
        best_score = torch.where(better, score, best_score)
    return best


def validate(args, val_dataset_name, model, model_text, model_image, prompter, add_prompter, criterion, clip_visual=None):
    logging.info(f"Evaluate with Attack method: {args.test_attack_type}")
    dataset_num = len(val_dataset_name)
    all_clean_org, all_clean_DOC, all_adv_org, all_adv_DOC = {},{},{},{}

    test_stepsize = args.test_stepsize
    DOC_eps = args.DOC_eps
    DOC_numsteps = args.DOC_numsteps
    DOC_stepsize = args.DOC_stepsize
    beta = args.beta

    for cnt in range(dataset_num):
        dataset_name = val_dataset_name[cnt]
        val_dataset, val_loader = load_val_dataset(args, val_dataset_name[cnt])
        texts = get_text_prompts_val([val_dataset], [dataset_name])[0]

        binary = ['PCAM', 'hateful_memes']
        attacks_to_run=['apgd-ce', 'apgd-dlr']
        if dataset_name in binary:
            attacks_to_run=['apgd-ce']

        batch_time = AverageMeter('Time', ':6.3f')
        top1_org = AverageMeter('Original Acc@1', ':6.2f')
        top1_org_DOC = AverageMeter('Prompt Acc@1', ':6.2f')
        top1_adv = AverageMeter('Adv Original Acc@1', ':6.2f')
        top1_adv_DOC = AverageMeter('Adv Prompt Acc@1', ':6.2f')

        prompter.eval()
        add_prompter.eval()
        model.eval()

        text_tokens = clip.tokenize(texts).to(device)
        with torch.no_grad():
            text_features = model.module.encode_text(text_tokens)
            text_features = text_features / text_features.norm(dim=1, keepdim=True)
        end = time.time()
        
        for i, (images, target) in enumerate(tqdm(val_loader, ncols=80)):
            images = images.to(device)
            target = target.to(device)

            with autocast():
                # original acc of clean images
                with torch.no_grad():
                    clean_output,_,_,_ = multiGPU_CLIP(
                        None, None, None, model, prompter(clip_img_preprocessing(images)),
                        text_tokens = text_tokens,
                        prompt_token = None, dataset_name = dataset_name
                    )
                    clean_acc = accuracy(clean_output, target, topk=(1,))
                    top1_org.update(clean_acc[0].item(), images.size(0))

                # DOC on clean images
                DOC_delta_clean = counterattack_particles(
                    args, model, images, prompter, add_prompter,
                    alpha=DOC_stepsize, attack_iters=DOC_numsteps, epsilon=DOC_eps,
                    beta = beta, clip_visual=clip_visual, text_features=text_features)
                with torch.no_grad():
                    clean_output_DOC,_,_,_ = multiGPU_CLIP(
                        None, None, None, model, prompter(clip_img_preprocessing(images+DOC_delta_clean)),
                        text_tokens = text_tokens,
                        prompt_token = None, dataset_name = dataset_name
                    )
                    clean_acc_DOC = accuracy(clean_output_DOC, target, topk=(1,))
                    top1_org_DOC.update(clean_acc_DOC[0].item(), images.size(0))

                # generate adv samples for this batch
                torch.cuda.empty_cache()
                if args.test_attack_type == "pgd":
                    delta_prompt = attack_pgd(args, prompter, model, model_text, model_image, add_prompter, criterion,
                                              images, target, test_stepsize, args.test_numsteps, 'l_inf',
                                              text_tokens=text_tokens, epsilon=args.test_eps, dataset_name=dataset_name)
                    attacked_images = images + delta_prompt
                elif args.test_attack_type == "CW":
                    delta_prompt = attack_CW(args, prompter, model, model_text, model_image, add_prompter, criterion,
                                             images, target, text_tokens,
                                             test_stepsize, args.test_numsteps, 'l_inf', epsilon=args.test_eps)
                    attacked_images = images + delta_prompt

                # acc of adv images without DOC
                with torch.no_grad():
                    adv_output,_,_,_ = multiGPU_CLIP(
                        None, None, None, model, prompter(clip_img_preprocessing(attacked_images)),
                        text_tokens, prompt_token = None, 
                        dataset_name=dataset_name 
                    )
                    adv_acc = accuracy(adv_output, target, topk=(1,))
                    top1_adv.update(adv_acc[0].item(), images.size(0))
                
                DOC_delta_adv = counterattack_particles(
                    args, model, attacked_images.data, prompter, add_prompter,
                    alpha=DOC_stepsize, attack_iters=DOC_numsteps, epsilon=DOC_eps,
                    beta = beta, clip_visual=clip_visual, text_features=text_features)
                with torch.no_grad():
                    adv_output_DOC,_,_,_ = multiGPU_CLIP(
                        None, None, None, model, prompter(clip_img_preprocessing(attacked_images+DOC_delta_adv)),
                        text_tokens, prompt_token=None, dataset_name=dataset_name 
                    )
                    adv_output_acc = accuracy(adv_output_DOC, target, topk=(1,))
                    top1_adv_DOC.update(adv_output_acc[0].item(), images.size(0))

            batch_time.update(time.time() - end)
            end = time.time()
        
        torch.cuda.empty_cache()
        clean_acc = top1_org.avg
        clean_DOC_acc = top1_org_DOC.avg
        adv_acc = top1_adv.avg
        adv_DOC_acc = top1_adv_DOC.avg

        all_clean_org[dataset_name] = clean_acc
        all_clean_DOC[dataset_name] = clean_DOC_acc
        all_adv_org[dataset_name] = adv_acc
        all_adv_DOC[dataset_name] = adv_DOC_acc

        show_text = f"{dataset_name}:\n\t"
        show_text += f"- clean acc.  {clean_acc:.2f} (DOC: {clean_DOC_acc:.2f})\n\t"
        show_text += f"- robust acc. {adv_acc:.2f} (DOC: {adv_DOC_acc:.2f})"
        logging.info(show_text)

    all_clean_org_avg = np.mean([all_clean_org[name] for name in all_clean_org]).item()
    all_clean_DOC_avg = np.mean([all_clean_DOC[name] for name in all_clean_DOC]).item()
    all_adv_org_avg = np.mean([all_adv_org[name] for name in all_adv_org]).item()
    all_adv_DOC_avg = np.mean([all_adv_DOC[name] for name in all_adv_DOC]).item()
    show_text = f"===== SUMMARY ACROSS {dataset_num} DATASETS =====\n\t"
    show_text += f"AVG acc. {all_clean_org_avg:.2f} (DOC: {all_clean_DOC_avg:.2f})\n\t"
    show_text += f"AVG acc. {all_adv_org_avg:.2f} (DOC: {all_adv_DOC_avg:.2f})"
    logging.info(show_text)

    # Exclude the dataset used for implementing AFT methods (tinyImageNet in the paper)
    zs_clean_org_avg = np.mean([all_clean_org[name] for name in val_dataset_name if name != args.dataset]).item()
    zs_clean_DOC_avg = np.mean([all_clean_DOC[name] for name in val_dataset_name if name != args.dataset]).item()
    zs_adv_org_avg = np.mean([all_adv_org[name] for name in val_dataset_name if name != args.dataset]).item()
    zs_adv_DOC_avg = np.mean([all_adv_DOC[name] for name in val_dataset_name if name != args.dataset]).item()
    valid_dataset_num = dataset_num - 1 if args.dataset in val_dataset_name else dataset_num
    show_text = f"===== SUMMARY ACROSS {valid_dataset_num} DATASETS (EXCEPT {args.dataset}) =====\n\t"
    show_text += f"AVG acc. {zs_clean_org_avg:.2f} (DOC: {zs_clean_DOC_avg:.2f})\n\t"
    show_text += f"AVG acc. {zs_adv_org_avg:.2f} (DOC: {zs_adv_DOC_avg:.2f})"
    logging.info(show_text)

    # --- infrastructure: machine-readable results (does not affect the numbers) ---
    try:
        import platform
        payload = {
            "meta": {
                "run_dir": getattr(args, 'run_dir', None),
                "timestamp": time.strftime('%Y-%m-%dT%H:%M:%S'),
                "torch": torch.__version__,
                "torchvision": __import__('torchvision').__version__,
                "cuda": torch.version.cuda,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "python": platform.python_version(),
                "datasets": list(all_clean_org.keys()),
            },
            "config": vars(args),
            "datasets": {
                name: {
                    "clean": all_clean_org[name],
                    "clean_DOC": all_clean_DOC[name],
                    "adv": all_adv_org[name],
                    "adv_DOC": all_adv_DOC[name],
                } for name in all_clean_org
            },
            "avg": {
                "clean": all_clean_org_avg,
                "clean_DOC": all_clean_DOC_avg,
                "adv": all_adv_org_avg,
                "adv_DOC": all_adv_DOC_avg,
            },
            "avg_excluding_dataset": {
                "clean": zs_clean_org_avg,
                "clean_DOC": zs_clean_DOC_avg,
                "adv": zs_adv_org_avg,
                "adv_DOC": zs_adv_DOC_avg,
            },
        }
        run_dir = getattr(args, 'run_dir', None) or '.'
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, 'results.json'), 'w', encoding='utf-8') as fj:
            json.dump(payload, fj, indent=2, ensure_ascii=False)
    except Exception as _e:  # never let bookkeeping break an experiment
        logging.warning(f"failed to write results.json: {_e}")

    return all_clean_org_avg, all_clean_DOC_avg, all_adv_org_avg, all_adv_DOC_avg

device = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    args = parse_options()

    outdir = args.outdir if args.outdir is not None else "DOC_results/Results"
    outdir = os.path.join(outdir, f"{args.test_attack_type}_eps_{args.test_eps}_numsteps_{args.test_numsteps}_tau_{args.learnable_tau}_temp_{args.temperature}")
    os.makedirs(outdir, exist_ok=True)
    args.run_dir = os.path.abspath(outdir)

    args.test_eps = args.test_eps / 255.
    args.test_stepsize = args.test_stepsize / 255.

    seed = args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    log_filename = ""
    log_filename += f"DOC_eps_{args.DOC_eps}_beta_{args.beta}_numsteps_{args.DOC_numsteps}_stepsize_{int(args.DOC_stepsize)}_seed_{seed}.log".replace(" ", "")
    log_filename = os.path.join(outdir, log_filename)
    logging.basicConfig(
        filename = log_filename,
        level = logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.info(args)

    args.DOC_stepsize = args.DOC_stepsize / 255.
    args.DOC_eps = args.DOC_eps / 255.

    imagenet_root = '/home/dataset/imagenet-1k'
    tinyimagenet_root = 'data/tiny-imagenet-200'
    args.imagenet_root = imagenet_root
    args.tinyimagenet_root = tinyimagenet_root

    # load model
    model, _ = clip.load('ViT-B/32', device, jit=False, prompt_len=0)
    for p in model.parameters():
        p.requires_grad = False
    convert_models_to_fp32(model)

    if args.victim_resume: # employ DOC on AFT checkpoints
        clip_visual = dcopy(model.visual)
        model = load_checkpoints2(args, args.victim_resume, model, None)
    else:                  # employ DOC on the original CLIP
        clip_visual = None

    model = torch.nn.DataParallel(model).cuda()
    model.eval()
    prompter = NullPrompter()
    add_prompter = TokenPrompter(0)
    prompter = torch.nn.DataParallel(prompter).cuda()
    add_prompter = torch.nn.DataParallel(add_prompter).cuda()

    # DATASETS = ['cifar10', 'cifar100', 'STL10','ImageNet',
    #     'Caltech101', 'Caltech256', 'oxfordpet', 'flowers102', 'fgvc_aircraft',
    #     'StanfordCars', 'SUN397', 'Country211', 'Food101', 'EuroSAT', 'dtd', 'PCAM', 'tinyImageNet',
    # ]
    DATASETS = ['cifar10', 'cifar100', 'STL10',]
    test_set = list(args.datasets) if args.datasets else DATASETS

    criterion_attack = torch.nn.CrossEntropyLoss(reduction='sum').to(device)
    validate(args, test_set, model, None, None, prompter, add_prompter, criterion_attack, clip_visual)

if __name__ == "__main__":
    main()
