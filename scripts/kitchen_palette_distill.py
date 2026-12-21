"""Adapt a frozen camera encoder with physically matched native render pairs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from kitchen_bc import BACKBONES, samples
from robogogogo.workbench.episodes import Episode
from robogogogo.workbench.lerobot_export import dataset_contract
from safetensors.torch import load_file, save_file

from robopolicy.artifacts import sha256, write_json


def static_render_pairs(path, plan_path, allowed_layouts, size):
    from kitchen_records import digest

    plan = json.loads(plan_path.read_text())
    summary = json.loads((path/"summary.json").read_text())
    if (summary["plan_sha256"]!=digest(plan) or summary["errors"]
            or summary["planned"]!=summary["rendered"]):
        raise ValueError("Static appearance pretraining requires a verified, finished native atlas")
    origins = {g["id"]:g for g in plan["groups"]}
    images, source_rows = [],[]
    for row in summary["scene_rows"]:
        layout = row["layout"]
        if layout not in allowed_layouts:
            continue
        pack = (path/row["archive"]).resolve()
        if not pack.is_relative_to(path.resolve()) or sha256(pack)!=row["archive_sha256"]:
            raise ValueError("A static room appearance packet was changed")
        with np.load(pack,allow_pickle=False) as packet:
            ids = packet["ids"].tolist()
            for identity,appearance in zip(ids,packet["appearance_sha256"].tolist(),strict=True):
                source = origins[identity]
                kwargs = source["config"]["kwargs"]
                if (source["split"]!="training" or kwargs["layout_and_style_ids"][0][0]!=layout
                        or kwargs["room_blueprint"].get("appearance_sha256")!=appearance):
                    raise ValueError("Static palette descriptors crossed their locked training room split")
            rgb = packet["rgb"]
            if (rgb.shape!=(row["rendered"],2,*size,3) or rgb.dtype!=np.uint8 or len(ids)!=len(rgb)
                    or len(ids)<2):
                raise ValueError("Static palette renders need paired native camera views at the trained resolution")
            images.append(rgb.transpose(0,1,4,2,3))
            source_rows.append({"layout":layout,"native_palettes":len(ids),"archive_sha256":row["archive_sha256"]})
    if {row["layout"] for row in source_rows}!=set(allowed_layouts):
        raise ValueError("The atlas must cover each allowed original training room")
    return np.stack(images),source_rows


def paired(root, alternate, prior, validation):
    from kitchen_records import collect_training

    def sources(directory):
        paths, report = collect_training([directory])
        return {(row["group"],row["seed"]):(path,row) for path,row in zip(paths,report["kept"],strict=True)},report

    a, _ = sources(root)
    b, report = sources(alternate)
    if a.keys() != b.keys() or not a:
        raise ValueError("Appearance distillation requires matching action and state trajectories")
    ledger = json.loads((alternate/"summary.json").read_text())
    evidence = {(row["group"],row["seed"]):row for row in ledger["episodes"]}
    used, kept = {"fit":[[],[]],"validation":[[],[]]}, {"fit":[],"validation":[]}
    manifest = []
    for key in sorted(a):
        canonical, left = a[key]
        original, right = b[key]
        native, styled = Episode(canonical), Episode(original)
        if (evidence[key]["source_archive_sha256"] != left["sha256"]
                or any(dataset_contract(ep.spec) != prior["contract"] for ep in (native,styled))
                or any(not np.array_equal(native.data[name],styled.data[name]) for name in ("state","action","reward"))):
            raise ValueError(f"Paired visual example changed robot observations or controls for {key}")
        role = "validation" if left["layout"] in validation else "fit"
        for idx,(path,row) in enumerate(((canonical,left),(original,right))):
            used[role][idx].append((path,{"archive_sha256":row["sha256"]}))
        kept[role].append(right["sha256"])
        manifest.append({"group": key[0],"seed": key[1],"layout": left["layout"],"split": role,
                         "canonical_sha256": left["sha256"],"palette_sha256": right["sha256"],"steps":left["steps"]})
    if not all(kept.values()) or {r["layout"] for r in manifest if r["split"]=="validation"} != validation:
        raise ValueError("Both declared fit and measurement splits must have matched trajectories")
    raw = {kind:[samples(entries,tuple(prior["cameras"]),prior["actions"],tuple(prior.get("state_history_lags",())))
                 for entries in sources] for kind,sources in used.items()}
    return raw,report,kept,manifest


def main():
    from kitchen_records import checkpoint_identity

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native",type=Path)
    p.add_argument("palette",type=Path)
    p.add_argument("--initialize",type=Path,required=True)
    p.add_argument("--validation-layout",type=int,action="append",required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--steps",type=int,default=400)
    p.add_argument("--batch",type=int,default=64)
    p.add_argument("--seed",type=int,default=639)
    p.add_argument("--device",default="cuda")
    p.add_argument("--static-atlas",type=Path)
    p.add_argument("--static-plan",type=Path)
    p.add_argument("--static-weight",type=float,default=.08)
    args = p.parse_args()
    if args.steps<=0 or args.batch<=0:
        raise ValueError("Choose positive optimization budgets")
    if bool(args.static_atlas)!=bool(args.static_plan) or not 0<=args.static_weight<=.3:
        raise ValueError("Use a complete optional static atlas and a bounded auxiliary loss")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    folder = args.initialize
    prior = json.loads((folder/"checkpoint.json").read_text())
    identity = checkpoint_identity(folder)
    if prior.get("backbone","cnn") != "cnn":
        raise ValueError("This ablation isolates the original compact CNN encoder")
    validation = set(args.validation_layout)
    raw, provenance, split, ledger = paired(args.native,args.palette,prior,validation)
    args.output.mkdir(parents=True,exist_ok=False)
    device = torch.device(args.device)
    static, static_sources = None,[]
    if args.static_atlas:
        allowed = {row["layout"] for row in ledger if row["split"]=="fit"}
        size = prior["contract"]["camera_shapes"][prior["cameras"][0]][:2]
        pixels,static_sources = static_render_pairs(args.static_atlas,args.static_plan,allowed,size)
        static = torch.as_tensor(pixels,device=device)
    static_rng = torch.Generator(device=device).manual_seed(args.seed+441)
    mean, scale, action_mean, action_scale = [torch.as_tensor(prior[key],device=device) for key in (
        "qmean","qstd","amean","astd",
    )]
    intents = prior.get("intent_embedding_size",4)
    def model():
        arch = BACKBONES["cnn"](prior["states"],prior["actions"],len(prior["cameras"]),intents=intents).to(device)
        arch.load_state_dict(load_file(str(folder/"model.safetensors")))
        return arch

    parent, student = model().eval(), model()
    parent.requires_grad_(False)
    student.requires_grad_(False)
    student.vision.requires_grad_(True)
    optimizer = torch.optim.AdamW(student.vision.parameters(),lr=.00012,weight_decay=.0015)
    data = {}
    for role,(native,styled) in raw.items():
        if any(not np.array_equal(a,b) for a,b in zip(native[1:],styled[1:],strict=True)):
            raise ValueError("Canonical training order and action alignment diverged")
        image, q, action, mask, task, _ = native
        data[role] = (torch.as_tensor(image,device=device),torch.as_tensor(styled[0],device=device),
                      ((torch.as_tensor(q,device=device)-mean)/scale).clamp(-7,7),
                      (torch.as_tensor(action,device=device)-action_mean)/action_scale,
                      torch.as_tensor(mask,device=device),torch.as_tensor(task,device=device))

    def objective(role, pick):
        native, styled, q, labels, valid, task = (tensor[pick] for tensor in data[role])
        native, styled = native.float()/255.,styled.float()/255.
        with torch.no_grad():
            anchor = parent(native,q,task)
        on_style = student(styled,q,task)
        source = student(native,q,task)

        def action_error(actual,target):
            error = torch.nn.functional.smooth_l1_loss(actual,target,reduction="none").mean(-1)
            return (error*valid).sum()/valid.sum().clamp_min(1)

        return (action_error(on_style,anchor),action_error(source,anchor),action_error(on_style,labels))

    def static_objective():
        count = min(args.batch,32)
        layouts = torch.randint(len(static),(count,),device=device,generator=static_rng)
        a = torch.randint(static.shape[1],(count,),device=device,generator=static_rng)
        b = (a+torch.randint(1,static.shape[1],(count,),device=device,generator=static_rng))%static.shape[1]
        views = torch.randint(2,(count,),device=device,generator=static_rng)
        reference = static[layouts,a,views].float()/255.
        treatment = static[layouts,b,views].float()/255.
        with torch.no_grad():
            expected = parent.vision(reference)
        changed = student.vision(treatment)
        return torch.nn.functional.smooth_l1_loss(changed,expected,beta=.2)

    metrics = args.output/"metrics.jsonl"
    with metrics.open("x",buffering=1) as stream:
        for step in range(1,args.steps+1):
            student.train()
            idx = torch.randint(len(data["fit"][0]),(args.batch,),device=device)
            style, anchor, physical = objective("fit",idx)
            loss = style+.9*anchor+.12*physical
            if static is not None:
                loss = loss+args.static_weight*static_objective()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.vision.parameters(),1.0)
            optimizer.step()
            if step==1 or step%100==0 or step==args.steps:
                student.eval()
                pieces = []
                with torch.no_grad():
                    for begin in range(0,len(data["validation"][0]),args.batch):
                        idx = torch.arange(begin,min(begin+args.batch,len(data["validation"][0])),device=device)
                        values = objective("validation",idx)
                        pieces.append([float(x) for x in values])
                row = {"step":step,"total":float(loss.detach()),"validation":np.mean(pieces,axis=0).tolist()}
                print(json.dumps(row),file=stream)
                print(row,flush=True)
    weights = args.output/"model.safetensors"
    save_file({key: value.detach().cpu().contiguous() for key,value in student.state_dict().items()},str(weights))
    lineage = {"checkpoint_sha256":sha256(folder/"checkpoint.json"),"weights_sha256":identity["weights_sha256"],
               "source_layouts":sorted(identity["seen_layouts"]),"source_seeds":sorted(identity["source_seeds"]),
               "source_styles":sorted(identity["seen_styles"]),
               "validation_layouts_seen_by_initializer":sorted(identity["seen_layouts"]&validation)}
    write_json(args.output/"checkpoint.json",{
        **prior,"weights_sha256":sha256(weights),"source_sha256":sha256(Path(__file__)),"seed":args.seed,
        "best_step":args.steps,"best_validation_loss":row["validation"][0],"validation_layouts":sorted(validation),
        "fit_frames":len(data["fit"][0]),"validation_frames":len(data["validation"][0]),
        "fit_frames_by_intent":{int(task):int((data["fit"][-1]==task).sum())
                                for task in data["fit"][-1].unique()},
        "split":{"train":split["fit"],"offline_layout_holdout":split["validation"]},"provenance":provenance,
        "initialized_from":lineage,"render_pair_distillation":ledger,
        **({"static_render_distillation":static_sources,"static_render_weight":args.static_weight} if static_sources else {}),
        "adapted_parameters":sum(p.numel() for p in student.parameters() if p.requires_grad),
    })
    write_json(args.output/"training-complete.json",{"steps":args.steps,"weights_sha256":sha256(weights)})


if __name__ == "__main__":
    main()
