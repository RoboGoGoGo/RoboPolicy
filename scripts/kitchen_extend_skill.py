"""Add a task head to our frozen compact native policy using successful trajectories."""

import argparse
import json
from pathlib import Path

import torch
from kitchen_bc import KitchenBC, KitchenRoutedBC, corpus, samples
from safetensors.torch import load_file, save_file

from robopolicy.artifacts import sha256, write_json


def main():
    from kitchen_records import checkpoint_identity

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("datasets",type=Path,nargs="+")
    p.add_argument("--initialize",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--validation-layout",type=int,action="append",required=True)
    p.add_argument("--new-intent",type=int,required=True)
    p.add_argument("--steps",type=int,default=600)
    p.add_argument("--batch",type=int,default=96)
    p.add_argument("--seed",type=int,default=271)
    p.add_argument("--device",default="cuda")
    args = p.parse_args()
    if args.steps<=0 or args.batch<=0:
        raise ValueError("Choose positive training budgets")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    prior_path = args.initialize/"checkpoint.json"
    prior = json.loads(prior_path.read_text())
    identity = checkpoint_identity(args.initialize)
    old_intents = {int(i) for i in prior["fit_frames_by_intent"]}
    if (not old_intents or args.new_intent in old_intents or prior.get("additional_action_intents")
            or prior.get("backbone","cnn")!="cnn"):
        raise ValueError("Choose an unused action intent on the original compact model")
    train,val,contract,provenance = corpus(args.datasets,set(args.validation_layout),
                                           combine_locked_suites=True,canonical_data_order=True)
    if prior["contract"]!=contract:
        raise ValueError("The new action route must preserve the native sensor/body/controller contract")
    device = torch.device(args.device)
    qmean,qstd,amean,astd = [torch.as_tensor(prior[k],device=device) for k in ("qmean","qstd","amean","astd")]
    cameras = tuple(prior["cameras"])
    dimensions = prior["states"],prior["actions"],len(cameras),prior["chunk"]
    intents = prior["intent_embedding_size"]
    if not 0<=args.new_intent<intents:
        raise ValueError("Reserved task route is not in the frozen embedding")
    stock = KitchenBC(*dimensions,intents=intents).to(device).eval()
    old = load_file(str(args.initialize/"model.safetensors"))
    stock.load_state_dict(old)
    student = KitchenRoutedBC(*dimensions,intents=intents,routes=(args.new_intent,)).to(device).eval()
    missing,extra = student.load_state_dict(old,strict=False)
    if extra or not missing or any(not key.startswith(f"routes.{args.new_intent}.") for key in missing):
        raise ValueError("A frozen part of the inherited model is missing")
    student.requires_grad_(False)
    route = student.routes[str(args.new_intent)]
    route.requires_grad_(True)
    optimizer = torch.optim.AdamW(route.parameters(),lr=.0008,weight_decay=.002)

    def embed(cases):
        pixels,q,actions,mask,task,_ = samples(cases,cameras,prior["actions"],tuple(prior.get("state_history_lags",())))
        if set(task.tolist())!={args.new_intent}:
            raise ValueError("The native archive language must match the declared new action route")
        obs = ((torch.as_tensor(q,device=device)-qmean)/qstd).clamp(-7,7)
        pixels = torch.as_tensor(pixels,device=device)
        intents_batch = torch.as_tensor(task,device=device)
        features = []
        with torch.no_grad():
            for start in range(0,len(obs),args.batch):
                rows = slice(start,start+args.batch)
                features.append(stock.features(pixels[rows].float()/255.,obs[rows],intents_batch[rows]))
            previous = torch.full((min(len(obs),8),),min(old_intents),device=device)
            count = len(previous)
            batch = pixels[:count].float()/255.,obs[:count],previous
            if not torch.equal(stock(*batch),student(*batch)):
                raise ValueError("The addition changed the inherited policy's actions")
        return torch.cat(features),(torch.as_tensor(actions,device=device)-amean)/astd,torch.as_tensor(mask,device=device)

    fit, valid = embed(train),embed(val)
    args.output.mkdir(parents=True,exist_ok=False)
    def loss(dataset,indices):
        states,actions,mask = (x[indices] for x in dataset)
        moves = route(states).reshape(len(states),prior["chunk"],prior["actions"])
        error = torch.nn.functional.smooth_l1_loss(moves,actions,reduction="none").mean(-1)
        weights = mask*torch.linspace(1.,.6,prior["chunk"],device=device)[None]
        return (error*weights).sum()/weights.sum().clamp_min(1)

    with (args.output/"metrics.jsonl").open("x",buffering=1) as stream:
        for step in range(1,args.steps+1):
            route.train()
            idx = torch.randint(len(fit[0]),(args.batch,),device=device)
            error = loss(fit,idx)
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(route.parameters(),1.)
            optimizer.step()
            if step==1 or step%100==0 or step==args.steps:
                route.eval()
                with torch.inference_mode():
                    validation = float(loss(valid,slice(None)))
                row = {"step":step,"train_loss":float(error.detach()),"validation_loss":validation}
                print(json.dumps(row),file=stream)
                print(row,flush=True)
    final = student.state_dict()
    if any(not torch.equal(value,final[key].cpu()) for key,value in old.items()):
        raise ValueError("An inherited model weight changed during task extension")
    weights = args.output/"model.safetensors"
    save_file({key:value.detach().cpu().contiguous() for key,value in final.items()},str(weights))
    ancestor = {"checkpoint_sha256":sha256(prior_path),"weights_sha256":identity["weights_sha256"],
                "source_layouts":sorted(identity["seen_layouts"]),"source_seeds":sorted(identity["source_seeds"]),
                "source_styles":sorted(identity["seen_styles"]),
                "validation_layouts_seen_by_initializer":sorted(identity["seen_layouts"]&set(args.validation_layout))}
    selection = {"train":[row["archive_sha256"] for _,row in train],
                 "offline_layout_holdout":[row["archive_sha256"] for _,row in val]}
    write_json(args.output/"checkpoint.json",{**prior,"weights_sha256":sha256(weights),"source_sha256":sha256(Path(__file__)),
        "additional_action_intents":[args.new_intent],"initialized_from":ancestor,"provenance":provenance,
        "split":selection,"validation_layouts":sorted(set(args.validation_layout)),"seed":args.seed,
        "fit_frames":len(fit[0]),"validation_frames":len(valid[0]),"best_step":args.steps,
        "best_validation_loss":validation,"params":sum(x.numel() for x in student.parameters()),
        "new_action_head_parameters":sum(x.numel() for x in route.parameters()),
        "fit_frames_by_intent":{**prior["fit_frames_by_intent"],str(args.new_intent):len(fit[0])},
        "frozen_action_routes":sorted(old_intents)})


if __name__=="__main__":
    main()
