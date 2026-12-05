import copy
import csv
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from statistics import median
import torch
from model import CITIES, FEATURES, ROOT, PriceNet, preprocess, prices

DATA = ROOT / "data/main_data.csv"
OUT = ROOT / "artifacts"
SEED = 42

def read_data():
    if hashlib.sha256(DATA.read_bytes()).hexdigest() != "43998c7857ddfbd81fc27a5d03d9b300bf705371d7101cb78454296772f9c9ce":
        raise ValueError("CSV отличается от версии проекта")
    with DATA.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for r in rows:
        for field in ("rooms","m2","floor","all_floor","real_price"):
            r[field] = int(r[field])
    return rows

def split(rows):
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row["city"]][tuple(row[k] for k in FEATURES)].append(row)
    rng = random.Random(SEED)
    parts = {k: [] for k in ("train","valid","calibration","test")}
    for city in sorted(groups):
        blocks = list(groups[city].values())
        rng.shuffle(blocks)
        n = len(blocks)
        cuts = [0, round(.65*n), round(.75*n), round(.85*n), n]
        for part, left, right in zip(parts.values(), cuts, cuts[1:]):
            part.extend(row for group in blocks[left:right] for row in group)
    return parts

def inputs(rows):
    return [{k:r[k] for k in FEATURES} for r in rows]

def targets(rows):
    return torch.tensor([r["real_price"] for r in rows], dtype=torch.float64)

def metrics(actual, forecast):
    error = (actual-forecast).abs()
    return {"MAE_RUB":error.mean().item(), "RMSE_RUB":error.square().mean().sqrt().item(),
            "MAPE_pct":(100*error/actual).mean().item(),
            "R2":(1-error.square().sum()/(actual-actual.mean()).square().sum()).item()}

def fit(train, valid):
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    net = PriceNet()
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.003)
    x = preprocess(inputs(train))
    y = torch.tensor([math.log(r["real_price"]/r["m2"]/150_000) for r in train])
    val_rows, actual = inputs(valid), targets(valid)
    best, weights, epoch_best = math.inf, None, 0
    for epoch in range(1,181):
        for batch in torch.randperm(len(x)).split(128):
            loss = torch.nn.functional.smooth_l1_loss(net(x[batch]).flatten(),y[batch],beta=.15)
            opt.zero_grad()
            loss.backward()
            opt.step()
        mae = (prices(net,val_rows)-actual).abs().mean().item()
        if mae < best:
            best, weights, epoch_best = mae, copy.deepcopy(net.state_dict()), epoch
        if epoch-epoch_best >= 25:
            break
    net.load_state_dict(weights)
    return net.eval(), epoch_best

def calibrate(net, rows):
    errors = (targets(rows)/prices(net,inputs(rows))).log().abs().sort().values
    return errors[min(len(rows), math.ceil((len(rows)+1)*.9))-1].item()

def evaluate(net, data, parts, epoch, radius):
    train, test = parts["train"], parts["test"]
    p, actual = prices(net,inputs(test)), targets(test)
    unit = {city:median(r["real_price"]/r["m2"] for r in train if r["city"]==city) for city in CITIES}
    baseline = torch.tensor([unit[r["city"]]*r["m2"] for r in test], dtype=torch.float64)
    by_city = {}
    for city in CITIES:
        mask = torch.tensor([r["city"] == city for r in test])
        by_city[city] = {"n":int(mask.sum()), **metrics(actual[mask],p[mask])}
    return {"rows":len(data),"cities":dict(Counter(r["city"] for r in data)),
            "split":{k:len(v) for k,v in parts.items()},"best_epoch":epoch,
            "model":metrics(actual,p),"baseline":metrics(actual,baseline),
            "coverage":((actual/p).log().abs()<=radius).double().mean().item(),"test_by_city":by_city}

def save(net, radius, report):
    OUT.mkdir(exist_ok=True)
    torch.save({"version":1,"state":net.state_dict(),"radius":radius}, OUT/"price.pt")
    (OUT/"metrics.json").write_text(json.dumps(report,indent=2),encoding="utf8")

if __name__ == "__main__":
    data = read_data()
    parts = split(data)
    net, epoch = fit(parts["train"],parts["valid"])
    radius = calibrate(net,parts["calibration"])
    report = evaluate(net,data,parts,epoch,radius)
    save(net,radius,report)
    print(json.dumps(report,indent=2))
