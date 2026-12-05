"""Предобработка и нейросеть для прогнозирования цены в рублях."""
import math
from pathlib import Path
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
CITIES = {"Moscow": "Москва", "Petersburg": "Санкт-Петербург", "Kazan": "Казань",
          "Novosibirsk": "Новосибирск", "Yekaterinburg": "Екатеринбург"}
REPAIRS = {"not_needs": "Ремонт не нужен", "needs": "Нужен косметический",
           "absolutely_needs": "Нужен капитальный"}
FEATURES = ["city", "rooms", "m2", "repair", "floor", "all_floor"]
LIMITS = {"rooms": (1,5), "m2": (23,185), "floor": (1,60), "all_floor": (5,60)}
WIDTH = len(CITIES) + len(REPAIRS) + 7

def validate(row):
    if not isinstance(row, dict) or set(row) != set(FEATURES):
        raise ValueError("Нужны шесть полей: " + ", ".join(FEATURES))
    for key, allowed in [("city", CITIES), ("repair", REPAIRS)]:
        if not isinstance(row[key], str) or row[key] not in allowed:
            raise ValueError(f"{key}: допустимы " + ", ".join(allowed))
    for key, (low, high) in LIMITS.items():
        v = row[key]
        if type(v) not in (int, float) or not low <= v <= high:
            raise ValueError(f"{key}: укажите число от {low} до {high}.")
        if key != "m2" and v != int(v):
            raise ValueError(f"{key}: укажите целое число.")
    if row["floor"] > row["all_floor"]:
        raise ValueError("Этаж квартиры выше этажности дома.")
    return row

def preprocess(rows):
    vectors = []
    for row in rows:
        validate(row)
        f, total = row["floor"], row["all_floor"]
        numbers = [row["rooms"]/5, math.log(row["m2"]/65), f/60, total/60, f/total,
                   float(f == 1), float(f == total)]
        vectors.append([float(row["city"] == c) for c in CITIES]
                       + [float(row["repair"] == r) for r in REPAIRS] + numbers)
    return torch.tensor(vectors, dtype=torch.float32)

class PriceNet(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(WIDTH,32), nn.SiLU(), nn.Linear(32,16),
                         nn.SiLU(), nn.Linear(16,1))

def prices(net, rows):
    with torch.inference_mode():
        log_unit = net(preprocess(rows)).flatten().double()
        area = torch.tensor([r["m2"] for r in rows], dtype=torch.float64)
        return log_unit.exp() * 150_000 * area

def load_model(path):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["version"] != 1:
        raise ValueError("Неизвестная версия модели")
    net = PriceNet()
    net.load_state_dict(saved["state"])
    return net.eval(), saved["radius"]

def predict(net, radius, row):
    value = prices(net, [row]).item()
    return {"price_rub": round(value), "price_per_m2": round(value/row["m2"]),
            "interval_rub": [round(value*math.exp(-radius)), round(value*math.exp(radius))],
            "nominal_coverage": .90, "currency": "RUB"}
