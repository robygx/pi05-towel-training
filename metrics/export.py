#!/usr/bin/env python3
"""Export π0.5 training scalars from one OpenPI console log. Offline only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import re

METRICS = ("loss", "grad_norm", "param_norm")
STEP = re.compile(r"\bStep\s+(\d+):\s*(.*)")
FIELD = re.compile(r"\b(loss|grad_norm|param_norm)\s*=\s*([^\s,]+)")
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SUMMARY = re.compile(r"wandb:\s+(completed_optimizer_steps|training_completed|target_optimizer_steps)\s+(\d+|True|False)\b")
BASELINE = "hw-arm-towel/fold-towel-1123"


def parse(raw: bytes, target: int, interval: int):
    """Preserve the displayed precision. Never infer a 50k point from completion."""
    rows, summary, seen, skipped = [], {}, set(), []
    for i, line in enumerate(raw.decode("utf-8", errors="replace").splitlines(keepends=True), 1):
        # A periodic read can catch a write in the middle of a numeric literal.
        if not line.endswith(("\n", "\r")):
            continue
        line = ANSI.sub("", line)
        for key, value in SUMMARY.findall(line):
            summary[key] = value
        match = STEP.search(line)
        if not match:
            continue
        fields = dict(FIELD.findall(match.group(2)))
        if not fields:
            continue
        step = int(match.group(1))
        try:
            values = [fields[k] for k in METRICS]
            numbers = [float(v) for v in values]
        except (KeyError, ValueError):
            skipped.append(i)
            continue
        if step in seen or (rows and step < rows[-1][0]):
            raise ValueError(f"Repeated or reversed step {step} on line {i}. Export each run separately.")
        if step >= target:
            raise ValueError(f"Zero-based step {step} exceeds the requested target. Check --target.")
        if not all(math.isfinite(v) for v in numbers):
            raise ValueError(f"Non-finite scalar at step {step}. Inspect the original log.")
        seen.add(step)
        rows.append((step, *values))
    if "target_optimizer_steps" in summary and target != int(summary["target_optimizer_steps"]):
        raise ValueError("The W&B summary and --target disagree.")
    completed = int(summary["completed_optimizer_steps"]) if "completed_optimizer_steps" in summary else None
    if completed is not None and completed > target:
        raise ValueError("The reported update count exceeds --target.")
    done = summary.get("training_completed") == "True" and completed == target
    covered = target if done else (rows[-1][0] + 1 if rows else 0)
    missing = [n for n in range(0, covered, interval) if n not in seen]
    report = {
        "log_sha256": hashlib.sha256(raw).hexdigest(),
        "target_optimizer_steps": target, "logged_series": len(rows),
        "pending_unterminated_tail": bool(raw and not raw.endswith((b"\n", b"\r"))),
        "expected_log_interval": interval,
        "wandb_summary_completed_optimizer_steps": completed,
        "completion_confirmed_by_log": done,
        "first": dict(zip(("step", *METRICS), rows[0])) if rows else None,
        "last": dict(zip(("step", *METRICS), rows[-1])) if rows else None,
        "missing_steps_within_coverage": missing,
        "unexpected_steps": [s for s in sorted(seen) if s % interval],
        "incomplete_scalar_lines": skipped,
        "scope": "Rounded training scalars, not validation scores or robot success rates. Step 0 follows the first update. No extrapolation or smoothing.",
    }
    return rows, report


def ticks(lo: float, hi: float, divisions: int):
    if lo == hi:
        pad = max(0.0001, abs(lo)*.01)
        lo, hi = lo-pad, hi+pad
    raw = (hi-lo)/divisions
    magnitude = 10**math.floor(math.log10(raw))
    gap = next(n*magnitude for n in (1, 2, 2.5, 5, 10, 20) if n*magnitude >= raw*.99)
    return [round(i*gap, 12) for i in range(math.floor(lo/gap), math.ceil(hi/gap)+1)]


class Canvas:
    """Use identical geometry for a standalone SVG and an optional raster export."""
    w, h, scale = 1600, 900, 2

    def __init__(self, font_path=None):
        self.svg = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">',
            '<rect width="100%" height="100%" fill="#FFFFFF"/>',
            '<g font-family="Microsoft YaHei, PingFang SC, Noto Sans CJK SC, Arial, sans-serif">',
        ]
        self.img = None
        self.families = None
        self.chinese = True
        try:
            from PIL import Image, ImageDraw, ImageFont
        except ImportError:
            return
        candidates = [
            ("C:/Windows/Fonts/msyh.ttc","C:/Windows/Fonts/msyhbd.ttc"),
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc","/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
            ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",)*2,
            ("/System/Library/Fonts/PingFang.ttc",)*2,
        ]
        if font_path:
            candidates.insert(0,(font_path,font_path))
        for family in candidates:
            if Path(family[0]).is_file():
                self.families = [p if Path(p).is_file() else family[0] for p in family]
                break
        if not self.families:
            self.chinese = False
            self.families = ["DejaVuSans.ttf","DejaVuSans-Bold.ttf"]
        try:
            for f in self.families:
                ImageFont.truetype(f, 24)
        except OSError:
            self.chinese = True
            return
        self.font = ImageFont.truetype
        self.img = Image.new("RGB",(self.w*self.scale, self.h*self.scale),"white")
        self.draw = ImageDraw.Draw(self.img)

    def line(self, pts, color, width=1.5):
        data = " ".join(f"{x:.2f},{y:.2f}" for x,y in pts)
        self.svg.append(f'<polyline points="{data}" stroke="{color}" stroke-width="{width}" fill="none" stroke-linejoin="round" stroke-linecap="round"/>')
        if self.img:
            self.draw.line([(round(x*self.scale),round(y*self.scale)) for x,y in pts],
                           fill=color, width=round(width*self.scale),joint="curve")

    def dot(self, x, y, r, color):
        self.svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{color}"/>')
        if self.img:
            self.draw.ellipse(tuple(round(t*self.scale) for t in (x-r,y-r,x+r,y+r)),fill=color)

    def text(self, x, y, text, size, color="#152D42", bold=False, anchor="l"):
        align = {"l":"start", "m":"middle", "r":"end"}[anchor]
        weight = 700 if bold else 400
        self.svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{color}" font-weight="{weight}" dominant-baseline="central">{html.escape(str(text))}</text>')
        if self.img:
            font = self.font(self.families[int(bold)],size*self.scale)
            self.draw.text((x*self.scale,y*self.scale),str(text),fill=color,font=font,anchor=anchor+"m")

    def save(self, out):
        svg = "\n".join(self.svg+["</g>","</svg>",""]).encode("utf-8")
        write(out/"training.svg",svg)
        if self.img:
            data = io.BytesIO()
            self.img.save(data,format="PNG",dpi=(192,192))
            write(out/"training.png",data.getvalue())
        return self.img is not None

def render(out, rows, report, font_path):
    c = Canvas(font_path)
    cn = c.chinese
    data = report["dataset"]
    step = rows[-1][0]
    interval = report["expected_log_interval"]
    done = report["completion_confirmed_by_log"]
    total = report["target_optimizer_steps"]
    main_color, grey, grid = "#007E7B", "#506579", "#DCE6EB"
    label = ("历史基线" if cn else "Historical baseline") if data == BASELINE else ("训练记录" if cn else "Training run")
    c.line([(62,54),(62,132)],main_color,8)
    c.text(89,72,"π0.5   叠毛巾训练曲线" if cn else "π0.5   Towel folding",43,bold=True)
    c.text(90,122,label+"   /   "+data,24,main_color,True)
    title = (f"已完成 {total:,} 次更新" if cn else f"{total:,} updates completed") if done else (f"目标 {total:,} 次更新" if cn else f"Target   {total:,} updates")
    c.text(1538,74,title,31,bold=True,anchor="r")
    c.text(1538,123,(f"最后记录步 {step:,}   /   {len(rows):,} 个记录点" if cn else f"Last step label {step:,}   /   {len(rows):,} samples"),21,grey,anchor="r")
    c.line([(60,159),(1540,159)],grid,2)
    c.line([(933,197),(933,775)],grid,1.5)

    def chart(col, x0, x1, y0, y1, left, heading, color, logarithmic=False):
        values = [float(r[col]) for r in rows]
        lo,hi = min(values),max(values)
        log = logarithmic and lo>0 and hi>lo*3
        if log:
            powers = range(math.floor(math.log10(lo))-1,math.ceil(math.log10(hi))+2)
            lattice = [m*10**e for e in powers for m in (1,2,3,5)]
            ymin = max(t for t in lattice if t<=lo)
            ymax = min(t for t in lattice if t>=hi)
            yticks = [t for t in lattice if ymin<=t<=ymax]
            if len(yticks)>10:
                yticks = yticks[::math.ceil(len(yticks)/9)]
                if yticks[-1] < ymax:
                    yticks.append(ymax)
            trans = math.log10
        else:
            yticks = ticks(lo,hi,6 if col==1 else 3)
            trans = lambda x:x
        low,high = trans(yticks[0]),trans(yticks[-1])
        right = total if done else max(step,interval)
        axis = [t for t in ticks(0,right,5) if t<=right and int(t)==t]
        x = lambda t:x0+(x1-x0)*t/right
        y = lambda v:y1-(y1-y0)*(trans(v)-low)/(high-low)
        c.line([(left,y0-59),(left+18,y0-59)],color,6)
        c.text(left+32,y0-60,heading,27,bold=True)
        if log:
            c.text(left+227,y0-60,"对数轴" if cn else "Log scale",20,grey)
        c.text(x1,y0-61,f"{values[0]:.4f}  →  {values[-1]:.4f}",24 if col==1 else 21,color,True,"r")
        for tick in yticks:
            c.line([(x0,y(tick)),(x1,y(tick))],grid,1.5)
            c.text(x0-16,round(y(tick)),format(tick,".8g"),19,grey,anchor="r")
        for tick in axis:
            s = f"{tick/1000:g}k" if tick>=1000 else f"{tick:g}"
            c.text(round(x(tick)),y1+28,s,19,grey,anchor="m")
            c.line([(x(tick),y1),(x(tick),y1+6)],"#8DA4B0",1.5)
        points = [(x(row[0]),y(v)) for row,v in zip(rows,values)]
        start = 0
        for i in range(1,len(rows)+1):
            if i == len(rows) or rows[i][0]-rows[i-1][0] > interval:
                if i-start == 1:
                    c.dot(*points[start],3,color)
                else:
                    c.line(points[start:i],color,2.5)
                start = i
        c.dot(*points[0],5,color)
        c.dot(*points[-1],6,color)

    chart(1,151,877,265,731,63,"训练损失  Loss" if cn else "Training loss",main_color,True)
    chart(2,1071,1517,265,435,973,"梯度范数" if cn else "Grad norm","#4258B4")
    chart(3,1071,1517,562,731,973,"参数范数" if cn else "Param norm","#C05B22")
    c.line([(60,802),(1540,802)],grid,2)
    footer = (f"横轴为日志步号。第 0 步记录首次更新，此后每 {interval} 步报告均值。训练指标不能代替验证集评估或实机成功率。"
              if cn else f"X-axis: logged step. First update at 0, then {interval}-step means. Training metrics only, without validation or robot tests.")
    c.text(63,850,footer,21,grey)
    return c.save(out)


def write(path, data):
    temp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temp.write_bytes(data)
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path,required=True,help="One training run console log")
    p.add_argument("--out", type=Path,required=True,help="Dedicated export directory for this run")
    p.add_argument("--dataset", required=True,help="HF dataset identifier for the chart")
    p.add_argument("--target", type=int,default=50000)
    p.add_argument("--interval", type=int,default=100)
    p.add_argument("--font", help="Optional Chinese TrueType font file for PNG rendering")
    args = p.parse_args()
    if args.target<=0 or args.interval<=0:
        p.error("--target and --interval must be positive")
    if not re.fullmatch(r"[\w./-]{1,57}",args.dataset):
        p.error("Use a dataset ID, up to 57 characters.")
    rows, report = parse(args.log.read_bytes(),args.target,args.interval)
    report["dataset"] = args.dataset
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    old = out/"summary.json"
    if old.is_file():
        prior = json.loads(old.read_text(encoding="utf-8"))
        if (prior["dataset"]!=args.dataset or prior["logged_series"]>len(rows)
                or prior["target_optimizer_steps"] != args.target
                or prior["expected_log_interval"] != args.interval
                or prior.get("first") and prior["first"] != report["first"]):
            p.error("This export directory belongs to another dataset or a longer run. Use a fresh directory.")
    data = io.StringIO()
    writer = csv.writer(data,lineterminator="\n")
    writer.writerow(("step",*METRICS))
    writer.writerows(rows)
    write(out/"scalars.csv",data.getvalue().encode("utf-8"))
    report["chart_svg"] = bool(rows)
    report["chart_png"] = render(out,rows,report,args.font) if rows else False
    write(old,(json.dumps(report,indent=2,ensure_ascii=False)+"\n").encode("utf-8"))
    print(json.dumps({k:report[k] for k in ("dataset","logged_series","last","completion_confirmed_by_log","chart_png","chart_svg")}))
    if not rows:
        print("No scalar records yet. No curve generated.")
    if any(report[k] for k in ("missing_steps_within_coverage","unexpected_steps","incomplete_scalar_lines")):
        print("Warning: coverage or parsing issue. Check summary.json before using this chart.")


if __name__ == "__main__":
    main()
