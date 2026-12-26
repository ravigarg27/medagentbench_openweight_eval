"""Render the frozen MedAgentBench study from public aggregate counts only."""

import argparse
import json
import re
import sys
from decimal import Decimal
from html import escape
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeFloat, NonNegativeInt, PositiveFloat

from healthcare_ai_eval.metrics import mcnemar_counts, wilson_ci

ROOT = Path(__file__).resolve().parents[1]
START = "<!-- BEGIN generated MedAgentBench results -->"
END = "<!-- END generated MedAgentBench results -->"
NAMES = {
    "neon": "Gemini 4 Neon",
    "kimi": "Kimi K3.1 Pro",
    "inkling": "Inkling 2 Small",
    "glm": "GLM 5.3",
    "ergo": "Amazon Ergo 1.0",
    "deepseek": "DeepSeek V4.1 Flash",
    "qwen4": "Qwen4 35B A3B",
    "medgemma2": "MedGemma 2 26B (BF16)",
    "mistral": "Mistral 5 Flash",
    "gemmaThink": "Gemma 4 26B (Think)",
    "gemmaOff": "Gemma 4 26B (Off)",
}
COMPARISONS = {"neon", "medgemma2", "gemmaThink"}
Families = Annotated[list[Annotated[int, Field(ge=0, le=30)]], Field(min_length=10, max_length=10)]


class Aggregate(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Run(Aggregate):
    name: str
    group: Literal[
        "Closed Anchor",
        "Large Open",
        "Midsize Open",
        "Local GPU (3B)",
        "Local GPU (4B)",
        "Medical GPU (4B)",
        "Thinking Test",
    ]
    badge: Literal["b-closed", "b-large", "b-mid", "b-local", "b-exp"]
    cohort: Literal["primary", "comparison"]
    lat: PositiveFloat
    reasTok: NonNegativeInt
    inTok: NonNegativeInt
    outTok: NonNegativeInt
    rateIn: NonNegativeFloat
    rateOut: NonNegativeFloat
    rateCached: NonNegativeFloat
    cost0: PositiveFloat
    cost80: PositiveFloat
    strict: Families
    adjusted: Families
    failures: list[NonNegativeInt] = Field(min_length=6, max_length=6)
    format_only: NonNegativeInt
    route: NonNegativeInt
    note: NonNegativeInt
    withdrawn: NonNegativeInt
    utc: NonNegativeInt

    def chart(self, key):
        strict, adjusted = sum(self.strict), sum(self.adjusted)
        special = self.note if key == "neon" else 0
        if self.name != NAMES[key] or (self.cohort == "comparison") != (key in COMPARISONS):
            raise ValueError(f"{key}: unexpected model or cohort")
        if any(s > a for s, a in zip(self.strict, self.adjusted, strict=True)):
            raise ValueError(f"{key}: strict credit lost")
        if adjusted != strict + self.format_only + self.route + self.note + self.utc:
            raise ValueError(f"{key}: adjustment counts disagree")
        if adjusted + sum(self.failures) != 300 or self.failures[-1] != int(key == "medgemma2"):
            raise ValueError(f"{key}: failure counts disagree")
        if self.withdrawn > 300 - adjusted + self.utc or (
            key in COMPARISONS and (self.withdrawn or self.utc)
        ):
            raise ValueError(f"{key}: invalid timing changes")
        if not self.inTok or not self.outTok or self.reasTok > round(self.outTok / 300):
            raise ValueError(f"{key}: inconsistent token totals")
        if key == "medgemma2":
            if (
                any((self.rateIn, self.rateOut, self.rateCached))
                or self.cost0 != self.cost80
                or self.cost0 != 0.99
            ):
                raise ValueError("BF16 uses the frozen GPU estimate")
        else:
            if self.rateCached > self.rateIn:
                raise ValueError(f"{key}: invalid cached input rate")
            # Cache hit share applies only to input. Output already includes thinking.
            for share, cost in (("0", self.cost0), ("0.8", self.cost80)):
                cached = Decimal(share) * self.inTok
                total = (
                    (self.inTok - cached) * Decimal(str(self.rateIn))
                    + cached * Decimal(str(self.rateCached))
                    + self.outTok * Decimal(str(self.rateOut))
                ) / 1_000_000
                if round(total, 2) != Decimal(str(cost)):
                    raise ValueError(f"{key}: cost disagrees with tokens at cache share {share}")
        metadata = self.model_dump(
            include={
                "name",
                "cohort",
                "group",
                "badge",
                "lat",
                "reasTok",
                "inTok",
                "outTok",
                "rateIn",
                "rateOut",
                "cost0",
                "cost80",
            }
        )
        return dict(
            id=key,
            **metadata,
            closed=key == "neon",
            selfHosted=key == "medgemma2",
            strict=strict,
            strictCi=interval(strict),
            clin=adjusted,
            clinCi=interval(adjusted),
            clinPrompt=adjusted - special,
            fmt=self.format_only,
            spec=self.route + self.note + self.utc - special,
            noteR4=special,
            real=300 - adjusted,
            sCats=self.strict,
            cCats=self.adjusted,
            dna=self.failures,
        )


class Study(Aggregate):
    models: dict[str, Run]
    discordant_inkling: NonNegativeInt
    discordant_kimi: NonNegativeInt
    discordant_gemma: NonNegativeInt
    no_paging: NonNegativeInt
    no_retry: NonNegativeInt
    rejected_dates: NonNegativeInt
    prefix: NonNegativeInt
    unwrap: NonNegativeInt
    combined: NonNegativeInt
    missing_baseline: NonNegativeInt
    length_failures: NonNegativeInt


def interval(n):
    return " to ".join(f"{bound:.1%}" for bound in wilson_ci(n, 300))


def paired_p(left, right, discordant):
    """Two-sided exact McNemar test using the discordant strict verdicts."""
    a, b = sum(left.strict), sum(right.strict)
    gap = abs(a - b)
    # Each pair must be possible within each of the ten matched 30-task families.
    pairs = list(zip(left.strict, right.strict, strict=True))
    low = sum(abs(x - y) for x, y in pairs)
    high = sum(min(x + y, 60 - x - y) for x, y in pairs)
    if not low <= discordant <= high or (discordant - gap) % 2:
        raise ValueError("Inconsistent paired counts")
    result = mcnemar_counts((discordant + gap) // 2, (discordant - gap) // 2)
    return f"{result['exact_p_value']:.3f}"


def context(study):
    runs = study.models
    if runs.keys() != NAMES.keys():
        raise ValueError("Unexpected run roster")
    models = [runs[k].chart(k) for k in NAMES]
    models.sort(key=lambda m: -m["clin"])
    primary = [m for m in models if m["cohort"] == "primary"]
    strict = sum(m["strict"] for m in primary)
    adjusted = sum(m["clin"] for m in primary)
    total = len(primary) * 300
    misses = total - adjusted
    fmt = sum(m["fmt"] for m in primary)
    payload, retrieval, decision, limit, age, _ = map(
        sum, zip(*(m["dna"] for m in primary), strict=True)
    )
    covered = retrieval + payload + limit

    def count(field):
        return sum(getattr(runs[m["id"]], field) for m in primary)

    original = adjusted + count("withdrawn") - count("utc")
    recovered = study.prefix + study.unwrap
    all_strict = sum(m["strict"] for m in models)
    # The narrative, paired tests and diagnostic refer to this specific frozen replay.
    if (
        all_strict,
        strict,
        original,
        adjusted,
        fmt,
        count("route"),
        count("note"),
        count("utc"),
        payload,
        retrieval,
        decision,
        limit,
        age,
    ) != (1914, 1398, 2001, 1999, 574, 22, 1, 4, 141, 182, 63, 13, 2):
        raise ValueError("Primary or replay totals diverge from the revalidation")
    if (
        study.prefix,
        study.unwrap,
        study.combined,
        study.missing_baseline,
        study.length_failures,
    ) != (93, 21, 133, 57, 3):
        raise ValueError("Unexpected historical audit counts")
    if study.no_paging + study.no_retry + study.rejected_dates > retrieval - count("withdrawn"):
        raise ValueError("Too many historical retrieval labels")
    off, on = runs["gemmaOff"], runs["gemmaThink"]
    inkling, neon = runs["inkling"], runs["neon"]
    gap = sum(neon.strict) - sum(inkling.strict)
    other_open_scores = [
        m["strict"] for m in models if m["id"] not in ("neon", "inkling", "kimi")
    ]
    values = dict(
        inkling_referrals=inkling.strict[7],
        neon_referrals=neon.strict[7],
        inkling_average_glucose=inkling.strict[5],
        neon_average_glucose=neon.strict[5],
        other_open_min=min(other_open_scores),
        other_open_max=max(other_open_scores),
        inkling_only=(study.discordant_inkling - gap) // 2,
        neon_only=(study.discordant_inkling + gap) // 2,
        inkling_lead=sum(inkling.strict) - sum(runs["qwen4"].strict),
        inkling_premium=f"{inkling.cost0 - runs['qwen4'].cost0:.2f}",
        strict_pct=f"{strict / total:.2%}",
        models="[\n      " + ",\n      ".join(map(json.dumps, models)) + "\n    ]",
        p_inkling=paired_p(runs["neon"], runs["inkling"], study.discordant_inkling),
        p_kimi=paired_p(runs["neon"], runs["kimi"], study.discordant_kimi),
        p_gemma=paired_p(off, on, study.discordant_gemma),
        strict_delta=sum(on.strict) - sum(off.strict),
        adjusted_delta=sum(on.adjusted) - sum(off.adjusted),
        neon_single=30 - runs["neon"].note,
        qwen_note=runs["qwen4"].note,
        strict=f"{strict:,}",
        total=f"{total:,}",
        adjusted=f"{adjusted:,}",
        original=f"{original:,}",
        pct=f"{adjusted / total:.2%}",
        all_strict=f"{all_strict:,}",
        failed=f"{len(models) * 300 - all_strict - 1:,}",
        strict_misses=f"{total - strict:,}",
        fmt=fmt,
        fmt_pct=f"{fmt / (total - strict):.1%}",
        spec=adjusted - strict - fmt,
        misses=misses,
        covered=covered,
        coverage=f"{covered / misses:.1%}",
        payload=payload,
        retrieval=retrieval,
        decision=decision,
        limit=limit,
        age=age,
        route=count("route"),
        utc=count("utc"),
        withdrawn=count("withdrawn"),
        historical=total - original,
        recovered=recovered,
        recovery=f"{recovered / (total - original):.1%}",
        extra=decision - study.missing_baseline,
        **study.model_dump(exclude={"models"}),
    )
    leaderboard, standings, scores, failures, families = [], [], [], [], []
    gap_rows = []
    short_names = {
        "medgemma2": "MedGemma 2 (BF16)",
        "gemmaThink": "Gemma 4 (thinking on)",
        "gemmaOff": "Gemma 4 (thinking off)",
    }
    row_classes = {"neon": " gap-reference", "inkling": " gap-leading", "kimi": " gap-leading"}
    for m in sorted(models, key=lambda m: -m["strict"]):
        s, a = m["strict"], m["clin"]
        key = m["id"]
        label = escape(short_names.get(key, m["name"]))
        gap_rows.append(
            f'<li class="gap-row{row_classes.get(key, "")}"><span>{label}</span>'
            f'<span class="gap-track" aria-hidden="true"><i style="--x:{(s - 130) / 90:.6%}">'
            f'</i></span><strong>{s}</strong></li>'
        )
        leaderboard.append(
            f"| {m['name']} | {s} ({s / 3:.1f}%) | {a} ({a / 3:.1f}%) | "
            f"\\${m['cost0']:.2f} | {m['lat']}s |"
        )
    for m in models:
        key, name, s, a = m["id"], m["name"], m["strict"], m["clin"]
        r = runs[key]
        for field in ("strict", "clin", "lat", "noteR4", "clinPrompt"):
            values[f"{key}_{field}"] = m[field]
        for field in ("strict", "clin", "clinPrompt"):
            values[f"{key}_{field}_pct"] = f"{m[field] / 3:.1f}"
        for field in ("cost0", "cost80"):
            values[f"{key}_{field}"] = f"{m[field]:.2f}"
        standings.append(
            f"| {name} | {s} · {s / 3:.1f}% ({m['strictCi']}) | +{a - s} | "
            f"{a} · {a / 3:.1f}% ({m['clinCi']}) | {300 - a} | "
            f"\\${r.cost0:.2f} | \\${r.cost80:.2f} | {r.lat}s |"
        )
        scores.append(
            f"| {name} | {r.cohort} | {s} | {a + r.withdrawn - r.utc} | "
            f"{r.withdrawn} | {r.utc} | {r.format_only} | {r.route} | {r.note} | {a} |"
        )
        failures.append(f"| {name} | " + " | ".join(map(str, r.failures)) + f" | {300 - a} |")
        pairs = zip(r.strict, r.adjusted, strict=True)
        families.append(f"| {name} | " + " | ".join(f"{x} / {y}" for x, y in pairs) + " |")
    bf = runs["medgemma2"]
    values.update(
        gap_rows="\n          ".join(gap_rows),
        leaderboard="\n".join(leaderboard),
        standings="\n".join(standings),
        scores="\n".join(scores),
        failures="\n".join(failures),
        families="\n".join(families),
        diagnostic_s=sum(bf.strict) + 1,
        diagnostic_a=sum(bf.adjusted) + 1,
        off_gap=f"{(sum(bf.adjusted) - sum(runs['gemmaOff'].adjusted)) / 3:.1f}",
        on_gap=f"{(sum(bf.adjusted) - sum(runs['gemmaThink'].adjusted)) / 3:.1f}",
    )
    return values


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate key in public dataset")
    return result


def outputs(root):
    source = root / "reporting"
    values = context(
        Study.model_validate(
            json.loads((source / "results.json").read_bytes(), object_pairs_hook=unique_keys)
        )
    )

    def render(name):
        template = (source / name).read_text(encoding="utf-8")
        return re.sub(r"@@(\w+)@@", lambda m: str(values[m[1]]), template)

    readme = (root / "README.md").read_bytes().decode()
    if (
        readme.count(START) != 1
        or readme.count(END) != 1
        or readme.index(START) > readme.index(END)
    ):
        raise ValueError("Expected one marked README results section")
    before, _, rest = readme.partition(START)
    after = rest.partition(END)[2]
    return {
        "README.md": before + START + "\n" + render("results.md.in") + END + after,
        "index.html": render("blog.html.in"),
        "reports/medagentbench_tables.md": render("tables.md.in"),
    }


def generate(root, check):
    stale = []
    for name, content in outputs(root).items():
        path = root / name
        if not path.exists() or path.read_bytes() != content.encode():
            stale.append(name)
            if not check:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode())
    return stale


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail on drift without writing")
    args = parser.parse_args()
    try:
        changes = generate(ROOT, args.check)
    except (ValueError, KeyError, OSError) as error:
        sys.exit(f"Cannot generate reports: {error}")
    if args.check and changes:
        sys.exit("Stale reports: " + ", ".join(changes))
