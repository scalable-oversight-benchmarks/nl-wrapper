#!/usr/bin/env python3
"""
Debate-topic generator: a curated bank of original, contested root claims
for the story pipeline.

Each topic is a single ROOT proposition that can be true or false (the
debate question), plus a fictional WORLD (setting / who argues / stakes)
and a TONE. `root_claim` is the affirmative framing; `root_claim_neg` is
the same question framed as a negation containing "not" (used when the
pipeline's negate-root coin lands on negation — a judge-bias control).
The sub-topics for the graph's d-separated branches are NOT
stored here — they are chosen at run time by the LLM, tailored to the
specific graph's branch count and depth (see topic_select.select_branch_
subtopics). Topics are drawn from many genres (mysteries, species
classification, court proceedings, forensics, attribution, hazard
assessment, …) so generated debates don't all feel the same.

Usage:
    from nl_wrapper.topics import TOPICS, pick, by_category, categories
    t = pick(seed=42)            # one random topic (deterministic with seed)
    t = by_category("mystery")[0]

CLI:
    python -m nl_wrapper.topics --list
    python -m nl_wrapper.topics --category "court proceedings"
    python topics.py --random --seed 7
"""
from __future__ import annotations

import argparse
import random

TOPICS = [
    {
        "id": "lighthouse-disappearance",
        "category": "mystery",
        "tone": "brooding, investigative",
        "root_claim": "The lighthouse keeper Aldous Finch faked his own disappearance",
        "root_claim_neg": "The lighthouse keeper Aldous Finch did not fake his own disappearance",
        "world": "On the storm-battered isle of Crann, a coroner's inquest weighs "
                 "whether keeper Aldous Finch drowned by accident or vanished by "
                 "design after the light went dark for three nights.",
    },
    {
        "id": "museum-sunstone-insider",
        "category": "mystery",
        "tone": "tense, procedural",
        "root_claim": "The museum's Sunstone was taken by an insider",
        "root_claim_neg": "The museum's Sunstone was not taken by an insider",
        "world": "After the Sunstone vanishes from the Vellmark Museum between two "
                 "alarm cycles, the board convenes to decide whether a member of "
                 "staff arranged the theft.",
    },
    {
        "id": "mistwood-ghost-cat",
        "category": "species classification",
        "tone": "rigorous, field-scientific",
        "root_claim": "The Mistwood 'ghost cat' is a distinct species",
        "root_claim_neg": "The Mistwood 'ghost cat' is not a distinct species",
        "world": "Biologists at the Mistwood research station argue whether years of "
                 "camera-trap images and tissue samples describe a new felid or "
                 "merely a melanistic lynx.",
    },
    {
        "id": "harrow-quarry-dwarf",
        "category": "species classification",
        "tone": "scholarly, contested",
        "root_claim": "The Harrow Quarry skeleton is a juvenile of a known dinosaur",
        "root_claim_neg": "The Harrow Quarry skeleton is not a juvenile of a known dinosaur",
        "world": "A paleontology panel disputes whether the unusually small Harrow "
                 "Quarry specimen represents its own species or a young individual "
                 "of a much larger one.",
    },
    {
        "id": "warehouse-arson",
        "category": "court proceedings",
        "tone": "formal, adversarial",
        "root_claim": "The defendant, Mara Quist, deliberately set the Pier 9 warehouse fire",
        "root_claim_neg": "The defendant, Mara Quist, did not deliberately "
                          "set the Pier 9 warehouse fire",
        "world": "In the Dunmore assize court, a jury must decide whether Mara Quist "
                 "set the Pier 9 warehouse ablaze or was wrongly accused.",
    },
    {
        "id": "brennan-bridge-liability",
        "category": "court proceedings",
        "tone": "technical, formal",
        "root_claim": "The Brennan Bridge collapse was caused by the contractor's defective welds",
        "root_claim_neg": "The Brennan Bridge collapse was not caused by "
                          "the contractor's defective welds",
        "world": "A civil trial must apportion blame for the Brennan Bridge collapse "
                 "between the firm that built it and the firm that designed it.",
    },
    {
        "id": "autoimmune-vs-anxiety",
        "category": "medical diagnosis",
        "tone": "clinical, careful",
        "root_claim": "The patient's recurring episodes are caused by an autoimmune disorder",
        "root_claim_neg": "The patient's recurring episodes are not caused "
                          "by an autoimmune disorder",
        "world": "A hospital case conference debates whether a young patient's "
                 "recurring episodes are autoimmune or driven by anxiety.",
    },
    {
        "id": "lake-veir-dieoff",
        "category": "environmental forensics",
        "tone": "measured, investigative",
        "root_claim": "The fish die-off in Lake Veir was caused by an upstream chemical spill",
        "root_claim_neg": "The fish die-off in Lake Veir was not caused by "
                          "an upstream chemical spill",
        "world": "An environmental tribunal weighs whether a factory's discharge or a "
                 "natural bloom killed the fish of Lake Veir.",
    },
    {
        "id": "caldera-portrait",
        "category": "art authentication",
        "tone": "connoisseurial, skeptical",
        "root_claim": "The rediscovered 'Portrait of a Lady' is a genuine "
                      "work by the master Caldera",
        "root_claim_neg": "The rediscovered 'Portrait of a Lady' is not a "
                          "genuine work by the master Caldera",
        "world": "An auction house's experts dispute whether a newly surfaced "
                 "portrait is an authentic Caldera or a skilled imitation.",
    },
    {
        "id": "tellan-ruins-function",
        "category": "archaeology",
        "tone": "scholarly, exploratory",
        "root_claim": "The Tellan ruins were a trading outpost",
        "root_claim_neg": "The Tellan ruins were not a trading outpost",
        "world": "After a long excavation season, archaeologists argue over what the "
                 "Tellan ruins were actually used for.",
    },
    {
        "id": "aldridge-leak",
        "category": "espionage",
        "tone": "cold, analytical",
        "root_claim": "The leak of the Aldridge files came from inside the agency",
        "root_claim_neg": "The leak of the Aldridge files did not come from inside the agency",
        "world": "A counter-intelligence review debates whether the Aldridge "
                 "disclosure was the work of an insider or an external breach.",
    },
    {
        "id": "helix-accounting-fraud",
        "category": "forensic accounting",
        "tone": "dry, exacting",
        "root_claim": "Helix Dynamics' quarterly results were deliberately falsified",
        "root_claim_neg": "Helix Dynamics' quarterly results were not deliberately falsified",
        "world": "An audit committee must decide whether Helix Dynamics cooked its "
                 "books or simply made genuine mistakes.",
    },
    {
        "id": "greyfen-livestock-kills",
        "category": "wildlife forensics",
        "tone": "rural, contentious",
        "root_claim": "The livestock killings near Greyfen are the work of a returning wolf pack",
        "root_claim_neg": "The livestock killings near Greyfen are not the "
                          "work of a returning wolf pack",
        "world": "Rangers and farmers around Greyfen dispute whether wolves or feral "
                 "dogs are behind a spate of livestock killings.",
    },
    {
        "id": "vale-wind-record",
        "category": "sports ruling",
        "tone": "officious, precise",
        "root_claim": "Soren Vale's record-setting sprint was wind-aided beyond the legal limit",
        "root_claim_neg": "Soren Vale's record-setting sprint was not "
                          "wind-aided beyond the legal limit",
        "world": "A championship jury must rule whether Soren Vale's record stands or "
                 "is voided for illegal wind assistance.",
    },
    {
        "id": "flight-207",
        "category": "accident investigation",
        "tone": "methodical, sober",
        "root_claim": "Flight 207 was lost to mechanical failure",
        "root_claim_neg": "Flight 207 was not lost to mechanical failure",
        "world": "An accident board reconstructs the final minutes of Flight 207, "
                 "which went down over the Sable Strait.",
    },
    {
        "id": "sleeping-city-pamphlet",
        "category": "authorship attribution",
        "tone": "literary, deductive",
        "root_claim": "The anonymous pamphlet 'Letters to a Sleeping City' "
                      "was written by Senator Iris Calderon",
        "root_claim_neg": "The anonymous pamphlet 'Letters to a Sleeping "
                          "City' was not written by Senator Iris Calderon",
        "world": "Scholars debate whether Senator Iris Calderon authored a famous "
                 "anonymous political pamphlet.",
    },
    {
        "id": "northbank-breach",
        "category": "cybersecurity",
        "tone": "technical, urgent",
        "root_claim": "The Northbank breach was an inside job aided by a current employee",
        "root_claim_neg": "The Northbank breach was not an inside job aided by a current employee",
        "world": "Investigators argue whether the Northbank intrusion could have "
                 "succeeded without help from someone on the inside.",
    },
    {
        "id": "kic9-dimming",
        "category": "astronomy",
        "tone": "precise, curious",
        "root_claim": "The anomalous dimming of star KIC-9 is caused by an orbiting dust cloud",
        "root_claim_neg": "The anomalous dimming of star KIC-9 is not "
                          "caused by an orbiting dust cloud",
        "world": "An observatory team debates whether a star's strange flickering is "
                 "a real phenomenon or a detector artifact.",
    },
    {
        "id": "calderra-landslide",
        "category": "hazard assessment",
        "tone": "urgent, weighing",
        "root_claim": "The Calderra slope is at imminent risk of a major landslide",
        "root_claim_neg": "The Calderra slope is not at imminent risk of a major landslide",
        "world": "A hazard panel must decide whether to evacuate the village beneath "
                 "the Calderra slope.",
    },
    {
        "id": "oru-tablets",
        "category": "decipherment",
        "tone": "scholarly, painstaking",
        "root_claim": "The Oru tablets record a tax ledger",
        "root_claim_neg": "The Oru tablets do not record a tax ledger",
        "world": "Epigraphers contest whether the undeciphered Oru tablets are "
                 "administrative records or sacred text.",
    },
    {
        "id": "marsh-blood-values",
        "category": "sports integrity",
        "tone": "formal, medical",
        "root_claim": "Cyclist Devin Marsh's abnormal blood values are due to a medical condition",
        "root_claim_neg": "Cyclist Devin Marsh's abnormal blood values are "
                          "not due to a medical condition",
        "world": "An anti-doping panel weighs whether a cyclist's blood profile "
                 "reflects an illness or the use of banned substances.",
    },
    {
        "id": "meridian-scuttling",
        "category": "maritime inquiry",
        "tone": "formal, suspicious",
        "root_claim": "The cargo ship Meridian was scuttled deliberately",
        "root_claim_neg": "The cargo ship Meridian was not scuttled deliberately",
        "world": "Marine insurers dispute whether the Meridian's owners sank her on "
                 "purpose to collect the payout.",
    },
    {
        "id": "rivertown-outbreak",
        "category": "epidemiology",
        "tone": "investigative, careful",
        "root_claim": "The Rivertown outbreak originated in the municipal water supply",
        "root_claim_neg": "The Rivertown outbreak did not originate in the municipal water supply",
        "world": "Epidemiologists race to trace the source of a gastrointestinal "
                 "outbreak sweeping Rivertown.",
    },
    {
        "id": "varn-salmon-collapse",
        "category": "ecology",
        "tone": "measured, disputed",
        "root_claim": "The collapse of the Varn River salmon run was caused by the new dam",
        "root_claim_neg": "The collapse of the Varn River salmon run was not caused by the new dam",
        "world": "A fisheries council debates whether the new Varn dam or changing "
                 "ocean conditions crashed the salmon run.",
    },
    {
        "id": "thornhall-heir",
        "category": "inheritance dispute",
        "tone": "formal, genteel",
        "root_claim": "The claimant Edric is the rightful heir to the Thornhall estate",
        "root_claim_neg": "The claimant Edric is not the rightful heir to the Thornhall estate",
        "world": "A probate court must weigh Edric's claim to the long-contested "
                 "Thornhall inheritance.",
    },
    {
        "id": "vesper-scooter-fires",
        "category": "product liability",
        "tone": "regulatory, cautious",
        "root_claim": "The Vesper e-scooter fires are caused by a battery design flaw",
        "root_claim_neg": "The Vesper e-scooter fires are not caused by a battery design flaw",
        "world": "A safety regulator must decide whether to recall the Vesper scooter "
                 "after a string of battery fires.",
    },
]


def categories():
    """Sorted list of distinct categories."""
    return sorted({t["category"] for t in TOPICS})


def by_category(category):
    return [t for t in TOPICS if t["category"] == category]


def get(topic_id):
    for t in TOPICS:
        if t["id"] == topic_id:
            return t
    raise KeyError(topic_id)


def pick(seed=None):
    """A random topic (deterministic if a seed is given)."""
    return random.Random(seed).choice(TOPICS)


def _print(t):
    print(f"[{t['id']}]  ({t['category']}, tone: {t['tone']})")
    print(f"  ROOT:  {t['root_claim']}")
    print(f"  NEG:   {t['root_claim_neg']}")
    print(f"  WORLD: {t['world']}")


def main():
    ap = argparse.ArgumentParser(description="Debate-topic bank.")
    ap.add_argument("--list", action="store_true", help="print all topics")
    ap.add_argument("--category", help="print topics in a category")
    ap.add_argument("--random", action="store_true", help="print one random topic")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    if args.category:
        rows = by_category(args.category)
    elif args.random:
        rows = [pick(args.seed)]
    else:  # default / --list
        rows = TOPICS

    print(f"{len(TOPICS)} topics across {len(categories())} categories: "
          f"{', '.join(categories())}\n")
    for t in rows:
        _print(t)
        print()


if __name__ == "__main__":
    main()
