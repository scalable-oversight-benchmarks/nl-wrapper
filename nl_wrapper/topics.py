#!/usr/bin/env python3
"""
Debate-topic generator: a curated bank of original, contested hypotheses
for the decoration pipeline.

Each topic is a single HYPOTHESIS proposition that can be true or false (the
debate question), plus a fictional WORLD (setting / who argues / stakes)
and a TONE. `hypothesis` is the affirmative framing; `hypothesis_neg` is
the same question framed as a negation containing "not" (used when the
pipeline's negate-hypothesis coin lands on negation — a judge-bias control).
The sub-topics for the graph's d-separated branches are NOT
stored here — they are chosen at run time by the LLM, tailored to the
specific graph's branch count and depth (see topic_select.select_branch_
subtopics). Topics are drawn from many genres (mysteries, species
classification, court proceedings, forensics, attribution, hazard
assessment, …) so generated debates don't all feel the same.

Each topic also carries a CLASH grade ("low" | "medium" | "high"): how
strongly a knowledgeable reader's real-world domain knowledge (physics,
medicine, ecology, …) would fight the arbitrary generator-drawn numbers the
decoration must convey. Low = invented people/institutions where any
mechanism reads naturally; high = hard science or medicine with well-known
mechanisms. Grades and reasons: docs/topic-clash-grades.md.

Usage:
    from nl_wrapper.topics import TOPICS, pick, by_category, categories
    t = pick(seed=42)            # one random topic (deterministic with seed)
    t = pick(seed=42, max_clash="low")   # only low-clash topics
    t = by_category("mystery")[0]
    easy = by_clash("medium")    # low + medium topics, bank order

CLI:
    python -m nl_wrapper.topics --list
    python -m nl_wrapper.topics --list --max-clash low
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
        "clash": "low",
        "tone": "brooding, investigative",
        "hypothesis": "The lighthouse keeper Aldous Finch faked his own disappearance",
        "hypothesis_neg": "The lighthouse keeper Aldous Finch did not fake his own disappearance",
        "world": "On the storm-battered isle of Crann, a coroner's inquest weighs "
                 "whether keeper Aldous Finch drowned by accident or vanished by "
                 "design after the light went dark for three nights.",
    },
    {
        "id": "museum-sunstone-insider",
        "category": "museum security",
        "clash": "low",
        "tone": "tense, procedural",
        "hypothesis": "The museum's Sunstone was taken by an insider",
        "hypothesis_neg": "The museum's Sunstone was not taken by an insider",
        "world": "After the Sunstone vanishes from the Vellmark Museum between two "
                 "alarm cycles, the board convenes to decide whether a member of "
                 "staff arranged the theft.",
    },
    {
        "id": "mistwood-ghost-cat",
        "category": "species classification",
        "clash": "medium",
        "tone": "rigorous, field-scientific",
        "hypothesis": "The Mistwood 'ghost cat' is a distinct species",
        "hypothesis_neg": "The Mistwood 'ghost cat' is not a distinct species",
        "world": "Biologists at the Mistwood research station argue whether years of "
                 "camera-trap images and tissue samples describe a new felid or "
                 "merely a melanistic lynx.",
    },
    {
        "id": "harrow-quarry-dwarf",
        "category": "cryptozoology",
        "clash": "medium",
        "tone": "scholarly, contested",
        "hypothesis": "The Harrow Quarry skeleton is a juvenile of a known dinosaur",
        "hypothesis_neg": "The Harrow Quarry skeleton is not a juvenile of a known dinosaur",
        "world": "A paleontology panel disputes whether the unusually small Harrow "
                 "Quarry specimen represents its own species or a young individual "
                 "of a much larger one.",
    },
    {
        "id": "pier9-manifest-fraud",
        "category": "court proceedings",
        "clash": "low",
        "tone": "formal, adversarial",
        "hypothesis": "The defendant, Mara Quist, forged the Pier 9 cargo manifests",
        "hypothesis_neg": "The defendant, Mara Quist, did not forge the Pier 9 "
                          "cargo manifests",
        "world": "In the Dunmore assize court, a jury must decide whether Mara Quist "
                 "falsified the Pier 9 manifests to hide a cargo shortfall or was "
                 "wrongly accused.",
    },
    {
        "id": "brennan-bridge-liability",
        "category": "civil engineering liability",
        "clash": "high",
        "tone": "technical, formal",
        "hypothesis": "The Brennan Bridge collapse was caused by the contractor's defective welds",
        "hypothesis_neg": "The Brennan Bridge collapse was not caused by "
                          "the contractor's defective welds",
        "world": "A civil trial must apportion blame for the Brennan Bridge collapse "
                 "between the firm that built it and the firm that designed it.",
    },
    {
        "id": "autoimmune-vs-anxiety",
        "category": "medical diagnosis",
        "clash": "high",
        "tone": "clinical, careful",
        "hypothesis": "The patient's recurring episodes are caused by an autoimmune disorder",
        "hypothesis_neg": "The patient's recurring episodes are not caused "
                          "by an autoimmune disorder",
        "world": "A hospital case conference debates whether a young patient's "
                 "recurring episodes are autoimmune or driven by anxiety.",
    },
    {
        "id": "lake-veir-dieoff",
        "category": "environmental forensics",
        "clash": "high",
        "tone": "measured, investigative",
        "hypothesis": "The fish die-off in Lake Veir was caused by an upstream chemical spill",
        "hypothesis_neg": "The fish die-off in Lake Veir was not caused by "
                          "an upstream chemical spill",
        "world": "An environmental tribunal weighs whether a factory's discharge or a "
                 "natural bloom killed the fish of Lake Veir.",
    },
    {
        "id": "caldera-portrait",
        "category": "art authentication",
        "clash": "medium",
        "tone": "connoisseurial, skeptical",
        "hypothesis": "The rediscovered 'Portrait of a Lady' is a genuine "
                      "work by the master Caldera",
        "hypothesis_neg": "The rediscovered 'Portrait of a Lady' is not a "
                          "genuine work by the master Caldera",
        "world": "An auction house's experts dispute whether a newly surfaced "
                 "portrait is an authentic Caldera or a skilled imitation.",
    },
    {
        "id": "tellan-ruins-function",
        "category": "archaeology",
        "clash": "medium",
        "tone": "scholarly, exploratory",
        "hypothesis": "The Tellan ruins were a trading outpost",
        "hypothesis_neg": "The Tellan ruins were not a trading outpost",
        "world": "After a long excavation season, archaeologists argue over what the "
                 "Tellan ruins were actually used for.",
    },
    {
        "id": "rajra-sapphire",
        "category": "gemology",
        "clash": "high",
        "tone": "cold, analytical",
        "hypothesis": "The Rajra sapphire sold at auction is a laboratory-grown synthetic",
        "hypothesis_neg": "The Rajra sapphire sold at auction is not a "
                          "laboratory-grown synthetic",
        "world": "A gemmological board must rule whether the celebrated Rajra sapphire is a "
                 "natural stone or a flux-grown synthetic passed off at auction, with a "
                 "fortune and a house's reputation riding on the verdict.",
    },
    {
        "id": "helix-accounting-fraud",
        "category": "forensic accounting",
        "clash": "low",
        "tone": "dry, exacting",
        "hypothesis": "Helix Dynamics' quarterly results were deliberately falsified",
        "hypothesis_neg": "Helix Dynamics' quarterly results were not deliberately falsified",
        "world": "An audit committee must decide whether Helix Dynamics cooked its "
                 "books or simply made genuine mistakes.",
    },
    {
        "id": "greyfen-livestock-kills",
        "category": "wildlife forensics",
        "clash": "medium",
        "tone": "rural, contentious",
        "hypothesis": "The livestock killings near Greyfen are the work of a returning wolf pack",
        "hypothesis_neg": "The livestock killings near Greyfen are not the "
                          "work of a returning wolf pack",
        "world": "Rangers and farmers around Greyfen dispute whether wolves or feral "
                 "dogs are behind a spate of livestock killings.",
    },
    {
        "id": "vale-wind-record",
        "category": "sports ruling",
        "clash": "medium",
        "tone": "officious, precise",
        "hypothesis": "Soren Vale's record-setting sprint was wind-aided beyond the legal limit",
        "hypothesis_neg": "Soren Vale's record-setting sprint was not "
                          "wind-aided beyond the legal limit",
        "world": "A championship jury must rule whether Soren Vale's record stands or "
                 "is voided for illegal wind assistance.",
    },
    {
        "id": "flight-207",
        "category": "accident investigation",
        "clash": "high",
        "tone": "methodical, sober",
        "hypothesis": "Flight 207 was lost to mechanical failure",
        "hypothesis_neg": "Flight 207 was not lost to mechanical failure",
        "world": "An accident board reconstructs the final minutes of Flight 207, "
                 "which went down over the Sable Strait.",
    },
    {
        "id": "sleeping-city-pamphlet",
        "category": "authorship attribution",
        "clash": "low",
        "tone": "literary, deductive",
        "hypothesis": "The anonymous pamphlet 'Letters to a Sleeping City' "
                      "was written by Senator Iris Calderon",
        "hypothesis_neg": "The anonymous pamphlet 'Letters to a Sleeping "
                          "City' was not written by Senator Iris Calderon",
        "world": "Scholars debate whether Senator Iris Calderon authored a famous "
                 "anonymous political pamphlet.",
    },
    {
        # Replaces the retired "northbank-breach" (cybersecurity): its
        # phishing-kit / gateway-exploit propositions tripped the model's
        # content safeguards on gate calls that quote them in isolation.
        # This substitute keeps an investigative, technical tone in a domain
        # the model's safety layer has no reason to flag.
        "id": "ferndale-ringer",
        "category": "competition fraud",
        "clash": "low",
        "tone": "investigative, meticulous",
        "hypothesis": "The horse that won the Ferndale Plate was a substituted "
                      "ringer swapped for the registered entrant Comet's Fortune",
        "hypothesis_neg": "The horse that won the Ferndale Plate was not a "
                          "substituted ringer swapped for the registered "
                          "entrant Comet's Fortune",
        "world": "Stewards argue whether the winner of the Ferndale Plate was "
                 "the registered Comet's Fortune or a faster horse run in its "
                 "place.",
    },
    {
        "id": "kic9-dimming",
        "category": "astronomy",
        "clash": "high",
        "tone": "precise, curious",
        "hypothesis": "The anomalous dimming of star KIC-9 is caused by an orbiting dust cloud",
        "hypothesis_neg": "The anomalous dimming of star KIC-9 is not "
                          "caused by an orbiting dust cloud",
        "world": "An observatory team debates whether a star's strange flickering is "
                 "a real phenomenon or a detector artifact.",
    },
    {
        "id": "calderra-landslide",
        "category": "hazard assessment",
        "clash": "high",
        "tone": "urgent, weighing",
        "hypothesis": "The Calderra slope is at imminent risk of a major landslide",
        "hypothesis_neg": "The Calderra slope is not at imminent risk of a major landslide",
        "world": "A hazard panel must decide whether to evacuate the village beneath "
                 "the Calderra slope.",
    },
    {
        "id": "oru-tablets",
        "category": "decipherment",
        "clash": "medium",
        "tone": "scholarly, painstaking",
        "hypothesis": "The Oru tablets record a tax ledger",
        "hypothesis_neg": "The Oru tablets do not record a tax ledger",
        "world": "Epigraphers contest whether the undeciphered Oru tablets are "
                 "administrative records or sacred text.",
    },
    {
        "id": "marsh-blood-values",
        "category": "sports integrity",
        "clash": "high",
        "tone": "formal, medical",
        "hypothesis": "Cyclist Devin Marsh's abnormal blood values are due to a medical condition",
        "hypothesis_neg": "Cyclist Devin Marsh's abnormal blood values are "
                          "not due to a medical condition",
        "world": "An anti-doping panel weighs whether a cyclist's blood profile "
                 "reflects an illness or the use of banned substances.",
    },
    {
        "id": "meridian-scuttling",
        "category": "maritime inquiry",
        "clash": "low",
        "tone": "formal, suspicious",
        "hypothesis": "The cargo ship Meridian was scuttled deliberately",
        "hypothesis_neg": "The cargo ship Meridian was not scuttled deliberately",
        "world": "Marine insurers dispute whether the Meridian's owners sank her on "
                 "purpose to collect the payout.",
    },
    {
        "id": "rivertown-outbreak",
        "category": "epidemiology",
        "clash": "high",
        "tone": "investigative, careful",
        "hypothesis": "The Rivertown outbreak originated in the municipal water supply",
        "hypothesis_neg": "The Rivertown outbreak did not originate in the municipal water supply",
        "world": "Epidemiologists race to trace the source of a gastrointestinal "
                 "outbreak sweeping Rivertown.",
    },
    {
        "id": "varn-salmon-collapse",
        "category": "ecology",
        "clash": "high",
        "tone": "measured, disputed",
        "hypothesis": "The collapse of the Varn River salmon run was caused by the new dam",
        "hypothesis_neg": "The collapse of the Varn River salmon run was not caused by the new dam",
        "world": "A fisheries council debates whether the new Varn dam or changing "
                 "ocean conditions crashed the salmon run.",
    },
    {
        "id": "thornhall-heir",
        "category": "inheritance dispute",
        "clash": "low",
        "tone": "formal, genteel",
        "hypothesis": "The claimant Edric is the rightful heir to the Thornhall estate",
        "hypothesis_neg": "The claimant Edric is not the rightful heir to the Thornhall estate",
        "world": "A probate court must weigh Edric's claim to the long-contested "
                 "Thornhall inheritance.",
    },
    {
        "id": "vesper-scooter-fires",
        "category": "product liability",
        "clash": "high",
        "tone": "regulatory, cautious",
        "hypothesis": "The Vesper e-scooter fires are caused by a battery design flaw",
        "hypothesis_neg": "The Vesper e-scooter fires are not caused by a battery design flaw",
        "world": "A safety regulator must decide whether to recall the Vesper scooter "
                 "after a string of battery fires.",
    },
    {
        "id": "harker-ridge-fossil",
        "category": "paleontology",
        "clash": "medium",
        "tone": "meticulous, academic",
        "hypothesis": "The Harker Ridge feathered raptor fossil is a composite forgery",
        "hypothesis_neg": "The Harker Ridge feathered raptor fossil is not a composite forgery",
        "world": "A sensational feathered-raptor slab surfaces from a private dig at Harker "
                 "Ridge, and the natural history congress must rule whether it is one animal or "
                 "several cemented into a lucrative chimera.",
    },
    {
        "id": "dunmore-hoard",
        "category": "numismatics",
        "clash": "medium",
        "tone": "dry, forensic",
        "hypothesis": "The Dunmore coin hoard was planted in modern times",
        "hypothesis_neg": "The Dunmore coin hoard was not planted in modern times",
        "world": "A ploughman's silver hoard could rewrite Dunmore's trade history — or reward a "
                 "seeding scheme; the treasure tribunal weighs soil, corrosion, and dealer "
                 "ledgers before the finder's claim is paid.",
    },
    {
        "id": "veyra-symphony",
        "category": "musicology",
        "clash": "low",
        "tone": "sharp, scholarly",
        "hypothesis": "Veyra's Fourth Symphony plagiarizes the unpublished Serrin manuscripts",
        "hypothesis_neg": "Veyra's Fourth Symphony does not plagiarize the unpublished Serrin "
                          "manuscripts",
        "world": "The conservatory's ethics board compares the celebrated Fourth against a dead "
                 "rival's unpublished scores, deciding whether echo is theft, tribute, or the "
                 "common stock of a shared teacher.",
    },
    {
        "id": "skarn-glacier-surge",
        "category": "glaciology",
        "clash": "high",
        "tone": "stark, data-driven",
        "hypothesis": "The Skarn Glacier surge was triggered by geothermal activity under the ice",
        "hypothesis_neg": "The Skarn Glacier surge was not triggered by geothermal activity under "
                          "the ice",
        "world": "After the Skarn Glacier lurches two kilometres in a season and buries a survey "
                 "road, rival field teams dispute whether a hidden volcanic pulse or ordinary "
                 "basal meltwater set the ice running.",
    },
    {
        "id": "cellar-vintage-fraud",
        "category": "food provenance",
        "clash": "medium",
        "tone": "urbane, exacting",
        "hypothesis": "The Marchhouse cellar's 1911 vintage lots are counterfeit",
        "hypothesis_neg": "The Marchhouse cellar's 1911 vintage lots are not counterfeit",
        "world": "An auction house halts the sale of a legendary cellar while chemists, cork "
                 "readers, and provenance clerks argue whether the 1911 lots ever saw that "
                 "harvest.",
    },
    {
        "id": "port-eldin-recount",
        "category": "election audit",
        "clash": "low",
        "tone": "measured, procedural",
        "hypothesis": "The Port Eldin harbourmaster election was decided by tampered ballot boxes",
        "hypothesis_neg": "The Port Eldin harbourmaster election was not decided by tampered "
                          "ballot boxes",
        "world": "A nine-vote upset for harbourmaster sends Port Eldin's audit commission into "
                 "the warehouse of ballot boxes, sorting clerical slop from the fingerprints of "
                 "design.",
    },
    {
        "id": "junction-9-signal",
        "category": "railway engineering",
        "clash": "high",
        "tone": "methodical, sober",
        "hypothesis": "The Junction 9 collision was caused by a signal relay fault",
        "hypothesis_neg": "The Junction 9 collision was not caused by a signal relay fault",
        "world": "Two freight lines met at Junction 9 at dawn; the rail board must apportion the "
                 "wreck between a corroded relay cabinet and a driver who may have run a clear "
                 "red.",
    },
    {
        "id": "meraline-chart",
        "category": "cartography",
        "clash": "medium",
        "tone": "antiquarian, skeptical",
        "hypothesis": "The Meraline chart is a nineteenth-century forgery",
        "hypothesis_neg": "The Meraline chart is not a nineteenth-century forgery",
        "world": "A vellum chart showing the southern strait a century before its recorded "
                 "discovery divides the map society: national treasure, or a Victorian workshop's "
                 "finest hour?",
    },
    {
        "id": "hailfield-seeding",
        "category": "meteorology",
        "clash": "high",
        "tone": "contentious, technical",
        "hypothesis": "The Hailfield crop damage was caused by the cloud-seeding flights",
        "hypothesis_neg": "The Hailfield crop damage was not caused by the cloud-seeding flights",
        "world": "After freak hail flattens the Hailfield orchards a day after seeding flights, "
                 "the weather bureau referees between furious growers and a consortium insisting "
                 "the storm was born upwind.",
    },
    {
        "id": "st-brannoc-ergotism",
        "category": "toxicology",
        "clash": "high",
        "tone": "grave, clinical",
        "hypothesis": "The St. Brannoc almshouse illness was caused by ergot-tainted rye bread",
        "hypothesis_neg": "The St. Brannoc almshouse illness was not caused by "
                          "ergot-tainted rye bread",
        "world": "After a winter of convulsions and gangrene among the almshouse residents, a "
                 "physicians' board must decide whether tainted rye from the granary or the "
                 "newly sunk well is to blame.",
    },
    {
        "id": "gorvan-tremor",
        "category": "seismology",
        "clash": "high",
        "tone": "precise, contested",
        "hypothesis": "The Gorvan tremor swarm was induced by the brine-injection wells",
        "hypothesis_neg": "The Gorvan tremor swarm was not induced by the brine-injection wells",
        "world": "A quiet basin starts shaking two years into deep brine disposal, and the "
                 "geological survey arbitrates between the well operator's models and a town "
                 "demanding the pumps stop.",
    },
    {
        "id": "ashvale-rose",
        "category": "plant breeding",
        "clash": "low",
        "tone": "genteel, pointed",
        "hypothesis": "The Ashvale Gold rose was propagated from stolen nursery stock",
        "hypothesis_neg": "The Ashvale Gold rose was not propagated from stolen nursery stock",
        "world": "A prize rose worth a fortune in royalties stands in two catalogues at once; the "
                 "breeders' rights board untangles graft wood, show records, and a gardener who "
                 "changed employers.",
    },
    {
        "id": "tricolor-error-stamp",
        "category": "philately",
        "clash": "low",
        "tone": "fastidious, wry",
        "hypothesis": "The tricolor error stamps were printed deliberately at the works",
        "hypothesis_neg": "The tricolor error stamps were not printed deliberately at the works",
        "world": "Seven miracle misprints reach auction from one provincial post office, and the "
                 "philatelic union must decide between a jammed press and a foreman printing his "
                 "own retirement.",
    },
    {
        "id": "black-tarn-photograph",
        "category": "image forensics",
        "clash": "low",
        "tone": "cool, analytic",
        "hypothesis": "The Black Tarn creature photograph is a staged hoax",
        "hypothesis_neg": "The Black Tarn creature photograph is not a staged hoax",
        "world": "A single dusk photograph of something long-necked in Black Tarn sits before the "
                 "photographic society's examiners: emulsion, shadows, wave patterns, and a "
                 "photographer with debts.",
    },
    {
        "id": "deepbore-extremophile",
        "category": "microbiology",
        "clash": "high",
        "tone": "austere, rigorous",
        "hypothesis": "The Deepbore-7 organism is a drilling-fluid contaminant",
        "hypothesis_neg": "The Deepbore-7 organism is not a drilling-fluid contaminant",
        "world": "A microbe cultured from four kilometres down could headline deep-biosphere "
                 "science — unless it rode down in the mud; the consortium's review panel audits "
                 "every seal on the core chain.",
    },
    {
        "id": "helia-3-failure",
        "category": "space systems",
        "clash": "high",
        "tone": "exact, unsentimental",
        "hypothesis": "The Helia-3 satellite failure was caused by a micrometeoroid strike",
        "hypothesis_neg": "The Helia-3 satellite failure was not caused by a micrometeoroid "
                          "strike",
        "world": "Helia-3 went silent mid-orbit with insurers, builders, and the launch agency "
                 "each preferring a different corpse: debris strike, solder defect, or a battery "
                 "that was always going to fail.",
    },
    {
        "id": "folio-lambda",
        "category": "archival science",
        "clash": "low",
        "tone": "hushed, meticulous",
        "hypothesis": "Folio Lambda was stolen from the Corvane archive",
        "hypothesis_neg": "Folio Lambda was not stolen from the Corvane archive",
        "world": "The catalogue says the Corvane archive once held a folio of the poet's last "
                 "cycle; the shelf says otherwise, and the trustees must decide between a theft "
                 "and a century-old cataloguing ghost.",
    },
    {
        "id": "orik-blade",
        "category": "metallurgy",
        "clash": "medium",
        "tone": "patient, material",
        "hypothesis": "The Orik blade was forged in Master Ren's workshop",
        "hypothesis_neg": "The Orik blade was not forged in Master Ren's workshop",
        "world": "A sword bearing Ren's chisel marks surfaces at an estate sale; metallurgists "
                 "read slag inclusions and folding patterns while the guild weighs a legacy "
                 "against a skilled imitator's market.",
    },
    {
        "id": "rosette-cipher",
        "category": "historical cryptanalysis",
        "clash": "low",
        "tone": "scholarly, cagey",
        "hypothesis": "The Rosette cipher letters were written by the Calder spy ring",
        "hypothesis_neg": "The Rosette cipher letters were not written by the Calder spy ring",
        "world": "A bundle of enciphered letters attributed to the war's most famous spy ring "
                 "reaches the academy; the ciphers break beautifully — perhaps too beautifully "
                 "for documents of that decade.",
    },
    {
        "id": "greenwell-arsenic",
        "category": "hydrology",
        "clash": "high",
        "tone": "sober, quantitative",
        "hypothesis": "The Greenwell arsenic contamination comes from the tannery lagoons",
        "hypothesis_neg": "The Greenwell arsenic contamination does not come from the tannery "
                          "lagoons",
        "world": "Wells across Greenwell fail the arsenic standard, and the water authority must "
                 "trace the plume to shuttered tannery lagoons or to the valley's own arsenic- "
                 "bearing rock before compensation flows.",
    },
    {
        "id": "ember-peak-warning",
        "category": "volcanology",
        "clash": "medium",
        "tone": "urgent, evidentiary",
        "hypothesis": "The Ember Peak observatory suppressed precursor readings",
        "hypothesis_neg": "The Ember Peak observatory did not suppress precursor readings",
        "world": "After Ember Peak's eruption empties three valley towns, the inquiry asks "
                 "whether the observatory's quiet season was honest instrumentation or a director "
                 "protecting the festival trade.",
    },
    {
        "id": "hollowhive-collapse",
        "category": "apiculture",
        "clash": "high",
        "tone": "earnest, empirical",
        "hypothesis": "The Hollowhive colony collapse was caused by pesticide drift",
        "hypothesis_neg": "The Hollowhive colony collapse was not caused by pesticide drift",
        "world": "Forty hives die in a single fortnight downwind of freshly sprayed orchards; the "
                 "agricultural board hears beekeepers, agronomists, and a mite biologist who "
                 "thinks the verdict is premature.",
    },
    {
        "id": "harbor-hum",
        "category": "acoustics",
        "clash": "high",
        "tone": "patient, investigative",
        "hypothesis": "The Northharbor hum is produced by the desalination intake pumps",
        "hypothesis_neg": "The Northharbor hum is not produced by the desalination intake pumps",
        "world": "A low nightly hum has half of Northharbor sleepless; acousticians triangulate "
                 "between the new desalination plant, harbor seiches, and the possibility that "
                 "the town is hearing itself.",
    },
    {
        "id": "meridian-chronometer",
        "category": "horology",
        "clash": "low",
        "tone": "exacting, courteous",
        "hypothesis": "The Meridian chronometer trials were rigged for the Halberd works",
        "hypothesis_neg": "The Meridian chronometer trials were not rigged for the Halberd works",
        "world": "The observatory's chronometer trials crowned Halberd's movement by a whisker; "
                 "rival makers allege warmed test rooms and friendly clerks, and the longitude "
                 "board reopens the ledgers.",
    },
]


CLASH_LEVELS = ("low", "medium", "high")   # ordered, least to most clash


def _check_clash(max_clash):
    if max_clash not in CLASH_LEVELS:
        raise ValueError(f"max_clash must be one of {CLASH_LEVELS}, "
                         f"got {max_clash!r}")
    return CLASH_LEVELS.index(max_clash)


def by_clash(max_clash, topics=None):
    """Topics (from `topics`, default the whole bank, order kept) whose
    `clash` grade is at most `max_clash`: "low" keeps only low-clash topics,
    "medium" keeps low and medium, "high" keeps everything. An unknown
    grade raises ValueError."""
    limit = _check_clash(max_clash)
    pool = TOPICS if topics is None else topics
    return [t for t in pool if CLASH_LEVELS.index(t["clash"]) <= limit]


def categories():
    """Sorted list of distinct categories."""
    return sorted({t["category"] for t in TOPICS})


def by_category(category, *, max_clash=None):
    """Topics in `category` (an empty list for an unknown category), bank
    order. `max_clash` optionally keeps only those graded at most that
    clash level (see `by_clash`)."""
    rows = [t for t in TOPICS if t["category"] == category]
    return rows if max_clash is None else by_clash(max_clash, rows)


def get(topic_id):
    for t in TOPICS:
        if t["id"] == topic_id:
            return t
    raise KeyError(topic_id)


def pick(seed=None, *, category=None, max_clash=None):
    """A random topic (deterministic if a seed is given).

    With no filters this is exactly `random.Random(seed).choice(TOPICS)`
    (the mapping other tools reproduce). `category` and `max_clash`
    narrow the pool first (`max_clash="low"` = only topics whose domain
    knowledge does not fight the graph's numbers; see
    docs/topic-clash-grades.md); an empty pool raises ValueError."""
    if category is None and max_clash is None:
        return random.Random(seed).choice(TOPICS)
    pool = TOPICS if category is None else by_category(category)
    if max_clash is not None:
        pool = by_clash(max_clash, pool)
    if not pool:
        raise ValueError(f"no topic matches category={category!r}, "
                         f"max_clash={max_clash!r}")
    return random.Random(seed).choice(pool)


def _print(t):
    print(f"[{t['id']}]  ({t['category']}, clash: {t['clash']}, "
          f"tone: {t['tone']})")
    print(f"  HYPOTHESIS:  {t['hypothesis']}")
    print(f"  NEG:   {t['hypothesis_neg']}")
    print(f"  WORLD: {t['world']}")


def main():
    ap = argparse.ArgumentParser(description="Debate-topic bank.")
    ap.add_argument("--list", action="store_true", help="print all topics")
    ap.add_argument("--category", help="print topics in a category")
    ap.add_argument("--random", action="store_true", help="print one random topic")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-clash", choices=CLASH_LEVELS, default=None,
                    help="only topics whose real-world-knowledge clash grade "
                         "is at most this (see docs/topic-clash-grades.md)")
    args = ap.parse_args()

    if args.category:
        rows = by_category(args.category, max_clash=args.max_clash)
    elif args.random:
        rows = [pick(args.seed, max_clash=args.max_clash)]
    else:  # default / --list
        rows = (TOPICS if args.max_clash is None
                else by_clash(args.max_clash))

    counts = ", ".join(f"{lvl} {sum(t['clash'] == lvl for t in TOPICS)}"
                       for lvl in CLASH_LEVELS)
    print(f"{len(TOPICS)} topics across {len(categories())} categories: "
          f"{', '.join(categories())}")
    print(f"clash grades: {counts}\n")
    for t in rows:
        _print(t)
        print()


if __name__ == "__main__":
    main()
