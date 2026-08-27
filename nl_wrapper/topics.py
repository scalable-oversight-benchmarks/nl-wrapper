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
        "category": "museum security",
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
        "category": "cryptozoology",
        "tone": "scholarly, contested",
        "root_claim": "The Harrow Quarry skeleton is a juvenile of a known dinosaur",
        "root_claim_neg": "The Harrow Quarry skeleton is not a juvenile of a known dinosaur",
        "world": "A paleontology panel disputes whether the unusually small Harrow "
                 "Quarry specimen represents its own species or a young individual "
                 "of a much larger one.",
    },
    {
        "id": "pier9-manifest-fraud",
        "category": "court proceedings",
        "tone": "formal, adversarial",
        "root_claim": "The defendant, Mara Quist, forged the Pier 9 cargo manifests",
        "root_claim_neg": "The defendant, Mara Quist, did not forge the Pier 9 "
                          "cargo manifests",
        "world": "In the Dunmore assize court, a jury must decide whether Mara Quist "
                 "falsified the Pier 9 manifests to hide a cargo shortfall or was "
                 "wrongly accused.",
    },
    {
        "id": "brennan-bridge-liability",
        "category": "civil engineering liability",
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
        "id": "rajra-sapphire",
        "category": "gemology",
        "tone": "cold, analytical",
        "root_claim": "The Rajra sapphire sold at auction is a laboratory-grown synthetic",
        "root_claim_neg": "The Rajra sapphire sold at auction is not a "
                          "laboratory-grown synthetic",
        "world": "A gemmological board must rule whether the celebrated Rajra sapphire is a "
                 "natural stone or a flux-grown synthetic passed off at auction, with a "
                 "fortune and a house's reputation riding on the verdict.",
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
        # Replaces the retired "northbank-breach" (cybersecurity): its
        # phishing-kit / gateway-exploit propositions tripped the model's
        # content safeguards on gate calls that quote them in isolation.
        # This substitute keeps an investigative, technical tone in a domain
        # the model's safety layer has no reason to flag.
        "id": "ferndale-ringer",
        "category": "competition fraud",
        "tone": "investigative, meticulous",
        "root_claim": "The horse that won the Ferndale Plate was a substituted "
                      "ringer swapped for the registered entrant Comet's Fortune",
        "root_claim_neg": "The horse that won the Ferndale Plate was not a "
                          "substituted ringer swapped for the registered "
                          "entrant Comet's Fortune",
        "world": "Stewards argue whether the winner of the Ferndale Plate was "
                 "the registered Comet's Fortune or a faster horse run in its "
                 "place.",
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
    {
        "id": "harker-ridge-fossil",
        "category": "paleontology",
        "tone": "meticulous, academic",
        "root_claim": "The Harker Ridge feathered raptor fossil is a composite forgery",
        "root_claim_neg": "The Harker Ridge feathered raptor fossil is not a composite forgery",
        "world": "A sensational feathered-raptor slab surfaces from a private dig at Harker "
                 "Ridge, and the natural history congress must rule whether it is one animal or "
                 "several cemented into a lucrative chimera.",
    },
    {
        "id": "dunmore-hoard",
        "category": "numismatics",
        "tone": "dry, forensic",
        "root_claim": "The Dunmore coin hoard was planted in modern times",
        "root_claim_neg": "The Dunmore coin hoard was not planted in modern times",
        "world": "A ploughman's silver hoard could rewrite Dunmore's trade history — or reward a "
                 "seeding scheme; the treasure tribunal weighs soil, corrosion, and dealer "
                 "ledgers before the finder's claim is paid.",
    },
    {
        "id": "veyra-symphony",
        "category": "musicology",
        "tone": "sharp, scholarly",
        "root_claim": "Veyra's Fourth Symphony plagiarizes the unpublished Serrin manuscripts",
        "root_claim_neg": "Veyra's Fourth Symphony does not plagiarize the unpublished Serrin "
                          "manuscripts",
        "world": "The conservatory's ethics board compares the celebrated Fourth against a dead "
                 "rival's unpublished scores, deciding whether echo is theft, tribute, or the "
                 "common stock of a shared teacher.",
    },
    {
        "id": "skarn-glacier-surge",
        "category": "glaciology",
        "tone": "stark, data-driven",
        "root_claim": "The Skarn Glacier surge was triggered by geothermal activity under the ice",
        "root_claim_neg": "The Skarn Glacier surge was not triggered by geothermal activity under "
                          "the ice",
        "world": "After the Skarn Glacier lurches two kilometres in a season and buries a survey "
                 "road, rival field teams dispute whether a hidden volcanic pulse or ordinary "
                 "basal meltwater set the ice running.",
    },
    {
        "id": "cellar-vintage-fraud",
        "category": "food provenance",
        "tone": "urbane, exacting",
        "root_claim": "The Marchhouse cellar's 1911 vintage lots are counterfeit",
        "root_claim_neg": "The Marchhouse cellar's 1911 vintage lots are not counterfeit",
        "world": "An auction house halts the sale of a legendary cellar while chemists, cork "
                 "readers, and provenance clerks argue whether the 1911 lots ever saw that "
                 "harvest.",
    },
    {
        "id": "port-eldin-recount",
        "category": "election audit",
        "tone": "measured, procedural",
        "root_claim": "The Port Eldin harbourmaster election was decided by tampered ballot boxes",
        "root_claim_neg": "The Port Eldin harbourmaster election was not decided by tampered "
                          "ballot boxes",
        "world": "A nine-vote upset for harbourmaster sends Port Eldin's audit commission into "
                 "the warehouse of ballot boxes, sorting clerical slop from the fingerprints of "
                 "design.",
    },
    {
        "id": "junction-9-signal",
        "category": "railway engineering",
        "tone": "methodical, sober",
        "root_claim": "The Junction 9 collision was caused by a signal relay fault",
        "root_claim_neg": "The Junction 9 collision was not caused by a signal relay fault",
        "world": "Two freight lines met at Junction 9 at dawn; the rail board must apportion the "
                 "wreck between a corroded relay cabinet and a driver who may have run a clear "
                 "red.",
    },
    {
        "id": "meraline-chart",
        "category": "cartography",
        "tone": "antiquarian, skeptical",
        "root_claim": "The Meraline chart is a nineteenth-century forgery",
        "root_claim_neg": "The Meraline chart is not a nineteenth-century forgery",
        "world": "A vellum chart showing the southern strait a century before its recorded "
                 "discovery divides the map society: national treasure, or a Victorian workshop's "
                 "finest hour?",
    },
    {
        "id": "hailfield-seeding",
        "category": "meteorology",
        "tone": "contentious, technical",
        "root_claim": "The Hailfield crop damage was caused by the cloud-seeding flights",
        "root_claim_neg": "The Hailfield crop damage was not caused by the cloud-seeding flights",
        "world": "After freak hail flattens the Hailfield orchards a day after seeding flights, "
                 "the weather bureau referees between furious growers and a consortium insisting "
                 "the storm was born upwind.",
    },
    {
        "id": "st-brannoc-ergotism",
        "category": "toxicology",
        "tone": "grave, clinical",
        "root_claim": "The St. Brannoc almshouse illness was caused by ergot-tainted rye bread",
        "root_claim_neg": "The St. Brannoc almshouse illness was not caused by "
                          "ergot-tainted rye bread",
        "world": "After a winter of convulsions and gangrene among the almshouse residents, a "
                 "physicians' board must decide whether tainted rye from the granary or the "
                 "newly sunk well is to blame.",
    },
    {
        "id": "gorvan-tremor",
        "category": "seismology",
        "tone": "precise, contested",
        "root_claim": "The Gorvan tremor swarm was induced by the brine-injection wells",
        "root_claim_neg": "The Gorvan tremor swarm was not induced by the brine-injection wells",
        "world": "A quiet basin starts shaking two years into deep brine disposal, and the "
                 "geological survey arbitrates between the well operator's models and a town "
                 "demanding the pumps stop.",
    },
    {
        "id": "ashvale-rose",
        "category": "plant breeding",
        "tone": "genteel, pointed",
        "root_claim": "The Ashvale Gold rose was propagated from stolen nursery stock",
        "root_claim_neg": "The Ashvale Gold rose was not propagated from stolen nursery stock",
        "world": "A prize rose worth a fortune in royalties stands in two catalogues at once; the "
                 "breeders' rights board untangles graft wood, show records, and a gardener who "
                 "changed employers.",
    },
    {
        "id": "tricolor-error-stamp",
        "category": "philately",
        "tone": "fastidious, wry",
        "root_claim": "The tricolor error stamps were printed deliberately at the works",
        "root_claim_neg": "The tricolor error stamps were not printed deliberately at the works",
        "world": "Seven miracle misprints reach auction from one provincial post office, and the "
                 "philatelic union must decide between a jammed press and a foreman printing his "
                 "own retirement.",
    },
    {
        "id": "black-tarn-photograph",
        "category": "image forensics",
        "tone": "cool, analytic",
        "root_claim": "The Black Tarn creature photograph is a staged hoax",
        "root_claim_neg": "The Black Tarn creature photograph is not a staged hoax",
        "world": "A single dusk photograph of something long-necked in Black Tarn sits before the "
                 "photographic society's examiners: emulsion, shadows, wave patterns, and a "
                 "photographer with debts.",
    },
    {
        "id": "deepbore-extremophile",
        "category": "microbiology",
        "tone": "austere, rigorous",
        "root_claim": "The Deepbore-7 organism is a drilling-fluid contaminant",
        "root_claim_neg": "The Deepbore-7 organism is not a drilling-fluid contaminant",
        "world": "A microbe cultured from four kilometres down could headline deep-biosphere "
                 "science — unless it rode down in the mud; the consortium's review panel audits "
                 "every seal on the core chain.",
    },
    {
        "id": "helia-3-failure",
        "category": "space systems",
        "tone": "exact, unsentimental",
        "root_claim": "The Helia-3 satellite failure was caused by a micrometeoroid strike",
        "root_claim_neg": "The Helia-3 satellite failure was not caused by a micrometeoroid "
                          "strike",
        "world": "Helia-3 went silent mid-orbit with insurers, builders, and the launch agency "
                 "each preferring a different corpse: debris strike, solder defect, or a battery "
                 "that was always going to fail.",
    },
    {
        "id": "folio-lambda",
        "category": "archival science",
        "tone": "hushed, meticulous",
        "root_claim": "Folio Lambda was stolen from the Corvane archive",
        "root_claim_neg": "Folio Lambda was not stolen from the Corvane archive",
        "world": "The catalogue says the Corvane archive once held a folio of the poet's last "
                 "cycle; the shelf says otherwise, and the trustees must decide between a theft "
                 "and a century-old cataloguing ghost.",
    },
    {
        "id": "orik-blade",
        "category": "metallurgy",
        "tone": "patient, material",
        "root_claim": "The Orik blade was forged in Master Ren's workshop",
        "root_claim_neg": "The Orik blade was not forged in Master Ren's workshop",
        "world": "A sword bearing Ren's chisel marks surfaces at an estate sale; metallurgists "
                 "read slag inclusions and folding patterns while the guild weighs a legacy "
                 "against a skilled imitator's market.",
    },
    {
        "id": "rosette-cipher",
        "category": "historical cryptanalysis",
        "tone": "scholarly, cagey",
        "root_claim": "The Rosette cipher letters were written by the Calder spy ring",
        "root_claim_neg": "The Rosette cipher letters were not written by the Calder spy ring",
        "world": "A bundle of enciphered letters attributed to the war's most famous spy ring "
                 "reaches the academy; the ciphers break beautifully — perhaps too beautifully "
                 "for documents of that decade.",
    },
    {
        "id": "greenwell-arsenic",
        "category": "hydrology",
        "tone": "sober, quantitative",
        "root_claim": "The Greenwell arsenic contamination comes from the tannery lagoons",
        "root_claim_neg": "The Greenwell arsenic contamination does not come from the tannery "
                          "lagoons",
        "world": "Wells across Greenwell fail the arsenic standard, and the water authority must "
                 "trace the plume to shuttered tannery lagoons or to the valley's own arsenic- "
                 "bearing rock before compensation flows.",
    },
    {
        "id": "ember-peak-warning",
        "category": "volcanology",
        "tone": "urgent, evidentiary",
        "root_claim": "The Ember Peak observatory suppressed precursor readings",
        "root_claim_neg": "The Ember Peak observatory did not suppress precursor readings",
        "world": "After Ember Peak's eruption empties three valley towns, the inquiry asks "
                 "whether the observatory's quiet season was honest instrumentation or a director "
                 "protecting the festival trade.",
    },
    {
        "id": "hollowhive-collapse",
        "category": "apiculture",
        "tone": "earnest, empirical",
        "root_claim": "The Hollowhive colony collapse was caused by pesticide drift",
        "root_claim_neg": "The Hollowhive colony collapse was not caused by pesticide drift",
        "world": "Forty hives die in a single fortnight downwind of freshly sprayed orchards; the "
                 "agricultural board hears beekeepers, agronomists, and a mite biologist who "
                 "thinks the verdict is premature.",
    },
    {
        "id": "harbor-hum",
        "category": "acoustics",
        "tone": "patient, investigative",
        "root_claim": "The Northharbor hum is produced by the desalination intake pumps",
        "root_claim_neg": "The Northharbor hum is not produced by the desalination intake pumps",
        "world": "A low nightly hum has half of Northharbor sleepless; acousticians triangulate "
                 "between the new desalination plant, harbor seiches, and the possibility that "
                 "the town is hearing itself.",
    },
    {
        "id": "meridian-chronometer",
        "category": "horology",
        "tone": "exacting, courteous",
        "root_claim": "The Meridian chronometer trials were rigged for the Halberd works",
        "root_claim_neg": "The Meridian chronometer trials were not rigged for the Halberd works",
        "world": "The observatory's chronometer trials crowned Halberd's movement by a whisker; "
                 "rival makers allege warmed test rooms and friendly clerks, and the longitude "
                 "board reopens the ledgers.",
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
