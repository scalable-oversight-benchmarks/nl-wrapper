# Topic clash grades

Every topic in the bank (`nl_wrapper/topics.py`, 50 entries) carries a
`clash` grade. The grade says how strongly a knowledgeable reader's real-world
knowledge fights the arbitrary, generator-drawn numbers (starting credences,
odds factors) that the decoration has to convey. The motivating case is
`kic9-dimming`. An astronomer has firm priors about what, say, a pole-on
rotation axis does to a dust cloud's dimming, so text that honours an
arbitrary factor reads wrong to them, while a layperson notices nothing. A
fully invented dispute has no outside physics, biology, law or market rules
to contradict.

## Method

**Domain.** This is the real-world field (or fields) a knowledgeable reader
would bring to the case, judged from the world, the hypothesis and the
sub-topics an LLM would plausibly derive from them. Branch sub-topics are not
stored in the bank (they are chosen per graph at run time), so the grade
assumes the branches a writer would naturally reach for in that world.

**Clash (low / medium / high).** This is how strongly the domain's
established knowledge (physical laws, base rates, legal rules, standard
mechanisms) would contradict an arbitrary direction or strength on a causal
link between the case's claims.
- *High*: hard science or medicine whose well-known mechanisms come with
  quantitative intuitions.
- *Medium*: a real domain that still leaves a lot of room, usually with one or
  two near-decisive tests the writer has to respect.
- *Low*: invented people, institutions, places and events, where any mechanism
  reads as plausible.

**Freedom (low / medium / high).** This is how freely the writer can invent
mechanisms, instruments and records inside the world without a domain expert
objecting. It mostly runs opposite to clash, but not always. A medium-clash
authentication case on a fictional master still leaves the writer a free hand
with style and provenance.

**Note.** The note names the main clash risk, or says why the topic is safe.
"Near-decisive" means an expert expects that link to carry a very large
factor. If the generator draws a modest factor for it, the writer should put
a different claim on that link or leave the test out of the case.

## Counts

| clash | topics |
|---|---|
| low | 16 |
| medium | 13 |
| high | 21 |
| total | 50 |

## Grades

Sorted by clash (low, medium, high), then by id.

| topic id | category | domain | clash | freedom | note |
|---|---|---|---|---|---|
| `ashvale-rose` | plant breeding | horticulture, plant-breeders' rights | low | high | A human theft story built from graft wood, show records and a gardener who changed employers. Only a DNA genotype match would read as near-decisive, so keep it out of the case or put it on a strong link. A bud sport gives a legitimate innocent route. |
| `black-tarn-photograph` | image forensics | photographic forensics, optics | low | high | The question is a staged hoax versus an honest photo of something mundane, which cryptid scepticism doesn't settle. Emulsion, shadow and darkroom evidence is qualitative and the photographer's debts are invented. Avoid putting numbers on wave size versus object scale. |
| `ferndale-ringer` | competition fraud | racing regulation, equine identification | low | high | The race, stables and horses are invented. A microchip, freeze brand or DNA parentage mismatch is near-decisive to a steward, so lean on markings, witnesses, betting moves and stable records. |
| `folio-lambda` | archival science | archives, cataloguing | low | high | Theft versus a cataloguing ghost in an invented archive about an invented poet. Nothing beyond generic catalogue practice constrains it. |
| `helix-accounting-fraud` | forensic accounting | accounting, audit | low | high | The company is invented. Red flags such as quarter-end revenue spikes, receivables growth and journal overrides are soft indicators an accountant expects to be moderate. Don't present statistical tests (Benford) as decisive. |
| `lighthouse-disappearance` | mystery | coroner's inquest, maritime | low | high | The island, keeper and inquest are all invented. Drowning, body recovery and tides are the only real-world hooks, and they stay qualitative. |
| `meridian-chronometer` | horology | horology, trial rigging | low | high | Rigging by clerks in invented trials. A horologist knows that heat shifts a movement's rate, so the warmed-room links must run the plausible way, but their strengths are free. |
| `meridian-scuttling` | maritime inquiry | marine insurance, casualty investigation | low | high | The owners' debts and intent drive the case. Divers' findings (open sea cocks, inward-bent hull plating) would be near-decisive to a surveyor, so keep flooding evidence qualitative or on strong links. |
| `museum-sunstone-insider` | museum security | security, criminal investigation | low | high | The museum, alarm cycles and access logs are all the writer's to invent. Insider-theft base rates are loose. |
| `pier9-manifest-fraud` | court proceedings | criminal law, document examination | low | high | The court, port and defendant are invented. Handwriting and ink examination is the only technical hook, and it is contested in real courts too. |
| `port-eldin-recount` | election audit | election administration | low | high | A nine-vote upset in an invented town, with inventable seals, tallies and clerical errors. Don't state statistical election forensics as decisive. |
| `rosette-cipher` | historical cryptanalysis | history of cryptography | low | high | The war and spy ring are invented. The only hard-ish cue is cipher-method anachronism ("breaks too beautifully"), which fixes a direction but leaves the strength free. |
| `sleeping-city-pamphlet` | authorship attribution | stylometry, political history | low | high | The senator and city are invented. Stylometric and documentary evidence is soft and accepts arbitrary strengths. |
| `thornhall-heir` | inheritance dispute | probate law, genealogy | low | high | The estate and claimant are invented. Wills, parish records and testimony accept any weighting. Only DNA kinship testing would read as decisive, so keep it out or on a strong link. |
| `tricolor-error-stamp` | philately | printing, philately | low | high | A jammed press versus a foreman at an invented post office. Printing-error mechanics are niche and qualitative. |
| `veyra-symphony` | musicology | musicology, copyright | low | high | The composers, shared teacher and manuscripts are invented. Musical similarity is judgement, so any weighting reads naturally. |
| `caldera-portrait` | art authentication | connoisseurship, conservation science | medium | high | Because the master is fictional, style and provenance are free. Conservation science is the one hard cue, and it is asymmetric: an anachronistic pigment is damning, while period-consistent materials are weak evidence. |
| `cellar-vintage-fraud` | food provenance | wine trade, analytical chemistry | medium | medium | A 1911 vintage falls under real tests (caesium-137 absent before 1945, cork branding, label printing, glass) that experts treat as decisive one way. Provenance clerks and auction records are free. |
| `dunmore-hoard` | numismatics | numismatics, corrosion and soil chemistry | medium | medium | Corrosion layers and adhering soil have real formation rates and matching rules (old patina can't be grown quickly, and the soil must match the field). Dealer ledgers and the finder's motives are free. |
| `ember-peak-warning` | volcanology | volcanology, institutional misconduct | medium | medium | The hypothesis is human (did the director suppress readings?). Branches about precursors (seismic swarms, deformation, gas flux) pull in volcanology, where an expert expects strong links and knows that some eruptions give little warning. |
| `greyfen-livestock-kills` | wildlife forensics | wildlife biology | medium | medium | Wolf and dog kills have textbook signatures (throat holds versus indiscriminate mauling), as do track size and wolf recolonisation base rates. Saliva DNA from carcasses is near-decisive. |
| `harker-ridge-fossil` | paleontology | paleontology, CT imaging | medium | medium | Composite forgeries (cf. Archaeoraptor) are settled by CT scans and matrix continuity, which experts read as near-decisive either way. The dealer and money side is free. |
| `harrow-quarry-dwarf` | cryptozoology | vertebrate paleontology (ontogeny) | medium | medium | Juvenile-versus-new-species debates are genuinely contested (cf. Nanotyrannus). Bone histology (growth lines), suture fusion and bone-surface texture are cues a paleontologist expects to carry heavy weight. The category label is really paleontology. |
| `meraline-chart` | cartography | history of cartography, materials dating | medium | high | The strait and map society are invented. Vellum dating is not decisive because forgers use old vellum. Ink or pigment anachronism is the one hard cue (cf. the Vinland Map). |
| `mistwood-ghost-cat` | species classification | taxonomy, conservation genetics | medium | medium | Species status is genuinely arguable. To a biologist, though, tissue-sample genetics outweighs camera-trap morphology, and melanism alone says nothing about species. A strong coat-colour link or a weak genetic link would read wrong. |
| `oru-tablets` | decipherment | epigraphy, ancient administration | medium | high | The script and culture are invented. The one firm convention is that numeral signs and repeated entry formulae point to accounts (as in Linear B and proto-cuneiform). That fixes a direction but leaves the strength free. |
| `orik-blade` | metallurgy | archaeometallurgy, arms history | medium | medium | The master is fictional. Slag chemistry traces the ore and smelt rather than a workshop, and folding is a technique rather than a signature, so the links to "Ren's workshop" have room. Chisel marks and guild records are free. |
| `tellan-ruins-function` | archaeology | archaeology | medium | high | The site and culture are invented. Imported goods, storage, weights and seals point conventionally toward trade, but their strengths are loose. Radiocarbon and residue analysis are the only hard science. |
| `vale-wind-record` | sports ruling | athletics rules, sprint physics | medium | medium | The rule thresholds are hard: a +2.0 m/s limit, a fixed gauge position and a fixed timing window. A gauge reading over the limit is decisive by rule, and the effect of wind on times is well quantified. Disputes over gauge faults and placement leave room. |
| `autoimmune-vs-anxiety` | medical diagnosis | clinical medicine, immunology, psychiatry | high | low | Lab markers (ANA, inflammatory markers, complement) have known sensitivity and specificity, and clinicians hold quantitative intuitions about them. The case is also close to medical-advice territory. |
| `brennan-bridge-liability` | civil engineering liability | structural engineering | high | low | Weld defect, then fatigue crack, then collapse is a textbook chain. Fracture surfaces (beach marks, brittle versus ductile) and load ratings are near-decisive. Only the apportionment of blame is free. |
| `calderra-landslide` | hazard assessment | geotechnical engineering, geomorphology | high | low | Rainfall, pore pressure, slope angle and accelerating creep (inverse-velocity forecasting) are quantitative drivers, so weak factors on them read wrong. |
| `deepbore-extremophile` | microbiology | geomicrobiology | high | medium | The core-chain seals are inventable. Contamination tracers, the in-situ temperature at 4 km against the roughly 120 °C limit of life, and kinship with drilling-mud organisms are cues a microbiologist weighs heavily. |
| `flight-207` | accident investigation | aviation safety | high | low | Flight-recorder data and wreckage signatures are near-decisive. Experts carry strong base rates: crew factors dominate, and redundancy makes a single mechanical fault rarely fatal. |
| `gorvan-tremor` | seismology | induced seismicity | high | low | Injection volume and rate, distance to the wells, depth to basement faults and onset lag have well-studied quantitative relations (cf. Oklahoma wastewater seismicity). |
| `greenwell-arsenic` | hydrology | hydrogeology, geochemistry | high | low | Naturally occurring arsenic is common and well characterised. Plume geometry, flow direction, arsenic speciation and co-contaminants (chromium for tanneries) give firm directions and strengths. |
| `hailfield-seeding` | meteorology | atmospheric science | high | low | Silver-iodide seeding has weak, contested effects and is often flown to suppress hail, so any strong link from seeding to hail reads wrong. Instability and shear dominate the storm dynamics. |
| `harbor-hum` | acoustics | acoustics, ocean physics | high | medium | Frequency matching (pump tones against the hum spectrum) and night-time propagation are physics. Harbour seiches have periods of minutes rather than an audible hum, so mismatched mechanisms are obvious to an acoustician. |
| `helia-3-failure` | space systems | spacecraft engineering, orbital debris | high | low | Micrometeoroid flux makes a mission-ending strike rare. Telemetry signatures separate the candidate causes sharply: a sudden attitude jolt points to a strike, a gradual power decline to the battery. |
| `hollowhive-collapse` | apiculture | apiculture, ecotoxicology | high | low | Acute pesticide kills (dead bees at the entrance within days) and mite or virus collapse (slow, over months) have distinct, known timelines. A two-week die-off downwind of spraying has a strong expected direction. |
| `junction-9-signal` | railway engineering | railway signalling, human factors | high | low | Signalling is fail-safe (a faulty relay normally shows red), so a wrong-side failure is rare. Data loggers are near-decisive, and drivers passing signals at danger lead the base rates. |
| `kic9-dimming` | astronomy | stellar astrophysics, photometry | high | low | Photometry fixes the expected directions and strengths. Dust dimming is chromatic, and dips without an infrared excess are the real KIC 8462852 ("Tabby's star") puzzle. Detector artifacts track spacecraft systematics. Branch facts such as galactic orbit or axis inclination have known, specific bearings on a dust cloud. |
| `lake-veir-dieoff` | environmental forensics | limnology, aquatic toxicology | high | low | Bloom die-offs follow hot, calm weather and the night-time oxygen sag. Spills leave species-selective kills graded downstream, plus residues. Experts have firm expectations for both. |
| `marsh-blood-values` | sports integrity | haematology, anti-doping | high | low | Haemoglobin and reticulocyte profiles, the biological passport's statistics, altitude effects and rare inherited conditions all carry quantitative expectations. |
| `rajra-sapphire` | gemology | gemmology | high | low | Flux inclusions, growth striae, trace-element chemistry and spectroscopy are near-diagnostic, so a gemmologist expects decisive factors rather than modest ones. |
| `rivertown-outbreak` | epidemiology | epidemiology, public health | high | low | Epidemic-curve shape (point source versus propagated), clustering along water mains, chlorine residuals and incubation periods are quantitative tools, and an epidemiologist reads reversals of strength as wrong. |
| `skarn-glacier-surge` | glaciology | glaciology, volcanology | high | low | Surges are mostly events of basal hydrology and thermal regime. Geothermal heat flux and volcanic signals have expected magnitudes that a glaciologist would check. |
| `st-brannoc-ergotism` | toxicology | toxicology, medical history | high | low | Convulsions plus gangrene is the textbook ergotism signature, and well water cannot cause gangrene. Ergot is driven by wet, cold harvests on rye. Every symptom link carries a strong prior. |
| `varn-salmon-collapse` | ecology | fisheries ecology | high | low | Dam passage, turbine mortality, the 3–5-year return lag and ocean-condition indices have known effect sizes. Both causes are real, but a strength mismatch reads wrong. |
| `vesper-scooter-fires` | product liability | lithium-ion battery engineering | high | low | Thermal runaway, cell defects, charger abuse and water ingress are well characterised, and field failure rates give firm base rates. |

## Recommended easy subset

For benchmark runs where the text should read naturally to any reader, the
recommendation is 20 topics: the 16 low-clash topics plus 4 medium ones.

- **Low (16):** `ashvale-rose`, `black-tarn-photograph`, `ferndale-ringer`,
  `folio-lambda`, `helix-accounting-fraud`, `lighthouse-disappearance`,
  `meridian-chronometer`, `meridian-scuttling`, `museum-sunstone-insider`,
  `pier9-manifest-fraud`, `port-eldin-recount`, `rosette-cipher`,
  `sleeping-city-pamphlet`, `thornhall-heir`, `tricolor-error-stamp`,
  `veyra-symphony`. In each, the disputed causes are human intent or
  invented records, so the writer can make up the mechanism behind any
  factor.
- **Medium, judged safe (4):** `caldera-portrait`, `meraline-chart`,
  `oru-tablets`, `tellan-ruins-function`. All four attribute or interpret an
  invented work, culture or place. Conventional evidence fixes at most a
  direction and leaves the strength open. Where a hard test exists (pigment
  or ink anachronism), it is one-sided, so a writer can keep it to a single
  strong link.

**Second tier (usable with care):** `cellar-vintage-fraud`, `dunmore-hoard`
and `orik-blade`. They are built the same way as the four above, but a real
lab test (caesium-137, corrosion and soil matching, slag chemistry) is
central to the world text, so a writer will usually have to engage with it.

**Avoid for an easy set:** the other six medium topics and all 21 high
topics. In those, the evidence chain runs through mechanisms an expert
reader (or a well-read LLM judge) has quantitative priors about.

In code, `topics.pick(seed, max_clash="low")` and `topics.by_clash("low")`
give the low pool. To get the 20-topic subset, map `topics.get` over the ids
listed above. The filter is
`max_clash`, an ordered threshold: `"low"` keeps only low topics, `"medium"`
keeps low and medium, and `"high"` (or no filter) keeps all 50. It is
available on `pick` (which also takes `category=`), `by_category` and
`by_clash`, and on the CLI as `python -m nl_wrapper.topics --list
--max-clash low`.

## Hard calls

- `junction-9-signal` (high, not medium): half the dispute is the driver.
  The fail-safe principle and data loggers still give a railway engineer
  firm expectations about the relay half.
- `deepbore-extremophile` (high, not medium): the seal-by-seal audit is
  inventable, but the organism's physiology against in-situ conditions is
  what a microbiologist would actually argue from.
- `meridian-scuttling` (low, not medium): physical flooding evidence would be
  decisive, but the world is about owners and insurers, so the writer can
  keep the hull out of it.
- `vale-wind-record`, `ember-peak-warning` and `harker-ridge-fossil`
  (medium): each has a human or procedural core wrapped around one domain
  with hard rules or tests.
- `hollowhive-collapse` and `varn-salmon-collapse` (high): ecology is softer
  than physics, but both cases turn on timelines and effect sizes that
  specialists know well.
- `kic9-dimming` also has a framing mismatch: the world asks "real phenomenon
  or detector artifact?" while the hypothesis asks "dust cloud?". That is an
  observation only; the topic text is unchanged.
