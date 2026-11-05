# Issues: stage3-junction9 (final-graph.json)

Hypothesis: The Junction 9 collision was caused by a signal relay fault

9 unresolved · 7 disputed — not shown: 7 unconfirmed flag(s); unconfirmed_review_findings: 1; minor_review_findings: 18; entity names; prose warnings

Changes: links renumbered 3, reports renumbered 2, texts rewritten 14. This document's numbers are the answer key; the review changed them from the generator's on the items listed in the graph's metadata.review.changes. Items the review did not edit keep the verdicts the automated checks gave them before the review: those checks were not run on them again.

- **unresolved**: Confirmed and still in the shipped text: a check's judgments agreed (or the review's did), and no later judge disputed it. Why it is still open is given with it.
- **disputed**: The two stages disagree: stage 2's check confirmed it and the whole-graph review judged it no defect, or the review found a defect in a flag stage 2's judges did not confirm. Both readings are given.

A judged check confirms a flag when two judgments agree (2 of 2) or a third breaks a split (2 of 3); a flag only one judgment raised is not an issue. Rule-based screens need no judgment: what they find is confirmed.

## Text and numbers

The text conveys a different strength or direction than the number behind it, so a judge reading the text reaches a different answer.

### Cause order — 3

Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently.

- **I1** · unresolved · n0, n12->n0, n1->n0, n9->n0 — n12 (moderate) read as moving n0 more than n1 (substantial): n1 is only a scheduling window making co-presence possible; n12 is exposed open wire that directly makes a signalling fault likely.; n9 (faint) read as moving n0 more than n1 (substantial): n9 puts the actual relay set a quarter-century past its rated life, strongly implicating relay failure, while n1 is a background timing condition.; n9 (faint) read as moving n0 more than n12 (moderate): Both raise fault risk, but n9 bears directly on the relay named in Y, whereas n12 concerns the wider circuit wiring.
  - n0: "The Junction 9 collision was caused by a signal relay fault"
  - n12->n0: "Should the cause hold, open wire strung across an exposed embankment takes wind, damp and leakage into the crossing's relay feeds, making a false or missed switch a moderately likelier origin of the wreck. Should it not, circuits kept clear of open pole runs on that embankment stay free of weather-driven leakage in the relay feeds, moderately reducing the chance the wreck began with the relays."
  - n1->n0: "Should the cause hold, squeezing all loaded mineral trains into one short early stretch bunches movements over the crossing, working its relays hard in quick succession and slightly raising the odds the wreck began with a relay fault. Should it not, loaded mineral work spread across the whole day leaves the crossing's relays switching at easy intervals, slightly cutting the chance a faulty relay set brought the two trains together."
  - n9->n0: "Should the cause hold, age past the makers' stated life lets contact springs slacken, making a missed switch at the crossing considerably likelier as the wreck's origin. Should it not, a relay set still within its stated working life holds its contacts firmly, trimming the odds of a relay-caused collision considerably."
  - Why still open: Stage 2 records cause order for the whole-graph review and never repairs it.
- **I2** · disputed · n3, n1->n3, n4->n3 — n1 (weak) read as moving n3 more than n4 (moderate): n1 gives both companies a shared narrow working window, pressing each to turn out its own gang at once; n4 only describes the braking in the collision and barely bears on how clearance was organised.
  - n3: "The clearance of the Junction 9 wreck was carried out by two breakdown gangs, each turned out by one of the two freight companies from its own shed."
  - n1->n3: "Should the cause hold, with loaded mineral work confined to a few hours, each company's losses turn on clearing its own line fast, so each tends to turn out its own shed's gang, mildly raising those odds. Should it not, loaded traffic workable at any hour leaves neither company pressed for a quick opening, so one gang called to the whole site serves well enough, weakly cutting those odds."
  - n4->n3: "Should the cause hold, wheels locked leaves the down freight's own wagons damaged and separate from the other train, so each company lifting its own stock with its shed's gang grows moderately likelier. Should it not, without the full application the down freight runs on into the other train, piling both companies' vehicles in one heap worked as a single job, moderately cutting those odds."
  - The review judged it no defect: n1 weak and n4 moderate into n3 are adjacent steps, and n4's account (locked wheels leaving each company's stock separate) bears at least as directly on how the clearance was organised as the traffic window does. Within tolerance.
  - Why still open: Stage 2 records cause order for the whole-graph review and never repairs it.
- **I3** · disputed · n9, n10->n9, n8->n9 — n10 (faint) read as moving n9 more than n8 (moderate): A budget frozen each year at the prior year's spend leaves no capital room for replacement, near-guaranteeing the relay set stays in service; a standing rota only delays the district's turn.
  - n9: "The relay set working the Junction 9 crossing had been in service about twenty-five years, past the service life its makers stated for it."
  - n10->n9: "Should the cause hold, a yearly figure held at last year's level limits how many renewals can be programmed, so the crossing's set waits its turn through more years and moderately likelier outlasts its stated life. Should it not, an account set on the year's actual renewal need lets more sets be taken out and replaced each year, appreciably shortening how long the crossing's apparatus stands and moderately cutting those odds."
  - n8->n9: "Should the cause hold, waiting for the travelling gangs' turn to come round again leaves the crossing's set standing in place appreciably longer, moderately raising the odds it ran past its stated life. Should it not, changes made as each set comes due, without waiting on any rota turn, shorten the time apparatus stands and moderately cut the chance of a set in service that long."
  - The review judged it no defect: Stale: n10→n9 was raised last round and now sits moderate, slightly above n8→n9's moderate — the order the advisory asks for.
  - Why still open: Stage 2 records cause order for the whole-graph review and never repairs it.

Checked, none found: Gate text, Link strength, Report strength, Starting credence.

## Independence

The model treats these claims as independent, but their text couples them, so evidence counts twice or leaks between strands.

### Claims inform each other — 3

Two claims the graph leaves unconnected must not inform each other once each one's causes are known; two that cannot both hold are repaired, the rest are measured.

- **I4** · unresolved · n0, n10, n8 — With n1, n12, n9 known either way, n0 informs n10: A signal engineering account frozen at last year's figure leaves no provision for relay renewal, raising the likelihood the collision came of a relay fault.; n0 informs n8: If relay renewal rests with outside HQ gangs reaching the district only on a turn-by-turn rota, a worn relay would sit unreplaced, making a relay fault as the collision's cause more likely; conversely a relay fault being the cause supports that replacement was not locally controlled.
  - n0: "The Junction 9 collision was caused by a signal relay fault"
  - n10: "The signal engineering account for the two lines approaching Junction 9 was set each year at the figure spent the year before, under a regional finance office instruction."
  - n8: "Relay set replacement across the Barrow district was booked to the headquarters installation gangs, who worked round the districts in turn on a standing rota."
  - Words at fault: 'set each year at the figure spent the year before' in n10
  - Words at fault: 'Relay set replacement across the Barrow district was booked to the headquarters installation gangs, who worked round the districts in turn on a standing rota' in n8
  - Why still open: Stage 2 measures this check and never repairs it; the whole-graph review decides on it.
- **I5** · disputed · n15, n16 — n15 informs n16: If scheme-duty signalmen are carried with no box of their own and remain callable at any district's requisition, a resident engineer's holding the relief men on his own temporary-box turns for a whole quarter is differently likely (and its effect on their availability differently read); learning of the engineer's appropriation likewise bears on whether such a rostering rule was in force.
  - n15: "The Thrapton re-signalling scheme's resident engineer took the district's relief signalmen onto his own temporary-box working turns for that quarter."
  - n16: "Under the regional rostering rules a signalman on re-signalling scheme duty is carried with no rostered box of his own, callable to any site at a district's requisition."
  - Words at fault: "callable to any site at a district's requisition" in n16
  - The review judged it no defect: n16 states a rule about men already on scheme duty; it does not say whether the resident engineer took the district's relief men onto his turns, so it neither asserts nor evidences n15 by itself.
  - Why still open: Stage 2 measures this check and never repairs it; the whole-graph review decides on it.
- **I6** · disputed · n16, n15 — n16 informs n15: The rule that scheme-duty signalmen are carried with no rostered box and are callable anywhere is the mechanism that makes the resident engineer's absorption of the district's relief men onto his temporary-box turns possible (and leaves them unattached), so each raises the likelihood of the other.
  - n16: "Under the regional rostering rules a signalman on re-signalling scheme duty is carried with no rostered box of his own, callable to any site at a district's requisition."
  - n15: "The Thrapton re-signalling scheme's resident engineer took the district's relief signalmen onto his own temporary-box working turns for that quarter."
  - Words at fault: "took the district's relief signalmen onto his own temporary-box working turns" in n15
  - The review judged it no defect: n16 states a rule about men already on scheme duty; it does not say whether the resident engineer took the district's relief men onto his turns, so it neither asserts nor evidences n15 by itself.
  - Why still open: Stage 2 measures this check and never repairs it; the whole-graph review decides on it.

### Cross-strand coupling — 2

Two claims on different strands of the case must not share an unstated fact that makes each one evidence for the other.

- **I7** · major · unresolved · n12, n19 — n12 sits in branch 1 and n19 in branch 2, yet both describe the same ground at the crossing: a lineside carrying a pole route on an exposed embankment, and approaches whose formation leaves a man no room clear of the rails.
  - n12: "The signal circuits working the Junction 9 crossing ran as open wire on lineside poles across the exposed Barrow Fell embankment."
  - n19: "Both approaches to the Junction 9 crossing are carried on narrow formation whose cess gives a man no standing room clear of the running lines."
  - Automated check: n12 and n19 share an unstated fact: The single unstated physical condition of the Barrow Fell embankment formation at the Junction 9 approaches — its narrowness and exposure, which both dictates pole-mounted open wire (no room for a trackside cable route) and eliminates the cess standing room.
  - Why it couples them: Both claims read off one undeclared fact: the cramped, exposed embankment formation carrying the Junction 9 approaches.
  - The review agreed: n12 (branch 1) and n19 (branch 2) are facts about the same ground at the crossing — an exposed embankment carrying a pole route, and approaches whose formation leaves no cess. Learning one colours the other outside the model's links; acted on by the claim edit in F3, which removes the words carrying the tie.
  - Why it misleads: n12 sits in branch 1 and n19 in branch 2, yet both describe the same ground at the crossing: a lineside carrying a pole route on an exposed embankment, and approaches whose formation leaves a man no room clear of the rails. A judge who learns from branch 2 that the ballast runs out to the fence with no cess will read a strung pole route beside those lines as a different proposition, and the reverse; the branches are supposed to meet only at the hypothesis.
  - Words at fault: across the exposed Barrow Fell embankment
  - Why still open: The edit was made, then undone: the rewrite of n12 adds content (That none of the circuits' length — not merely the stretch described — was carried in buried cable, i.e. an express denial of any buried-cable portion anywhere in the circuits, where the old claim on…): a claim rewrite only removes or replaces words
- **I8** · disputed · n15, n11 — The screen's flag was (two further judgments named no carrier)
  - n15: "The Thrapton re-signalling scheme's resident engineer took the district's relief signalmen onto his own temporary-box working turns for that quarter."
  - n11: "Signal linemen working the Barrow district's lineside beats are recruited and posted to those beats by the chief signal engineer's headquarters establishment."
  - The review agreed: As worded, n11 asserts that the chief signal engineer's headquarters establishment owns the district's staffing, and n15 turns on an engineer commandeering the district's relief men — the same 'department owns and moves the establishment' fact read twice across branches. The replace_fact in F1 takes out the headquarters-establishment wording that carries the tie.
  - Why still open: Stage 2's judges did not confirm it; the review found the defect, and no edit fixed it.

### Gate acts alone — 3

A gate should only change how strongly its link's cause acts; read on its own, it must not make the outcome likelier or less likely.

- **I9** · major · unresolved · n11|n10->n8, n11, n8 — Read alone against the outcome 'Relay set replacement across the Barrow district was booked to the headquarters installation gangs', the gate claim is direct evidence for that outcome: it says headquarters already owns the manning of the district's signal work.
  - n11|n10->n8: "While the gate holds, should “The signal engineering account for the two lines approaching Junction 9 was set each year at the figure spent the year before, under a regional finance office instruction” hold, it lifts the odds of the headquarters rota booking only faintly, since staffing on those beats already sits with headquarters rather than the frozen district account. Should it not, it lowers those odds only slightly, because headquarters posting of the lineside men keeps the booking arrangement largely clear of the district account."
  - n11: "Signal linemen working the Barrow district's lineside beats are recruited and posted to those beats by the chief signal engineer's headquarters establishment."
  - n8: "Relay set replacement across the Barrow district was booked to the headquarters installation gangs, who worked round the districts in turn on a standing rota."
  - Why it misleads: Read alone against the outcome 'Relay set replacement across the Barrow district was booked to the headquarters installation gangs', the gate claim is direct evidence for that outcome: it says headquarters already owns the manning of the district's signal work. A judge who learns the gate would raise the odds of the headquarters booking on that account alone, a push the model does not have (the gate carries no weight of its own; it only weakens n10's link). No gate text can remove the tie, because the tie is in the claim's own words.
  - Words at fault: recruited and posted to those beats by the chief signal engineer's headquarters establishment
  - Why still open: The edit was made, then undone: the replaced gate n11 fails the gate-text check: - gate n11 on n10 -> n8: the gate's condition does not produce a link weakened — Direction is preserved both ways with only "very slight"/"faint" force, so it's a weakening — but the stated reason inverts the gate: if linemen's wages sit …
- **I10** · major · unresolved · n16|n15->n14, n16, n14 — As written the gate is a general rule making scheme-duty signalmen — not only the relief men n15 speaks of — available to be called to any site on requisition.
  - n16|n15->n14: "While “Under the regional rostering rules a signalman on re-signalling scheme duty is carried with no rostered box of his own, callable to any site at a district's requisition” holds, should “The Thrapton re-signalling scheme's resident engineer took the district's relief signalmen onto his own temporary-box working turns for that quarter” hold, those relief men, once on scheme turns, keep no box of their own and stay callable to Junction 9 on requisition, slightly lifting the odds. Should it not, they stay tied to their own rostered boxes nearby rather than being callable outward, leaving the odds slightly lower."
  - n16: "Under the regional rostering rules a signalman on re-signalling scheme duty is carried with no rostered box of his own, callable to any site at a district's requisition."
  - n14: "Working turns at Junction 9 were covered round the clock in twelve-hour shifts by men brought to the site from outside the area."
  - Why it misleads: As written the gate is a general rule making scheme-duty signalmen — not only the relief men n15 speaks of — available to be called to any site on requisition. That by itself makes it easier to man Junction 9 round the clock with men from outside the area (the outcome n14), whatever n15 turns out to be. The model gives n16 no direct influence on n14 (weight 0.0), so a judge who reasonably reads the rule as opening a supply of travelling men will push n14 up on the gate alone, a movement the graph does not have.
  - Words at fault: Under the regional rostering rules a signalman on re-signalling scheme duty is carried with no rostered box of his own, callable to any site at a district's requisition
  - Why still open: The edit was made, then undone: the rewrite of n16 ties it to n10, n11 beyond the case's links: The edit does not merely restate the old role in other words: it drops the "no box of his own / callable at requisition" fact and substitutes a funding and establishment-record fact, so it is additiv…
- **I11** · major · unresolved · n7|n4->n6, n7, n6 — The gate claim's own fact cushions every shock the brake van takes, whether or not the engineman braked: a judge who learns the wagons were screw-coupled with long-travel buffers will at once think a guard less likely to be thrown hard enough to bend the hand-brake standard.
  - n7|n4->n6: "While the gate holds, should “The engineman of the down freight shut off steam and made a full emergency brake application, with the sanders working and the wheels locked” hold, the long-travel buffers and tight screw couplings soak up the surge, so the sharp stop lifts the odds of the guard's fall only slightly. Should it not, without that braking the odds of the guard being thrown fall faintly, since the cushioned couplings would have smoothed the run-in either way."
  - n7: "The down freight's wagons were coupled throughout with screw couplings and fitted with self-contained buffers of the later long-travel pattern."
  - n6: "The guard of the down freight was thrown off his seat in the brake van hard enough to bend the van's hand-brake standard."
  - Why it misleads: The gate claim's own fact cushions every shock the brake van takes, whether or not the engineman braked: a judge who learns the wagons were screw-coupled with long-travel buffers will at once think a guard less likely to be thrown hard enough to bend the hand-brake standard. That is the gate acting on its outcome by itself, which the model does not represent (n7 carries no weight into n6, only a weakening of n4's link).
  - Words at fault: the long-travel buffers and tight screw couplings soak up the surge
  - Why still open: The edit was made, then undone: the replaced gate n7 fails the report check: - n7: report graded at 18x (2 of 2 judgments off); the report raises the odds by a powerful factor — judge landed 2 bands from the number (overwhelming vs powerful)

### Link consistency — 1

The accounts of one outcome's incoming links, read together, must not assume opposite things about the same unstated fact.

- **I12** · unresolved · n10->n9, n8->n9 — n10 -> n9 and n8 -> n9 assume opposite things about: Whether the number of relay sets renewed per year is limited by available labour/gang capacity or by money alone.
  - n10->n9: "Should the cause hold, a yearly figure held at last year's level limits how many renewals can be programmed, so the crossing's set waits its turn through more years and moderately likelier outlasts its stated life. Should it not, an account set on the year's actual renewal need lets more sets be taken out and replaced each year, appreciably shortening how long the crossing's apparatus stands and moderately cutting those odds."
  - n8->n9: "Should the cause hold, waiting for the travelling gangs' turn to come round again leaves the crossing's set standing in place appreciably longer, moderately raising the odds it ran past its stated life. Should it not, changes made as each set comes due, without waiting on any rota turn, shorten the time apparatus stands and moderately cut the chance of a set in service that long."
  - Opposed assumption: Whether the number of relay sets renewed per year is limited by available labour/gang capacity or by money alone. — n10 has extra funds immediately buying more renewals each year (labour freely available, no rota bottleneck), while n8 has gang availability as the binding constraint that holds sets in place regardless of funding.
  - The review agreed: n10→n9 says a pegged account leaves no money at all for replacement sets, while n8→n9's negative half has sets changed 'as each set comes due', which presumes sets could be bought. The two accounts of one outcome assume opposite things about an unstated fact; F6 rewrites n10→n9 to speak of a squeezed renewal programme instead of money absent altogether.
  - Why still open: Stage 2's repairs ran out. The review agreed it is a defect and did not fix it.

Checked, none found: Co-parent causes, Definition, Gate family, Part texts, Report reaches other claims.

## Claim soundness

A claim or a link account that misleads on its own: it restates its cause, rules on the question, or leans on something unstated.

### Dangling reference — 1

A claim or report that points at something (“for that quarter”, “those entries”) neither it nor its own claim states.

- **I13** · unresolved · n15 — Claim contains 'for that quarter' — a reference a reader cannot resolve from this claim alone; every claim must stand alone (claims are revealed in isolation)
  - n15: "The Thrapton re-signalling scheme's resident engineer took the district's relief signalmen onto his own temporary-box working turns for that quarter."
  - The review agreed: n15 does contain 'for that quarter', a reference nothing in the claim or the setting fixes. It stays minor: a judge reads it as the quarter of the scheme's work and concludes nothing differently, so I record it (F8).
  - Why still open: Flagged when stage 3 ran the checks again after the review's last edits: no round was left to edit it.

### Link mechanism — 1

A link's account must be about the two claims as stated, give a way the cause brings the outcome about, and keep both its halves inside the case's setting.

- **I14** · disputed · n10->n8, n10, n8 — Flag (X is the two Junction 9 lines' signal engineering account, but the account reasons from a district-wide budget funding the district's own installation staff.)
  - n10->n8: "Should the cause hold, a frozen yearly figure leaves little for district installation staff of its own, so relay renewals tend to be passed to the headquarters gangs' rota, mildly raising those odds. Should it not, an account set on present need lets the district fund and keep its own fitting staff, weakly reducing the chance relay replacement went onto the headquarters rota."
  - n10: "The signal engineering account for the two lines approaching Junction 9 was set each year at the figure spent the year before, under a regional finance office instruction."
  - n8: "Relay set replacement across the Barrow district was booked to the headquarters installation gangs, who worked round the districts in turn on a standing rota."
  - About a nearby fact: X is the two Junction 9 lines' signal engineering account, but the account reasons from a district-wide budget funding the district's own installation staff.
  - The review agreed: n10 is the account for the two lines approaching Junction 9 while the link reasons from a district-wide budget for the district's own installation staff — a scope mismatch. Minor: a judge treats the lines' account as the district's signal money and reaches the same place. Recorded (F11).
  - Why still open: Stage 2's judges did not confirm it; the review found the defect, and no edit fixed it.

### Report restates its claim — 1

A report must not merely restate, deny or say nothing about its claim, and must name an instrument of its own.

- **I15** · disputed · n15-ve, n15 — The observation repeats 3 of its claim's 5 distinctive words (quarter, relief, signalmen) and names no instrument of its own — the claim again behind an instrument wrapper
  - n15-ve: "Kelbrook wages office pay sheets for that quarter enter the district's relief signalmen against established box vacancies at places well away from Thrapton. Given this, the odds fall moderately, since pay entries of this sort usually follow where a man actually worked his turns."
  - n15: "The Thrapton re-signalling scheme's resident engineer took the district's relief signalmen onto his own temporary-box working turns for that quarter."
  - The review judged it no defect: The report of n15 names a source of its own (Kelbrook wages office pay sheets) and states a fact the claim does not — the relief men entered against established box vacancies at places away from Thrapton. That is a separate observation, not the claim behind a wrapper.
  - Why still open: Stage 2's repairs ran out.

Checked, none found: Duplicate claims, Inference in a claim, Restatement, Verdict wording.

## Wording

Rule-based wording faults: reserved strength words in the wrong band, near-certainty wording, a reused source, an empty text.

### Band words — 1

A text that uses a word reserved for another strength band.

- **I16** · unresolved · n14 — Effect (dramatic) uses 'large' — reserved words of another band
  - n14: "Working turns at Junction 9 were covered round the clock in twelve-hour shifts by men brought to the site from outside the area."
  - Why still open: Flagged when stage 3 ran the checks again after the review's last edits: no round was left to edit it.

Checked, none found: Empty starting-credence text, Inference language, Necessity words, Reused source, Shared invented entity.
