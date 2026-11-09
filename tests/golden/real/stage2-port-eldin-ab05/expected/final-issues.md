# Issues: stage2-port-eldin-ab05 (final-graph.json)

Hypothesis: The Port Eldin harbourmaster election was decided by tampered ballot boxes

15 unresolved · 0 disputed — not shown: 7 unconfirmed flag(s); entity names; prose warnings

- **unresolved**: Confirmed and still in the shipped text: a check's judgments agreed (or the review's did), and no later judge disputed it. Why it is still open is given with it. A minor finding of the review is listed as the reviewer raised it: the review confirms only critical and major findings.
- **disputed**: The two stages disagree: stage 2's check confirmed it and the whole-graph review judged it no defect, or the review found a defect in a flag stage 2's judges did not confirm. Both readings are given.

A judged check confirms a flag when two judgments agree (2 of 2) or a third breaks a split (2 of 3); a flag only one judgment raised is not an issue. Rule-based screens need no judgment: what they find is confirmed.

## Text and numbers

The text conveys a different strength or direction than the number behind it, so a judge reading the text reaches a different answer.

### Cause order — 2

Reading an outcome's cause claims, the cause that seems to move it more should also have the stronger link. An inversion means the prose and the numbers rank the causes differently.

- **I1** · unresolved · n0, n6->n0, n14->n0 — n6 (faint) read as moving n0 more than n14 (weak): A paid tie to a towage firm only supplies motive and says nothing about the boxes, while a single agent for both candidates removes the adversarial check that normally prevents tampering.
  - n0: "The Port Eldin harbourmaster election was decided by tampered ballot boxes"
  - n6->n0: "Should the cause hold, one agent drawing up both men's election business leaves no rival hand to question the arrangements, a slight push toward interference settling the contest. Should it not, separate agents for each man each pick at the other's paperwork and arrangements, very slightly lowering the chance meddling decided it."
  - n14->n0: "Should the cause hold, a candidate on the towage company's pay stands to win berth allotment for its tugs, a mild push toward interfering with the boxes. Should it not, neither man drawing wages from a firm working the basin leaves the office without that private gain to buy, weakly lowering the chance the boxes were meddled with."
  - Why still open: Stage 2 records cause order for the whole-graph review and never repairs it.
- **I2** · unresolved · n2, n5->n2, n1->n2 — n5 (moderate) read as moving n2 more than n1 (substantial): n5 puts the stores in a private office run as a side-line, nearly dictating casual once-a-term clearing; n1 is only a distant budget condition.
  - n2: "Waste stationery and spent poll stores held in the Port Eldin town clerk's charge were cleared out once in the year, at the Whitsunday term."
  - n5->n2: "Should the cause hold, a clerkship run as a side-line of a private office gets store-clearing attention once a year at term time, moderately raising the chance of a single Whitsunday clearance. Should it not, a clerkship staffed as proper burgh work keeps hands free to clear waste paper whenever it piles up, moderately lowering the chance of one yearly clearance."
  - n1->n2: "Should the cause hold, a fund that thin pays for carting and clearing stores only once a year, considerably raising the chance of a single Whitsunday clearance. Should it not, an ample fund meets the cost of clearing the clerk's stores at every term as paper accumulates, substantially lowering the chance of one yearly clearance."
  - Why still open: Stage 2 records cause order for the whole-graph review and never repairs it.

### Link strength — 1

A judge reads the two claims and the link's account and guesses the link's two odds factors; the guess must land in the right direction and within one band of the real numbers.

- **I3** · unresolved · n0->n3, n0, n3 — The account's mechanism relies on what claim(s) n2 state
  - n0->n3: "Should the cause hold, a contest settled by interference with the boxes brings pressure to hold the papers back under lock, mildly lowering the chance they had left the clerk's keeping by summer. Should it not, a contest settled by honest counting raises no call to hold the papers back, so they are let go in the usual way, weakly raising that chance."
  - n0: "The Port Eldin harbourmaster election was decided by tampered ballot boxes"
  - n3: "The harbourmaster poll papers were gone from the Port Eldin town clerk's keeping by the summer that followed the poll."
  - Why still open: Stage 2's repairs ran out.

### Starting credence — 1

A judge reads a claim and its starting-credence text and estimates the credence; it must land in the right band.

- **I4** · unresolved · n7 — Judge read the claim as very unlikely (0.07), not unlikely; CONFIRMED (2 of 2 judgments; judgments read 0.07, 0.06)
  - n7: "Port Eldin's harbourmaster was polled wholly on proxy voting papers lodged before polling day, rather than by electors attending a station to mark papers."
  - Why still open: Stage 2's repairs ran out.

Checked, none found: Gate text, Report strength.

## Independence

The model treats these claims as independent, but their text couples them, so evidence counts twice or leaks between strands.

### Claims inform each other — 4

Two claims the graph leaves unconnected must not inform each other once each one's causes are known; two that cannot both hold are repaired, the rest are measured.

- **I5** · unresolved · n0, n8 — With n14, n6, n7, n9 known either way, n0 informs n8: If the poll was taken in a lent hall a mile from the counting place, the boxes had an unwatched mile of transit, raising the chance the election was decided by tampered boxes; conversely, a finding of tampering makes such a separated polling place more likely.
  - n0: "The Port Eldin harbourmaster election was decided by tampered ballot boxes"
  - n8: "Port Eldin's harbourmaster poll was taken in a hall lent on the Links, a mile out from the town house where the count was held."
  - Words at fault: 'a mile out from the town house where the count was held' in n8
  - Why still open: Stage 2 measures this check and never repairs it; the whole-graph review decides on it.
- **I6** · unresolved · n19, n18 — With n0 known either way, n19 informs n18: n19's words place a change of officer at the top of the harbour staff just before the new post, which makes a turnover among the old staff — the long-serving assistant harbourmaster leaving — more likely.
  - n19: "Within weeks of the new harbourmaster taking up his office, Port Eldin harbour board put a paid engineer-storekeeper on wages at its dredging plant store."
  - n18: "Port Eldin's long-serving assistant harbourmaster was working as a dock gateman at Leith before the year was out."
  - Words at fault: 'the new harbourmaster taking up his office' in n19
  - Why still open: Stage 2 measures this check and never repairs it; the whole-graph review decides on it.
- **I7** · unresolved · n2, n4 — With n1, n5 known either way, n2 informs n4: n4 describes the very removal that n2's annual clearing would consist of, and limits it to loose paper by weight — so learning n4 holds makes it less likely that "spent poll stores" (kept in chests or locked cases) were in fact cleared out at the Whitsunday term, and vice versa.
  - n2: "Waste stationery and spent poll stores held in the Port Eldin town clerk's charge were cleared out once in the year, at the Whitsunday term."
  - n4: "The paper-mill carter who removed waste from the Port Eldin town clerk's stores took away loose paper by weight alone, leaving behind any chest or locked case set out with it."
  - Words at fault: 'leaving behind any chest or locked case set out with it' in n4
  - Why still open: Stage 2 measures this check and never repairs it; the whole-graph review decides on it.
- **I8** · unresolved · n9, n7 — With n10, n8 known either way, n9 informs n7: If the poll was taken entirely on proxy papers lodged in advance rather than at a station, there would be little occasion for sealed boxes to be carted in from the polling hall to the count, so n7 holding makes n9's unaccompanied box journey less likely (and vice versa).
  - n9: "The harbourmaster ballot boxes reached Port Eldin town house for the count on a handcart pushed by one man travelling with them unaccompanied."
  - n7: "Port Eldin's harbourmaster was polled wholly on proxy voting papers lodged before polling day, rather than by electors attending a station to mark papers."
  - Words at fault: 'wholly on proxy voting papers lodged before polling day' in n7
  - Why still open: Stage 2 measures this check and never repairs it; the whole-graph review decides on it.

### Definition — 1

A definition's parts must fit its rule read plainly: for AND, the whole is true only when every part is; for OR, whenever any part is. No two parts may be one fact.

- **I9** · unresolved · n17 — n17's parts do not fit its rule: the parts together: with every part as stated the whole is still open
  - n17: "Port Eldin harbour's paid roll saw one of three changes in the year: an officer's departure, a place passed to a lower-paid man, or a wage post opened."
  - Misfit: the parts together: with every part as stated the whole is still open — The whole only requires some departure, downgrade or new wage post on the paid roll; any other instance — a different officer leaving or another post created — would make it true with all three parts false.
  - Why still open: Stage 2's repairs ran out.

### Report reaches other claims — 2

A report must bear on its own claim only — not on another claim once its own is settled.

- **I10** · unresolved · n2-ve, n2 — With its own claim settled, true or false, the observation still bears on claim n3
  - n2-ve: "The Eldin Courier advertisement ledger enters a burgh notice offering waste paper out of the Port Eldin town clerk's stores, inserted in the week before Martinmas. Given this, the burgh's own advertised disposal of that waste falls at the November term rather than Whitsunday, and an insertion ledger is kept by date for charging, so the claim's odds fall powerfully."
  - n2: "Waste stationery and spent poll stores held in the Port Eldin town clerk's charge were cleared out once in the year, at the Whitsunday term."
  - Why still open: Stage 2's repairs ran out.
- **I11** · unresolved · n8-ve, n8 — With its own claim settled, true or false, the observation still bears on claim n7
  - n8-ve: "The burgh constable's patrol notebook enters him stationed at the hall on the Links for the whole harbourmaster polling day, off his town house beat. Given this, a constable kept out at the Links hall all that day, drawn away from the town house, is not ordered for an idle building, so the claim's odds rise dramatically."
  - n8: "Port Eldin's harbourmaster poll was taken in a hall lent on the Links, a mile out from the town house where the count was held."
  - Why still open: Stage 2's repairs ran out.

Checked, none found: Co-parent causes, Cross-strand coupling, Gate family, Link consistency, Part texts.

## Claim soundness

A claim or a link account that misleads on its own: it restates its cause, rules on the question, or leans on something unstated.

### Link mechanism — 1

A link's account must be about the two claims as stated, give a way the cause brings the outcome about, and keep both its halves inside the case's setting.

- **I12** · unresolved · n10->n9, n10, n9 — It rests on an unstated premise that a paid staff-sergeant means the corps can turn out no squad, giving no real route from the paid post to a single unaccompanied pusher.
  - n10->n9: "Should the cause hold, a corps resting on one salaried man lodged at the store turns out no squad for poll-day escort work, so moderately better odds the boxes went with a single pusher. Should it not, without a paid man kept at the store the corps depends on its members turning out in numbers, and such hands are readily lent for carrying duty, moderately lowering the chance one man travelled with the boxes alone."
  - n10: "The Port Eldin Volunteer corps kept a paid permanent staff-sergeant on the War Department's roll, quartered with his family in married lodgings at the corps store."
  - n9: "The harbourmaster ballot boxes reached Port Eldin town house for the count on a handcart pushed by one man travelling with them unaccompanied."
  - No mechanism: It rests on an unstated premise that a paid staff-sergeant means the corps can turn out no squad, giving no real route from the paid post to a single unaccompanied pusher.
  - Why still open: Stage 2's repairs ran out.

### Restatement — 1

A linked cause and outcome must be two different facts: the cause must not reword, deny or entail the outcome, and must be something that can bring it about.

- **I13** · unresolved · n7->n8, n7, n8 — Y is a standing venue arrangement — which hall was lent and how far it sat from the town house — unaffected by whether the votes came in by proxy.
  - n7->n8: "Should the cause hold, a poll taken wholly on papers lodged beforehand calls for no voting room at all, moderately lowering the chance a hall was borrowed on the Links. Should it not, electors coming in person to mark papers need a room hired for the day, moderately raising the chance a lent hall a mile out served."
  - n7: "Port Eldin's harbourmaster was polled wholly on proxy voting papers lodged before polling day, rather than by electors attending a station to mark papers."
  - n8: "Port Eldin's harbourmaster poll was taken in a hall lent on the Links, a mile out from the town house where the count was held."
  - Why still open: Stage 2's repairs ran out.

Checked, none found: Dangling reference, Duplicate claims, Inference in a claim, Missing text, Report restates its claim, Verdict wording.

## Wording

Rule-based wording faults: reserved strength words in the wrong band, near-certainty wording, a reused source, an empty text.

### Necessity words — 1

Near-certainty wording (“cannot”, “requires”, “only”) in a faint-to-moderate clause.

- **I14** · unresolved · n0->n3, n0, n3 — If_false (weak) says 'no call to' — near-certainty wording under a weak link
  - n0->n3: "Should the cause hold, a contest settled by interference with the boxes brings pressure to hold the papers back under lock, mildly lowering the chance they had left the clerk's keeping by summer. Should it not, a contest settled by honest counting raises no call to hold the papers back, so they are let go in the usual way, weakly raising that chance."
  - n0: "The Port Eldin harbourmaster election was decided by tampered ballot boxes"
  - n3: "The harbourmaster poll papers were gone from the Port Eldin town clerk's keeping by the summer that followed the poll."
  - Why still open: Stage 2's repairs ran out.

### Reused source — 1

One named source vouching for two claims, in starting-credence texts or reports.

- **I15** · unresolved · n1-ve, n2-ve — The named source 'martinmas' vouches for two different claims — one instance must never attest twice
  - n1-ve: "Hendry's receipts for the burgh grass parks are endorsed by the treasurer at each Martinmas term as carried straight to discharge of law business accounts. Given this, receipts are endorsed that way only where such modest park rents are the income actually answering the burgh's law accounts, so the claim's odds rise moderately."
  - n2-ve: "The Eldin Courier advertisement ledger enters a burgh notice offering waste paper out of the Port Eldin town clerk's stores, inserted in the week before Martinmas. Given this, the burgh's own advertised disposal of that waste falls at the November term rather than Whitsunday, and an insertion ledger is kept by date for charging, so the claim's odds fall powerfully."
  - Why still open: Stage 2's repairs ran out.

Checked, none found: Band words, Empty starting-credence text, Inference language, Shared invented entity.
