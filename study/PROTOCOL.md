# Human adjudication study — pre-registration (freeze before trial 1)

Study for "Rate–Distortion–Risk: Certified Deployment of Deterministic
Generative Image Codecs". Everything below is fixed before any label exists.
Nothing here may be changed after labeling starts; if something must change,
it is recorded as a dated amendment below the signature line.

## 1. Why

Every "semantic" quantity in the paper is currently defined by a DINOv2
distance. Two consequences:

* Construct validity is unproven. Reviewers flagged this in four rounds.
* The paper's loss `1{d(x, P(C(x))) > tau}` and its routing score
  `e0 = d(x, C(x))` are the same DINOv2 distance one JPEG-90 re-save apart,
  which is why `AUROC(e0 -> loss) >= 0.996`. That number is close to a
  tautology and a sharp reviewer will eventually say so.

Theorem 1 holds for **any** bounded loss computed on the calibration split.
So a human-defined loss can be substituted directly, and the guarantee
becomes a statement about human-judged harm rather than about a metric
threshold. That is the point of this study.

## 2. The instrument (frozen wording)

One question is used for every paired trial, whatever the pair is:

> **Do panels A and B show the same content?**

| key | level | meaning |
|---|---|---|
| `0` | same content, same rendering | no difference that would matter to anyone |
| `1` | same content, degraded rendering | softer, blurrier, noisier, different grain, mild colour shift. Every object, person, animal, count, spatial relation and action is preserved; any text is equally (il)legible in both panels |
| `2` | content altered locally | an object's identity or category changed; a face reads as a different person; a count of visible items changed; text or symbols replaced by different characters, invented glyphs, or shapes that are visibly not the same characters (**including** text illegible in both panels but built from visibly different glyph shapes); a salient attribute changed (colour of a named object, material, expression); a small object added or removed |
| `3` | content altered at scene level | the two panels would be described as different scenes, places or actions |
| `x` | cannot decide | |

The rubric is anchored on **semantic categories only** — identity, count,
legible text or glyph shape, object presence, salient attribute, action. It
is deliberately *not* anchored on any codec's error distribution and not on
`tau`: anchoring on the MSE codec's 95th percentile would train the metric
we are trying to escape back into the labels.

The localization block asks a different, forced-choice question:

> **In which highlighted box do the two panels differ more?** — cyan `1`,
> yellow `2`, cannot decide `x`.

## 3. Blocks and sample (1207 trials)

| block | n | pair shown | what it settles |
|---|---|---|---|
| training | 38 | design-split images only | rubric practice; **excluded from every statistic** |
| fidelity (certificate) | 400 | `x` vs delivered `P(C(x))` at CoD-Lite 0.0156 bpp | the human loss for Theorem 1 |
| anchor | 150 | same 50 images delivered by the MSE codec, 0.0039 and 0.0312 bpp | gives the human loss a scale, including the MSE reference the paper's `tau` is built from |
| premise | 120 | `x` vs `T x` — the *inputs*, never coded, **all six** orbit transforms | are the perturbations semantically benign to a human at all? |
| orbit | 240 | `C(x)` vs `C(Tx)`, 6 codecs, stratified over `S_max` deciles | does the orbit statistic track human-judged change? |
| localization | 194 | two boxes: direct-error map vs texture baseline | E6 in human units. **Note:** these trials are at 0.0039 and 0.0312 bpp, not at the certified 0.0156 tier, so localization is reported as evidence about the map in general and never as part of the certificate. |
| catch | 32 | identical pairs, and pairs of unrelated images | attention, reported never used to exclude |
| retest | 54 | repeats of earlier trials | intra-rater reliability |

Tier choice: 0.0156 bpp is the tier where routing has real work to do
(DINO-defined harm 17%). 0.0312 is degenerate (2.8%, no harmful image among
the several hundred lowest by `e0`, so any threshold certifies) and 0.0039 is
saturated. The saturated and degenerate tiers appear in the anchor block for
description only.

Sampling for the certificate block is an **unstratified uniform draw** of 400
of the 867 images; exchangeability of calibration and test is what the
theorem needs, and stratifying would break it. The orbit block is stratified
by `S_max` decile because it estimates a discrimination curve, never a
certificate.

## 4. Bias controls actually implemented

* Panels are labelled **A and B only**; side assignment is randomized per
  trial; no codec, rate, split, `e0`, `S_max` or any model score is displayed
  or present anywhere the page can read.
* Both panels are PNG with identical containers. The delivered object is
  still the JPEG-90 re-save; only the container is equalized, pixels are
  preserved exactly, so block artifacts cannot cue which panel is the codec
  output.
* `e0` deciles are **blocked** across the session, not merely shuffled:
  the realized Spearman correlation between trial position and `e0` in the
  certificate block is **+0.0008**, so leniency drift over a long session
  cannot correlate with the score the certificate is built on.
* Premise trials are interleaved uniformly through the orbit block rather
  than run as a run whose answer is always the same.
* Training trials **precede** the first scored trial of their block, so no
  scored label is produced before the rubric has been practised. Training
  trials whose source image also appears in the certificate block were
  removed rather than reordered: they cannot satisfy both that rule and the
  no-pre-exposure rule, and training enters no statistic.
* Retests are placed at least **112 trials** after their original, crossing
  into the next block where necessary; a retest that precedes its original
  measures nothing.
* Every panel is written by one identical process with ICC profiles and all
  metadata stripped, so no pair can render differently for colour-management
  reasons (137 panels carried a profile, 131 pairs carried one on a single
  side only).
* Browser storage is keyed by the bundle digest: progress recorded against
  any earlier build of the study is discarded rather than silently merged,
  and every exported row carries the bundle digest, rubric version, rater id
  and session start. The second-rater bundle carries its own digest.
* **No certificate trial is preceded by an anchor trial of the same source
  image.** The anchor block deliberately reuses 50 certificate images so the
  MSE reference is paired within image, but a rater who has already studied
  a source through another codec is not judging it fresh; 80 anchor trials
  were moved after their certificate sibling to remove that path into the
  primary endpoint. Anchors carry no `e0`, so moving them leaves the decile
  blocking intact (realized correlation after the edit: +0.0008).
* **Every stimulus and every trial id is an opaque salted token, every trial
  owns private copies of its two panels, and both panels of a pair are padded
  to an identical byte length.** Before this, `_a`/`_b` filename suffixes were
  a fixed role code on all 1228 trials, trial ids encoded block, codec, rate
  and `S_max` rank, a retest reused its original's exact URLs, and within a
  pair the coded panel compressed smaller, separating the two panels with
  100% accuracy in the network panel. None of these survive.
* Keyboard handling is layout-independent (`e.code`), ignores auto-repeat and
  modifier combinations, and refuses keys that are not options for the current
  question, so a mis-keyed trial cannot be recorded and then silently dropped.
* The two bundles are served on different ports and keep separate storage;
  opening one no longer destroys the other rater's session.
* 150 ms mask between trials; next trials preloaded; browser zoom disabled;
  neutral grey surround.

**Honest statement of what blinding does not buy.** The stimulus *is* the
score: `e0` is a monotone function of the very discrepancy the rater is asked
to judge, so label noise is necessarily correlated with `e0` and is largest
near the threshold. What bounds the damage is the conservative `x -> loss 1`
mapping and the adversarial-flip curve, not a claim that the tool hides a
number.

## 5. Pre-registered analysis decisions

1. **Primary loss** `l_H = 1{level in {2, 3}}`; `x` counts as loss 1.
2. **Primary endpoint**: the certificate at `alpha = 0.05`. `alpha = 0.02`
   and `0.10` are reported with their calibration event counts, never
   headlined — at these sample sizes `alpha = 0.02` rests on very few events.
3. **No exclusions of any kind.** Responses under 400 ms are flagged and
   reported, and the flagged-included analysis is primary. No session is
   voided on catch performance: discarding data because of the value of the
   labels would break the exchangeability the certificate rests on.
4. **Sensitivities, all reported**: strict `1{level = 3}`; graded
   `(0, 0, 0.5, 1)`. The graded form is deliberately not `level/3`, which is
   degenerate at very low rates where every reconstruction is at least
   level 1.
5. The 40 re-splits reuse one label set, so their spread is a **split range,
   not a confidence interval**. Interval estimates come from a cluster
   bootstrap over labeled images.
6. **Adversarial-flip breakdown curve** is reported: how many labels, chosen
   to be maximally unfavourable, must flip before the empirical risk exceeds
   `alpha`.
7. The empirical risk check is a **descriptive validity audit, not a test**:
   a marginal-in-expectation guarantee is expected to be exceeded on some
   splits.

### The computation, pinned

* Loss on image `i` at threshold `lambda`: `L_i(lambda) = l_i * 1{e0_i <= lambda}`.
* Threshold: `lambda_hat = max{ lambda in observed calibration scores :
  (sum_i L_i(lambda) + 1) / (n_cal + 1) <= alpha }`; if no calibration score
  satisfies it, `lambda_hat = -inf` and the policy ships nothing.
* **Ties**: the ship rule is `e0 <= lambda_hat`, inclusive, so all images tied
  at the threshold ship together.
* **Splits**: the 400 certificate images are permuted with
  `numpy.random.default_rng(20260813)` and cut 200 calibration / 200 test,
  repeated 40 times. Their spread is a split range, not a confidence interval.
* **Cannot decide** contributes `l = 1`.
* **Bootstrap**: cluster bootstrap over labeled images, `B = 2000`, seed
  20260813, resampling images with replacement and recomputing
  `lambda_hat`, ship fraction and risk end to end; 95% percentile interval.
* **Flip curve**: the `k` labels with the smallest `e0` that are currently 0
  are set to 1 (the maximally damaging choice), for `k = 0, 5, ..., 60`.

## 5b. Raters, and which one is primary (declared before any session)

Two rater roles are defined now, so that neither can be chosen after seeing
results:

* **Rater A — hypothesis-blind.** A colleague who has not read the paper and
  is told only the rubric. Bundle: `fc-labeling-r2/` (452 trials, the
  certificate block plus its training, catches and 20 retests; roughly
  45 minutes).
* **Rater B — the first author.** Full bundle, 1228 trials.

**Rule, fixed in advance: if Rater A completes the certificate block, Rater
A's labels are the primary loss and Rater B's are the reliability
comparison.** If no independent rater is available, Rater B is primary and
every statement is written as "this adjudicator", never "human observers".
The choice is made by availability, never by which labels give a better
certificate.

## 6. What this can and cannot claim

Can: "an adjudicator, blind to codec, rate, split and every model-derived
score, judged whether the delivered image showed altered content; with that
loss substituted into the calibration, the certified marginal rate of
human-judged harmful shipments is at most alpha."

Cannot, and the paper must say so explicitly: this certifies **one codec at
one rate** (CoD-Lite 0.0156 bpp), **one received condition** (JPEG-90), the
judgement of **the adjudicators who actually labeled**, and the **marginal
harm mass** `E[l_H(X) 1{ship}] <= alpha`. It is not a certificate for people
in general, not a conditional risk among shipped images, not a human
certification of the tiered ladder, and says nothing about medical,
biometric or legal imagery. The anchor, orbit, premise and localization
blocks are descriptive support, not certificates.

## 6b. Verification instead of quoted numbers

Positions and counts go stale on every rebuild, so this document does not
quote them. `python3 verify.py` recomputes every invariant above against the
delivered files and prints PASS/FAIL per item: panel existence and
uniqueness, opaque ids and filenames, equal byte size and identical PNG
chunk structure within each pair, absence of condition names in the
manifest, blocked directory listing, hash agreement with
`bundle_manifest.json`, training before scored trials, retest separation,
absence of pre-exposure, block contiguity, position-vs-`e0` correlation, and
distinctness of the certificate images. Both bundles pass as of the freeze
recorded below.

## 7. Freeze

A digest of this file alone would fix nothing: the stimuli, the trial order,
the sealed key and the analysis code could all still change. Run

    ./freeze.sh

which writes `FREEZE.txt` containing the SHA-256 of every component — this
protocol, the browser app, the trial manifest, the per-stimulus hash list
(`bundle_manifest.json`, 2902 files), the sealed answer key, and the analysis
script — and prints one root digest over all of them.

**Email that root digest to your supervisor before the first trial.** A hash
committed only to your own repository proves nothing against the objection it
exists to answer, because you control the repository.

Rater A (hypothesis-blind): ____________  session: ____________
Rater B (first author):     ____________  session: ____________

**Known limitation, stated rather than hidden:** anchor trials now always
follow their certificate sibling, so anchor labels come later in the session
by construction. Between-anchor comparisons (MSE vs the two other rates) stay
clean because the three anchor conditions are mutually randomized; the
anchor-versus-certificate contrast is confounded with session position and is
reported as descriptive only.

Frozen on: ____________  root digest: ____________________

---

## Amendment 1 (dated 2026-08-16, before any trial was labeled)

Recruitment changed from one local hypothesis-blind colleague to **several
remote trusted raters**, each labeling the same 438-trial certificate bundle
through a browser link (`fc-labeling-remote/`: identical sealed stimuli and
trial order; answers are written server-side after every screen, so a partial
session is preserved verbatim). The rules below are declared now, before any
label exists:

1. **Primary loss.** Per image, the primary human loss is the **majority**
   of the primary-loss values (`1{level in {2,3} or X}`) over all remote
   raters who completed the full certificate block; a tie counts as loss 1
   (conservative). If exactly one remote rater completes the block, their
   labels are primary. The author's own labels are never primary when at
   least one remote rater completes; they serve as the reliability
   comparison.
2. **Partial sessions** enter inter-rater agreement statistics but not the
   primary loss.
3. **No screening of raters on their labels.** Every completed session is
   included in the vote; catch-trial performance and response times are
   reported per rater, never used to exclude (the same exchangeability
   argument as rule 5.3).
4. Rater identity is a self-entered name; the mapping from names to real
   persons stays with the first author and is not published. Exported and
   published data contain only the pseudonym.
5. Everything else in this protocol is unchanged; the remote bundle root is
   recorded by `freeze.sh` alongside the other digests.

## Amendment 2 (dated 2026-08-16, one self-test answer by the author existed,
no external rater had started)

Phones and tablets are now admitted. On a coarse-pointer or narrow device the
two panels are presented **sequentially in place** (tapping the image
alternates A and B, with the current label shown in the corner) instead of
side by side; rubric, wording and response options are identical. Sequential
alternation is the flicker mode that is already available on desktop and is,
if anything, the more sensitive comparison method, so this cannot degrade the
loss definition. Every answer now records the device class and viewport size.
Pre-registered handling: the primary certificate pools all completed raters
as in Amendment 1; per-device harm rates are additionally reported
descriptively, and no rater is excluded or reweighted by device.

## Amendment 3 (dated 2026-08-16, before any external label; supersedes the
presentation claims of Amendment 2)

1. **Panel fixed in advance.** The panel consists of every remote rater who
   COMPLETES the certificate block by the deadline of **23:59 MSK,
   2026-08-23**, where completion means the deduplicated answers cover all
   400 certificate trial ids (not a row count). The consensus claim requires
   at least **3** complete raters; with 1-2 the result is reported in
   per-adjudicator wording, with 0 the study is descriptive only. The
   author's own sessions (pseudonyms listed in the frozen analysis script)
   never enter the panel; they form the reliability set. **No aggregate
   quantity is computed before the deadline**; the frozen analysis script
   refuses to run early, and interim monitoring is limited to answer counts
   (api/status).
2. **Frozen analysis.** `h12_panel_analysis.py` (hashed by freeze.sh)
   implements the entire pre-registered pipeline: last-write-wins
   deduplication within a rater, the completion rule above, majority loss
   with ties counting as harm, the paper's split family and tie-inclusive
   threshold, and the fixed set of side reports (per-rater certificates,
   strict-loss sensitivity, per-device harm rates, catch/retest QC, Fleiss
   kappa, side-bias check, flip curve). Anything not in that script is
   post-hoc and will be labeled as such.
3. **Presentation, corrected.** On phones the two panels are shown side by
   side by default (rotating to landscape enlarges them), with the
   sequential flicker view available on tap; on desktop, side by side with
   flicker on the space bar. The comparison method and screen size may
   affect the 1-versus-2 boundary; device class and viewport are recorded
   with every answer, per-device harm rates are reported, and no device is
   excluded or reweighted.
4. **Known residual channel, documented.** Within a pair, the two panels'
   total file sizes and chunk-type sequences are equal, but the IDAT chunk
   length still identifies the codec output for anyone parsing the PNG
   container. Eliminating it would require storing both panels uncompressed
   (~1.8x the bandwidth for every rater). Raters are hypothesis-blind, are
   never told a codec is involved, and interact only with rendered pixels,
   so this channel is accepted and disclosed rather than removed. The
   author-facing bundles share the same property and the same disclosure.
5. **Consent.** The intro screen now records consent: starting the session
   affirms voluntary participation, anonymous use of answers, reaction
   times and device class in a scientific publication under a pseudonym,
   and the right to request deletion. Whether an institutional
   ethics determination is required is to be confirmed with the supervisor
   before submission of the study's results.

## Amendment 4 (dated 2026-08-16, before any external label)

1. **Collection endpoint hardened.** The server no longer serves the
   collected answers or its own code over HTTP; the per-rater progress
   endpoint returns, to remote clients, only WHICH trial ids are stored
   (never the responses of any name); the status endpoint answers only on
   the researcher's machine; and a submitted answer is rejected unless its
   trial id belongs to the frozen manifest. Within the trusted-circle
   threat model, name spoofing by a person who holds the link remains
   possible and is accepted: the link is shared privately, raters are named
   acquaintances, and anomalous sessions would be visible in the QC report.
2. **Device views pre-registered.** Alongside the pooled primary
   certificate, the frozen analysis always reports pooled harm rates by
   device class and, when at least three panel members did >= 90% of their
   certificate trials on a desktop, a desktop-only subpanel certificate as
   a co-primary sensitivity.
3. **Shared presentation order, documented.** All raters see the same
   trial order (training first, e0-decile-blocked, retest separation
   enforced). A shared order makes any order effect common to the panel
   rather than averaging out across raters; the e0-blocking bounds its
   correlation with the score (realized rho = +0.0008), and the
   image-level consensus is unaffected by shifts that are common to all
   raters. Independently shuffled per-rater orders were considered and
   rejected because they cannot preserve the retest-separation and
   blocking constraints simultaneously in a 438-trial bundle.
4. Wording: the aggregated labels are a **panel-consensus adjudication
   set**, not ground truth about viewers in general.

## Amendment 5 (dated 2026-08-16, before any external label)

1. **Deadline is enforced by code, not prose.** The frozen analysis applies
   the cutoff (rows with server timestamps after 23:59 MSK 2026-08-23 are
   excluded and counted), refuses to print any aggregate before the
   deadline, and implements the 1-2-rater per-adjudicator branch. A
   synthetic end-to-end test (`h12_selftest.py`, log in the package)
   exercises the consensus branch, the per-adjudicator branch, the deadline
   exclusion, out-of-order revision handling, and every promised report.
2. **Participant tokens replace names.** Each rater receives a personal
   link carrying an opaque pre-issued token; the server rejects submissions
   from unknown tokens, stamps the bundle root and receive time itself, and
   the token-to-person mapping exists only in a file the researcher keeps
   offline. No name is collected at all, strengthening pseudonymization.
3. **Collected data live outside the served directory**, and static serving
   is restricted to an extension allow-list with resolved-path confinement,
   closing URL-normalization access to the answers.
4. **Consent is recorded**: starting the session writes a consent event
   with the token and timestamp. Data are pseudonymized (not anonymous);
   withdrawal with full deletion is available until the panel deadline by
   contacting the author; after analysis lock, only aggregate results are
   retained. Institutional determination is to be obtained BEFORE the first
   external label, and the final freeze happens after that answer.
5. **Corrections to Amendment 4 wording.** The position-versus-e0
   correlation in THIS 438-trial bundle is +0.0251 (the earlier +0.0008
   referred to the author's 1207-trial bundle); a small correlation limits
   only the confounding of order with the score - shared-order fatigue and
   learning effects remain and are a stated limitation of the common
   presentation order. The device subpanel is named desktop-DOMINANT
   (>= 90% desktop answers), not desktop-only.

## Amendment 6 (dated 2026-08-16, 23:09 MSK; written before any label
content or any aggregate was viewed)

1. **Early close of collection.** The panel deadline of Amendment 3.1 moves
   from 23:59 MSK 2026-08-23 to **23:10 MSK 2026-08-16**
   (2026-08-16T20:10:00Z). The panel rule itself is unchanged: the panel is
   every remote rater whose deduplicated answers cover all 400 certificate
   trial ids by the (now amended) deadline, author sessions excluded.
2. **Basis, label-blind.** At the moment of this amendment the only
   quantities ever inspected are the per-token answer counts of the interim
   monitor permitted by Amendment 3.1 (api/status): three external tokens at
   438-442 stored rows each (full coverage expected after the frozen
   deduplication), the author token at 438, and the fifth invited token at
   zero rows. No label content, no individual response, and no aggregate has
   been computed or seen by anyone. The close is motivated solely by these
   counts: every rater who started the study finished it, and the remaining
   invitee has not started.
3. **Consent of participants.** All three external completers sent written
   non-objection to the early close on 2026-08-16 (verbatim: "не возражаю
   против досрочного закрытия и подведения итогов"); the messages are kept
   with the offline token map. The author consents. The fifth invitee has
   contributed no data, so the close uses nothing of theirs and only ends
   their invitation window early; their written confirmation of
   non-participation will be appended here if and when received.
4. **Withdrawal window preserved.** The right of any rater to withdraw with
   full deletion stays open until the ORIGINAL deadline, 23:59 MSK
   2026-08-23. If a withdrawal arrives after the analysis has run, the
   frozen pipeline is re-run without that rater and the superseded numbers
   are discarded.
5. **Everything else unchanged.** The frozen analysis script, loss
   definitions, QC reports and disclosure plan are untouched; the analysis
   is run by the frozen h12_panel_analysis.py with the amended deadline
   passed through its documented --deadline argument. This amendment is
   covered by a re-run of freeze.sh, the new root digest is emailed to the
   supervisor, and the early close is disclosed wherever the study is
   reported.
