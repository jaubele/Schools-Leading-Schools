# Schools Leading Schools (Orange County)

A county-level adaptation of the "States Leading States" idea: match schools that are
similar on **context** (funding, demographics, community, health) but differ on an
**outcome**, so a stronger school can be a peer for one that wants to improve.

**Approach:** cluster schools on context variables only, then rank outcomes *within*
each cluster. Outcomes never enter the matching.

## Status

Proof of concept: **chronic absenteeism** (school level, all students, 2025-26) is
implemented end to end. Context data (enrollment, finance, ACS, health) and the
clustering step are next.

## Layout

```
src/slschools/
  config.py        paths, constants, data-source registry (SOURCES)
  utils.py         safe_merge (validated joins)
  acquire/         one module per source (download + load)
  clean/           cde_quirks.py: delimiter drift, '*' suppression, CDS padding
  features/ match/ analysis/   (stubs, to build)
scripts/           runnable steps, in order
tests/             pytest, synthetic data only
data/              raw / interim / processed (NOT committed)
```

## Run

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
python scripts/01_build_spine.py             # school directory -> data/interim/spine.parquet
python scripts/02_chronic_absenteeism.py     # downloads, cleans, writes data/interim/
python scripts/03_outcome_table.py           # comparable schools + outcome -> data/processed/
python scripts/04_enrollment.py              # size + demographic shares -> data/interim/
python scripts/05_finance.py                 # school-level per-pupil spending -> data/interim/
python scripts/06_staffing.py                # teacher experience -> data/interim/
python scripts/07_geocode_tracts.py          # school -> Census tract -> data/interim/
python scripts/08_acs.py                     # ACS tract measures -> data/interim/ (downloads ~500 MB)
python scripts/09_places.py                  # CDC PLACES health measures -> data/interim/
python scripts/10_context_matrix.py          # all context -> data/processed/context_matrix.parquet
python scripts/11_peer_groups.py             # clusters + nearest-neighbour peers -> data/processed/
python scripts/12_evaluate_and_rank.py       # do peers predict the outcome? rank gaps vs peers
python scripts/13_significance.py            # which gaps exceed chance? tiers + selectivity
```

## Outcomes

| outcome | source | script | rate |
|---|---|---|---|
| chronic absence | CDE chronic absenteeism file | `02_chronic_absenteeism.py`, `03`, `12`, `13` | students chronically absent / eligible enrollment |
| English language arts and mathematics | CAASPP Smarter Balanced county research file (`caaspp-elpac.ets.org`), percent meeting or exceeding standard, higher is better | `02c_caaspp_ela.py`, `17_caaspp_ela_gaps.py` (both tests come from the same county file) | students meeting standard / students tested with scores |
| suspension | CDE suspension file (`discipline/suspension26.txt`) | `02b_suspension.py`, `16_suspension_gaps.py` | students suspended at least once / cumulative enrollment |

Peers are chosen from context only, so the same peers serve every outcome; each outcome gets its
own gaps and its own peer-to-peer spread (tau: 3.9 points for absence, 0.9 for suspension, 9.7 for English language arts, 10.7 for mathematics; peers predict ELA with correlation 0.83, 68% better than the same-grade-span average).
`14_export_explorer.py` writes both into `schools.json`, and the page's Outcome selector switches
between them. Suspension rates are low and skewed (median 0.8%, 21% of schools at 0), so the
normal-approximation significance test is rougher than for absence. Peers predict suspension with
correlation 0.73 (21% better than the same-grade-span average).

## Distance methods (tested, read-only comparison in `scripts/15_compare_distance_metrics.py`)

`peer_sets(..., metric=...)` supports three distances; the default is `euclidean`.

| metric | what it does | corr. with actual rate | mean abs. error (pts) |
|---|---|---|---|
| `euclidean` | within-grade-level z-scores, equal weight per feature group, Euclidean distance | 0.705 | 3.32 |
| `hybrid` | whiten (Ledoit-Wolf) within each group, then equal weight per group | 0.692 | 3.41 |
| `mahalanobis` | whiten all 16 measures together, no group weights | 0.631 | 3.71 |

Absenteeism is never used to pick peers; it is only used to evaluate them (548 schools with peers
under all three metrics). Paired bootstrap of the absolute error: hybrid vs euclidean +0.09 pts
(95% CI -0.02 to +0.19, not distinguishable); mahalanobis is worse than both. Of 182 clear gaps
under euclidean, 138 (hybrid) and 118 (mahalanobis) stay clear in the same direction; none flip.

## How peers are defined

- Schools are matched **only with schools serving the same grade span** (K-5 with K-5,
  9-12 with 9-12; TK is treated as K). Spans with fewer than 6 schools get no peers and are listed.
- **District-run schools are compared only with other district-run schools**, never with charters.
  Charter schools are compared with every school in their span (too few charters to compare among
  themselves). A school needs at least 6 schools in its comparison pool, or it gets no peers.
- Matching uses context only (resources, students, community; equal weight per group).
  Race/ethnicity shares are deliberately excluded from matching.
- Reference values are cleaned of statistical outliers (robust z > 4); flagged schools are
  listed for review, not ranked. Matching never sees outcomes.

## CDE data quirks handled

- Delimiter varies between releases (detected from the header).
- `*` marks suppressed values; flagged before numeric conversion.
- CDS codes are read as strings and zero-padded (county 2 + district 5 + school 7).
- State/county/district aggregate rows and subgroup rows are filtered out.
- District records in the directory (school name "No Data") and non-comparable settings
  (continuation, community day, alternative, special ed, preschool, adult) are excluded
  from the comparison set via the `is_comparable` flag.

## Data

Data files are public but not committed. See `SOURCES` in `src/slschools/config.py`
for each source's URL and reference year.
