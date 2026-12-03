"""
suggested location for any utility methods or constants used across multiple stages
"""

from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from typing import Any

from google.cloud import storage as gcs
from loguru import logger

from cpg_flow import targets
from cpg_flow.metamist import get_metamist
from cpg_utils import Path
from cpg_utils.config import config_retrieve, try_get_ar_guid
from metamist.graphql import gql, query

GCS_CLIENT: gcs.Client | None = None


SG_QUERY = gql("""
    query ProjectSomalier($project: String!) {
        project(name: $project) {
            sequencingGroups {
                id
                type
                technology
                meta
                sample {
                    participant {
                        id
                        externalId
                        phenotypes
                    }
                }
                analyses(type: {eq: "somalier"}) {
                    outputs
                    meta
                }
            }
        }
    }
""")

ANALYSIS_QUERY = gql("""
    query SgAnalyses($project: String!, $sgIds: [String!]!) {
        project(name: $project) {
            sequencingGroups(id: {in_: $sgIds}) {
                id
                analyses(type: {in_: ["cram", "gvcf"]}) {
                    outputs
                    type
                    meta
                }
                sample {
                    externalId
                    participant {
                        externalId
                    }
                }
            }
        }
    }
""")

SOMALIER_RELATE_ANALYSES_QUERY = gql("""
    query SgSomalierRelateAnalyses($project: String!) {
        project(name: $project) {
            analyses(type: {in_: ["somalier_relate"]}) {
                id
                outputs
                type
                meta
                sequencingGroups {
                    id
                }
            }
        }
    }
""")

PEDIGREE_QUERY = gql("""
    query ProjectPedigree($project: String!) {
        project(name: $project) {
            pedigree
        }
    }
""")


def get_gcs_client():
    global GCS_CLIENT
    if GCS_CLIENT is None:
        GCS_CLIENT = gcs.Client()
    return GCS_CLIENT


def get_gcs_object_size(fullpath: str) -> int:
    """
    Get exact object size in GCS in GB, plus buffer for intermediate files.
    Returns 10 + buffer if the object is under 1GB.
    """
    buffer = config_retrieve(
        ['workflow', 'somalier_extract', 'storage_buffer'],
        20,
    )
    bucket_name, filepath = fullpath.removeprefix('gs://').split('/', 1)
    blob = get_gcs_client().bucket(bucket_name).blob(filepath)
    blob.reload()
    return max((blob.size // (1024**3), 10)) + buffer


@dataclass
class SgSomalierInfo:
    """Somalier fingerprint state for a single sequencing group."""

    sg_id: str
    participant_id: int
    participant_external_id: str
    somalier_path: str | Path | None


class SomalierIndex:
    """Dual-indexed view of somalier data: O(1) lookup by participant or sg_id."""

    def __init__(self, entries: list[SgSomalierInfo]):
        self.by_participant: dict[tuple[int, str], list[SgSomalierInfo]] = {}
        self.by_sg: dict[str, SgSomalierInfo] = {}
        for info in entries:
            self.by_participant.setdefault((info.participant_id, info.participant_external_id), []).append(info)
            self.by_sg[info.sg_id] = info


@dataclass(kw_only=True)
class SomalierFlag:
    """Generic flag class for somalier QC checks."""

    category: str | None = None
    # Sorted, underscore-joined SG IDs this flag involves: 'CPG001' for per-SG flags,
    # 'CPG002_CPG003' for pairwise ones. Set during reconciliation in record_somalier_flags.py.
    # Defaults to '' so older records without the field still deserialise; readers fall back to
    # deriving it from sg_id_1/sg_id_2.
    sequencing_group_key: str = ''
    date: str = field(default_factory=lambda: datetime.now(tz=UTC).isoformat(timespec='seconds'))
    ar_guid: str = field(default_factory=try_get_ar_guid)
    resolved: bool = False
    resolution_date: str | None = None
    # A resolution recorded by hand, rather than one inferred from the finding going away. Held
    # across runs while the finding recurs, and skipped by the report. `resolved` and
    # `resolution_date` are set alongside these, so a reader that knows nothing about manual
    # resolution still sees a resolved flag.
    manually_resolved: bool = False
    manual_resolution_reason: str | None = None
    manual_resolution_by: str | None = None


@dataclass(kw_only=True)
class SomalierSexInferenceFlag(SomalierFlag):
    """Somalier sex inference mismatch flag."""

    provided: str
    inferred: str
    mean_depth: float
    x_het_ratio: float  # the actual decision statistic
    x_depth_ratio: float  # ~1 XY, ~2 XX
    y_depth_ratio: float  # ~1 XY, ~0 YY
    x_sites: int  # <10 => no call attempted
    p_middling_ab: float  # >=0.06 => inference skipped


@dataclass(kw_only=True)
class SomalierSelfRelatednessFlag(SomalierFlag):
    """Somalier self-relatedness mismatch flag."""

    sg_id_1: str
    sg_id_2: str
    participant_external_id: str
    threshold: float
    relatedness: float
    ibs0: int
    ibs2: int


@dataclass(kw_only=True)
class SomalierRelatednessFlag(SomalierFlag):
    """Somalier relatedness mismatch flag."""

    sg_id_1: str
    sg_id_2: str
    family_external_id: str
    expected_relationship: str
    # The degree the measurement supports, from infer_degree. Not somalier's --infer output.
    inferred_relationship: str
    relatedness: float
    ibs0: int
    ibs2: int
    # 'conflict' or 'refinement', from relatedness_verdict. Stored so the report can classify a
    # flag without the pedigree. Empty on older records; readers treat those as conflicts.
    verdict: str = ''


@dataclass(frozen=True)
class QcFlag:
    """
    A CRAM QC metric outside its threshold, stored in SG meta under `cram_qc_flags`.

    Same shape as align-genotype's and rdrnaseq's QcFlag, so short- and long-read CRAM QC flags read alike.
    """

    flag: str
    value: float
    comparison: str
    threshold: float
    section: str
    date: str
    ar_guid: str
    # 'fail' = do not analyse without a decision; 'warn' = a human should look.
    severity: str = 'fail'
    resolved: bool = False
    resolution_date: str | None = None


# Threshold direction -> (comparison sign recorded on the flag, predicate for "breaches this threshold")
QC_DIRECTIONS: dict[str, tuple[str, Any]] = {
    'under': ('<', lambda val, thresh: val < thresh),
    'over': ('>', lambda val, thresh: val > thresh),
}
# Severity tiers, worst first, so a value breaching both is recorded once, as a fail.
QC_SEVERITIES: tuple[str, ...] = ('fail', 'warn')


def load_qc_thresholds(key: str) -> dict[str, dict[str, dict[str, float]]]:
    """
    Read [qc_thresholds.<key>.<severity>.<direction>] into {direction: {metric: {severity: threshold}}}.

    For long-read CRAM QC the key is the SG's platform, e.g. 'pacbio'.
    """
    thresholds: dict[str, dict[str, dict[str, float]]] = {direction: {} for direction in QC_DIRECTIONS}
    for severity in QC_SEVERITIES:
        for direction in QC_DIRECTIONS:
            configured = config_retrieve(['qc_thresholds', key, severity, direction], {})
            for metric, threshold in configured.items():
                thresholds[direction].setdefault(metric, {})[severity] = threshold
    return thresholds


def worst_qc_breach(val: float, tiers: dict[str, float], direction: str) -> tuple[str, float] | None:
    """Return (severity, threshold) of the most severe tier `val` breaches, else None."""
    _, breaches = QC_DIRECTIONS[direction]
    for severity in QC_SEVERITIES:
        if severity in tiers and breaches(val, tiers[severity]):
            return severity, tiers[severity]
    return None


# peddy's Ped.relation() vocabulary. Pinned here because the pedigree check compares these exact
# strings, so an upstream rename would silently reclassify flags.
PEDDY_RELATIONSHIPS = frozenset(
    {
        'cousins',
        'full siblings',
        'grandchild',
        'mom-dad',
        'niece/nephew',
        'parent-child',
        'related at unknown level',
        'siblings',
        'unknown',
        'unrelated',
    }
)

# What peddy reports for a pair in the same family with no recorded path between them. Distinct
# from 'unknown', which is our own fallback for a sample missing from the PED entirely.
UNSPECIFIED_RELATED = 'related at unknown level'

# peddy's string is accurate but reads as though the pedigree asserted something vague, when it
# means the pedigree holds no data for the pair. Display only: the stored relationship stays as
# peddy wrote it, since it is pinned in PEDDY_RELATIONSHIPS above and forms part of a flag's
# reconciliation identity.
NO_RELATIONSHIP_LABEL = 'No relationship provided'


def expected_relationship_label(relationship: str) -> str:
    """The expected relationship as a collaborator should read it."""
    return NO_RELATIONSHIP_LABEL if relationship == UNSPECIFIED_RELATED else relationship


def refine_expected_relationship(relation: str, family_1: str | None, family_2: str | None) -> str:
    """
    Reinterpret peddy's 'unrelated' for two individuals recorded in the same family.

    peddy returns 'unrelated' for any pair with no blood path, including two members of one family
    whose connecting links are simply not recorded. For those, the honest expectation is
    relatedness at some unspecified level rather than "expected unrelated".

    Only the name of the expectation changes; `relatedness_verdict` decides whether it is met.
    Co-parents are unaffected, as peddy reports a recorded mother and father as 'mom-dad'.
    """
    if relation == 'unrelated' and family_1 and family_1 == family_2:
        return UNSPECIFIED_RELATED
    return relation


# Relatedness degrees, derived from the kinship coefficient rather than from somalier's `--infer`
# pedigree reconstruction. --infer assumes high quality pairs with both parents present; pedigrees
# with only one recorded parent make it rewrite family IDs and invent parent links, which any
# downstream pedigree check then reads as truth.
DEGREE_IDENTICAL = 'identical'
DEGREE_PARENT_CHILD = 'parent-child'
DEGREE_SIBLINGS = 'siblings'
DEGREE_SECOND = 'second-degree'
DEGREE_THIRD = 'third-degree'
DEGREE_UNRELATED = 'unrelated'

# Kinship coefficient lower bounds. somalier reports relatedness on the 2*phi scale, where each
# successive degree halves: identical 1.0, first-degree 0.5, second 0.25, third 0.125. The bounds
# are the geometric midpoints between those expectations.
IDENTICAL_MIN_RELATEDNESS = 0.90
FIRST_DEGREE_MIN_RELATEDNESS = 0.354
SECOND_DEGREE_MIN_RELATEDNESS = 0.177
THIRD_DEGREE_MIN_RELATEDNESS = 0.088

# ibs0 splits the two first-degree relationships: a parent and child share an allele at every site,
# so ibs0 is ~0, while full siblings inherit different alleles at some. Expressed as a fraction of
# the sites compared so the threshold survives a different sites VCF.
PARENT_CHILD_MAX_IBS0_RATIO = 0.005


@dataclass(frozen=True)
class RelatednessBand:
    """
    One row of the report's relatedness legend. Display only.

    `threshold` is built from the constants above so the legend cannot drift from what
    `infer_degree` decides on. `label` and `examples` are hand-written: 'first-degree' has no
    DEGREE_* constant of its own, because infer_degree splits that band into parent-child and
    siblings on PARENT_CHILD_MAX_IBS0_RATIO, and no collaborator-friendly example list exists
    anywhere upstream. `expected` is hand-written too, but safely: it is the theoretical 2*phi
    anchor for each degree (1.0, 0.5, 0.25, 0.125, halving every step, per the comment above
    IDENTICAL_MIN_RELATEDNESS), not an independently tunable value, so it cannot drift the way
    a threshold can.
    """

    label: str
    expected: str
    threshold: str
    examples: str


RELATEDNESS_BANDS: tuple[RelatednessBand, ...] = (
    RelatednessBand(
        label=DEGREE_IDENTICAL,
        expected='~1.0',
        threshold=f'>= {IDENTICAL_MIN_RELATEDNESS}',
        examples='same individual, duplicate sample, or identical twins',
    ),
    RelatednessBand(
        label='first-degree',
        expected='~0.5',
        threshold=f'>= {FIRST_DEGREE_MIN_RELATEDNESS}',
        examples='parent-child (ibs0 near 0) or full siblings',
    ),
    RelatednessBand(
        label=DEGREE_SECOND,
        expected='~0.25',
        threshold=f'>= {SECOND_DEGREE_MIN_RELATEDNESS}',
        examples='half-siblings, grandparent, aunt/uncle, niece/nephew',
    ),
    RelatednessBand(
        label=DEGREE_THIRD,
        expected='~0.125',
        threshold=f'>= {THIRD_DEGREE_MIN_RELATEDNESS}',
        examples='first cousins, great-grandparent',
    ),
    RelatednessBand(
        label=DEGREE_UNRELATED,
        expected='~0',
        threshold=f'< {THIRD_DEGREE_MIN_RELATEDNESS}',
        examples='no detectable relationship',
    ),
)


def infer_degree(relatedness: float, ibs0: int, sites: int) -> str:
    """
    The relatedness degree the measurement supports, independent of any pedigree.

    `sites` is somalier's `n`, the number of sites the pair was compared at.
    """
    if relatedness >= IDENTICAL_MIN_RELATEDNESS:
        return DEGREE_IDENTICAL
    if relatedness >= FIRST_DEGREE_MIN_RELATEDNESS:
        ratio = (ibs0 / sites) if sites else 0.0
        return DEGREE_PARENT_CHILD if ratio <= PARENT_CHILD_MAX_IBS0_RATIO else DEGREE_SIBLINGS
    if relatedness >= SECOND_DEGREE_MIN_RELATEDNESS:
        return DEGREE_SECOND
    if relatedness >= THIRD_DEGREE_MIN_RELATEDNESS:
        return DEGREE_THIRD
    return DEGREE_UNRELATED


# Measured degrees consistent with each relationship a pedigree can state. peddy's 'siblings' means
# "shares at least one recorded parent", so it spans full and half siblings.
EXPECTED_DEGREES: dict[str, frozenset[str]] = {
    'parent-child': frozenset({DEGREE_PARENT_CHILD}),
    'full siblings': frozenset({DEGREE_SIBLINGS}),
    'siblings': frozenset({DEGREE_SIBLINGS, DEGREE_SECOND}),
    'grandchild': frozenset({DEGREE_SECOND}),
    'niece/nephew': frozenset({DEGREE_SECOND}),
    'cousins': frozenset({DEGREE_THIRD}),
    'mom-dad': frozenset({DEGREE_UNRELATED}),
    'unrelated': frozenset({DEGREE_UNRELATED}),
}

VERDICT_OK = 'ok'
VERDICT_CONFLICT = 'conflict'
VERDICT_REFINEMENT = 'refinement'


def expected_degrees(relationship: str) -> frozenset[str] | None:
    """
    The measured degrees consistent with the stated relationship, or None when the pedigree states
    nothing usable ('related at unknown level', or a sample missing from the pedigree entirely).
    """
    return EXPECTED_DEGREES.get(relationship)


def relatedness_verdict(relationship: str, measured: str) -> str:
    """
    Whether a measured degree agrees with the pedigree, contradicts it, or fills a gap in it.

    `relationship` is the expected relationship after `refine_expected_relationship`, so an
    unspecified expectation means the pedigree records no path between the pair. Any relatedness
    there is a plausible missing link, so it is a refinement -- except two identical genomes, which
    indicate a duplicate or swap rather than an omission. Measuring unrelated against an
    unspecified expectation says nothing, so it is not flagged.
    """
    acceptable = expected_degrees(relationship)
    if acceptable is None:
        if measured == DEGREE_IDENTICAL:
            return VERDICT_CONFLICT
        if measured == DEGREE_UNRELATED:
            return VERDICT_OK
        return VERDICT_REFINEMENT
    if measured in acceptable:
        return VERDICT_OK
    # Third-degree relatedness overlaps the cohort background distribution, so it cannot be
    # asserted between two families: 'unrelated' only survives refine_expected_relationship for a
    # cross-family pair, so that case is dropped entirely rather than reported. Co-parents are
    # within one family, where the same measurement is evidence of consanguinity in that family
    # unit, so those stay surfaced as refinements.
    if measured == DEGREE_THIRD and acceptable == frozenset({DEGREE_UNRELATED}):
        return VERDICT_REFINEMENT if relationship == 'mom-dad' else VERDICT_OK
    return VERDICT_CONFLICT


def convert_to_web_url(dataset_name: str, html_path: Path | str) -> str:
    """Convert a gs:// web-bucket path to the http(s) web URL."""
    # storage config is keyed on the main dataset, not the -test suffix
    dataset_name = dataset_name.removesuffix('-test')
    return str(html_path).replace(
        config_retrieve(['storage', dataset_name, 'web']),
        config_retrieve(['storage', dataset_name, 'web_url']),
    )


def current_sequencing_level() -> tuple[str, str]:
    """The (sequencing type, sequencing technology) this run is scoped to, from config."""
    return (
        config_retrieve(['workflow', 'sequencing_type']),
        config_retrieve(['workflow', 'sequencing_technology']),
    )


def check_sequencing_level(dataset: targets.Dataset) -> None:
    """
    Fail the run if any of the run's SGs in the dataset don't match the configured sequencing type and technology.

    The pedigree check, flags report and their output paths are all scoped by the configured type and technology, so
    running e.g. a long-read cohort with the short-read config would silently check and report on the wrong SGs.
    """
    expected = current_sequencing_level()
    mismatched = [
        f'{sg.id} ({sg.sequencing_type}, {sg.sequencing_technology})'
        for sg in dataset.get_sequencing_groups()
        if (sg.sequencing_type, sg.sequencing_technology) != expected
    ]
    if mismatched:
        raise ValueError(
            f'{dataset.name}: {len(mismatched)} SG(s) do not match the configured sequencing type and technology '
            f'{expected}: {", ".join(mismatched)}'
        )


def pedigree_base_html_path(dataset: targets.Dataset, seq_type: str, seq_tech: str) -> Path:
    """
    The static pedigree check page for one sequencing type and technology, overwritten by each run.

    Pedigree checks are scoped by type and technology, so each pair gets its own page.
    """
    return dataset.web_prefix() / 'somalier_checks' / 'pedigree' / seq_type / seq_tech / f'{dataset.name}.html'


def flags_report_base_html_path(dataset: targets.Dataset, seq_type: str, seq_tech: str) -> Path:
    """The static Somalier flags report for one sequencing type and technology, overwritten by each run."""
    return dataset.web_prefix() / 'somalier_flags' / seq_type / seq_tech / 'somalier_flags_report.html'


@cache
def _query_project_sgs(project: str) -> list[dict]:
    """Cached metamist query — returns raw response data."""
    resolved = get_metamist().get_metamist_proj(project)
    response = query(SG_QUERY, variables={'project': resolved})
    return response['project']['sequencingGroups']


def get_project_sequencing_levels(project: str) -> set[tuple[str, str]]:
    """The distinct (sequencing type, sequencing technology) pairs among the project's SGs."""
    return {(sg['type'], sg['technology']) for sg in _query_project_sgs(project)}


def get_project_sgs_and_fingerprints(project: str, filter_sgs: bool = False) -> SomalierIndex:
    """
    Query metamist for all SGs in the project with their somalier fingerprint status.

    The metamist query is cached, but fresh SgSomalierInfo instances are built each call.
    With filter_sgs, only SGs matching the configured sequencing type and technology are included.
    """
    raw_sgs = _query_project_sgs(project)

    entries = []
    for sg in raw_sgs:
        if filter_sgs:
            seq_type = sg['type']
            seq_tech = sg['technology']
            if seq_type != config_retrieve(['workflow', 'sequencing_type']):
                logger.debug(f'{sg["id"]}: skipping SG with sequencing type {seq_type}')
                continue
            if seq_tech != config_retrieve(['workflow', 'sequencing_technology']):
                logger.debug(f'{sg["id"]}: skipping SG with sequencing technology {seq_tech}')
                continue
        sg_id = sg['id']
        participant = (sg.get('sample') or {}).get('participant')
        if participant is None:
            # Without a participant an SG can't be identity- or pedigree-checked. Test projects hold such samples,
            # so they're skipped there; in any other project it's a data problem and stops the run.
            if config_retrieve(['workflow', 'access_level'], default=None) != 'test':
                raise ValueError(
                    f'{sg_id}: sample has no participant in Metamist. Skipping SGs without a participant is only '
                    'allowed in test.'
                )
            logger.warning(
                f'{sg_id}: sample has no participant in Metamist, skipping (only allowed in test, access_level=test)'
            )
            continue
        participant_id = participant['id']
        participant_external_id = participant['externalId']
        analyses = sg['analyses']
        somalier_path = analyses[0]['outputs'].get('path') if analyses else None
        entries.append(SgSomalierInfo(sg_id, participant_id, participant_external_id, somalier_path))

    return SomalierIndex(entries)


# Metamist records consanguinity against the child of the union, in the participant phenotypes dict
CONSANGUINITY_PHENOTYPE = 'consanguinity'


def consanguineous_sg_ids(sgs: list[dict]) -> set[str]:
    """
    The SG IDs in an SG_QUERY response whose participant records a consanguineous union.

    Only the literal 1 counts. An absent key, a '0', or any other value is treated as not
    recorded, so an unknown union keeps its flag instead of being quietly excused: a dataset that
    has never supplied the field should lose no flags at all.
    """
    consanguineous = set()
    for sg in sgs:
        participant = ((sg.get('sample') or {}).get('participant')) or {}
        phenotypes = participant.get('phenotypes') or {}
        value = next(
            (v for k, v in phenotypes.items() if k.strip().lower() == CONSANGUINITY_PHENOTYPE),
            None,
        )
        if str(value).strip() == '1':
            consanguineous.add(sg['id'])
    return consanguineous


def get_project_consanguineous_sg_ids(project: str) -> set[str]:
    """SG IDs whose participant is recorded as the product of a consanguineous union."""
    return consanguineous_sg_ids(_query_project_sgs(project))


CONTAMINATED_FLAG = 'FREEMIX'


def contaminated_sg_ids(sgs: list[dict]) -> set[str]:
    """
    The SG IDs in an SG_QUERY response whose cram_qc_flags include an unresolved contamination flag.
    """
    cram_qc_flags_key = 'cram_qc_flags'
    contaminated = set()
    for sg in sgs:
        if any(
            flag['flag'] == CONTAMINATED_FLAG and flag['resolved'] is False
            for flag in (sg.get('meta') or {}).get(cram_qc_flags_key, [])
        ):
            contaminated.add(sg['id'])
    return contaminated


def get_project_contaminated_sg_ids(project: str) -> set[str]:
    """SG IDs whose participant is recorded as contaminated."""
    return contaminated_sg_ids(_query_project_sgs(project))


def find_sgids_without_somalier(index: SomalierIndex) -> set[str]:
    """Find all SG IDs that don't have a somalier fingerprint."""
    return {info.sg_id for info in index.by_sg.values() if info.somalier_path is None}


def _select_best_file_for_sg(analyses: list[dict]) -> str | None:
    """Pick the highest-priority analysis output, CRAM before gVCF by default."""
    priority = config_retrieve(
        ['somalier_extract', 'priority'],
        ['cram', 'gvcf'],
    )

    buckets: dict[str, list[str]] = {'cram': [], 'gvcf': []}

    for analysis in analyses:
        output = (analysis.get('outputs') or {}).get('path', '')
        if not output:
            continue
        if analysis.get('meta', {}).get('joint_called', False):
            continue

        analysis_type = analysis.get('type', '')
        if analysis_type == 'cram':
            buckets['cram'].append(output)
        elif analysis_type == 'gvcf':
            buckets['gvcf'].append(output)

    for file_type in priority:
        if buckets.get(file_type):
            return buckets[file_type][0]
    return None


@cache
def select_somalier_extract_targets(project: str, sgids: tuple[str, ...]) -> tuple[dict[str, str], dict[str, dict]]:
    """
    Select the best somalier extraction source file for each SG ID.

    Returns ({sg_id: source_file_path}, {sg_id: external IDs}) for SGs with a suitable file.
    """
    resolved = get_metamist().get_metamist_proj(project)
    response = query(ANALYSIS_QUERY, variables={'project': resolved, 'sgIds': list(sgids)})

    sg_id_map: dict[str, dict] = {}
    targets: dict[str, str] = {}
    for sg in response['project']['sequencingGroups']:
        sg_id = sg['id']
        best_file = _select_best_file_for_sg(sg.get('analyses', []))
        if best_file:
            targets[sg_id] = best_file
            sg_id_map[sg_id] = {
                'sample_external_id': sg['sample']['externalId'],
                'participant_external_id': sg['sample']['participant']['externalId'],
            }
        else:
            logger.warning(f'{sg_id}: no suitable file found for somalier extraction')

    return targets, sg_id_map


@cache
def get_somalier_relate_analyses(project: str) -> list[dict]:
    """
    Retrieve all somalier relate analyses for the given project.
    """
    resolved = get_metamist().get_metamist_proj(project)
    response = query(SOMALIER_RELATE_ANALYSES_QUERY, variables={'project': resolved})
    return response['project']['analyses']


@cache
def get_project_pedigree(project: str) -> list[dict]:
    """
    Query metamist for the full project pedigree, including unsequenced individuals.

    Each row has family_id, individual_id, paternal_id, maternal_id, sex and affected.
    """
    resolved = get_metamist().get_metamist_proj(project)
    response = query(PEDIGREE_QUERY, variables={'project': resolved})
    return response['project']['pedigree']


def build_ped_content(
    project: str,
    index: SomalierIndex,
) -> str:
    """
    Build tab-delimited 6-column PED content, using SG IDs as individual identifiers.

    Participants with SGs get one row per SG; unsequenced individuals keep their participant ID.
    Paternal/maternal IDs are substituted with SG IDs where possible.
    """
    pedigree = get_project_pedigree(project)

    participant_to_sgs: dict[str, list[str]] = {}
    for info in index.by_sg.values():
        participant_to_sgs.setdefault(info.participant_external_id, []).append(info.sg_id)

    # parent columns hold a single ID, so pick one SG per participant
    participant_to_primary_sg: dict[str, str] = {}
    for participant_id, sg_ids in participant_to_sgs.items():
        participant_to_primary_sg[participant_id] = sorted(sg_ids)[0]

    def _resolve_id(individual_id: str | None) -> str | None:
        if individual_id is None:
            return None
        return participant_to_primary_sg.get(individual_id, individual_id)

    lines = []
    for row in pedigree:
        individual_id = row['individual_id']
        family_id = row['family_id']
        paternal_id = _resolve_id(row.get('paternal_id')) or '0'
        maternal_id = _resolve_id(row.get('maternal_id')) or '0'
        sex = row.get('sex', 0)
        affected = row.get('affected', -9)

        sg_id_list = participant_to_sgs.get(individual_id)
        if sg_id_list:
            for sg_id in sorted(sg_id_list):
                lines.append(f'{family_id}\t{sg_id}\t{paternal_id}\t{maternal_id}\t{sex}\t{affected}')
        else:
            lines.append(f'{family_id}\t{individual_id}\t{paternal_id}\t{maternal_id}\t{sex}\t{affected}')

    return '\n'.join(lines) + '\n'


def sg_ids_tag(sg_ids: list[str]) -> str:
    """Sorted, underscore-joined SG IDs for use in output file names."""
    return '_'.join(sorted(sg_ids))
