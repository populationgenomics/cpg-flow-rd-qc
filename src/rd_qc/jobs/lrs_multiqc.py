"""
Batch jobs to run MultiQC over long-read CRAM QC, check thresholds, and record QC flags.

Ported from cpg-flow-rdrnaseq's jobs/multiqc.py: inputs are the dataset's registered `cram_qc` analyses and the
ingested mosdepth `qc` analyses, rather than stage inputs, so SGs whose QC ran in an earlier workflow run are still
included.
"""

import json
from collections import defaultdict
from datetime import datetime
from os.path import basename

from hailtop.batch import Batch, Resource, ResourceFile
from hailtop.batch.job import Job
from loguru import logger

from cpg_flow import resources, targets, utils
from cpg_utils import Path, config, hail_batch
from metamist.graphql import gql, query

QC_ANALYSES_QUERY = gql(
    """
    query QcAnalyses($dataset: String!) {
        project(name: $dataset) {
            analyses(active: {eq: true}, type: {in_: ["cram_qc", "qc"]}, status: {eq: COMPLETED}) {
                type
                outputs
                meta
                timestampCompleted
                sequencingGroups {
                    id
                }
            }
        }
    }
""",
)

# mosdepth is not run here: its outputs come with the long-read data and are ingested as `qc` analyses with
# meta.tool set to this.
MOSDEPTH_TOOL = 'mosdepth'

# VerifyBamID's marker-site pileup: read by the check job for site-based depth, not by MultiQC
PILEUP_SUFFIX = '.marker-sites.pileup'

# Files written next to a registered output, found by name: {registered suffix: [companion suffixes]}
COMPANION_SUFFIXES = {
    '.mosdepth.global.dist.txt': ['.mosdepth.summary.txt'],
    '.mosdepth.summary.txt': ['.mosdepth.global.dist.txt'],
}


def _analysis_files(analysis: dict) -> tuple[str, list[str]] | None:
    """
    The (source, file paths) of an analysis MultiQC reads, or None for any other analysis.

    A `cram_qc` analysis's QC files are its secondary files (see LongReadCramQcRegistration); its primary output is the
    CRAM itself, which isn't one. `cram_qc` analyses without secondary files, such as LongReadMultiQC's own report
    registrations, are skipped. An ingested mosdepth `qc` analysis's file is its primary output.
    """
    outputs = analysis.get('outputs') or {}
    if analysis['type'] == 'cram_qc':
        secondary = outputs.get('secondary_files') or {}
        paths = [entry['path'] for entry in secondary.values() if entry.get('path')]
        return ('cram_qc', paths) if paths else None
    if analysis['type'] == 'qc' and (analysis.get('meta') or {}).get('tool') == MOSDEPTH_TOOL and outputs.get('path'):
        return f'{MOSDEPTH_TOOL}:{basename(outputs["path"]).split(".", 1)[-1]}', [outputs['path']]
    return None


def _get_registered_qc_paths(dataset_name: str) -> dict[str, list[str]]:
    """
    Query Metamist for the dataset's registered long-read QC files: each SG's `cram_qc` secondary files, and the
    ingested mosdepth outputs.

    Returns {SG ID: [file paths]}, taking the latest analysis per SG per source, so a newer `cram_qc` analysis
    replaces an older one, and mosdepth's dist and summary files are each kept.
    """
    result = query(QC_ANALYSES_QUERY, variables={'dataset': dataset_name})

    latest: dict[tuple[str, str], tuple[str, list[str]]] = {}
    for analysis in result.get('project', {}).get('analyses', []):
        found = _analysis_files(analysis)
        if found is None:
            continue
        sg_ids = [sg['id'] for sg in analysis.get('sequencingGroups', [])]
        if len(sg_ids) != 1:
            continue
        source, paths = found
        key = (sg_ids[0], source)
        ts = analysis.get('timestampCompleted', '')
        if key not in latest or ts > latest[key][0]:
            latest[key] = (ts, paths)

    sg_paths: dict[str, list[str]] = defaultdict(list)
    for (sg_id, _source), (_ts, paths) in latest.items():
        sg_paths[sg_id].extend(paths)
    return dict(sg_paths)


def _multiqc_name(sg_id: str, path: str) -> str:
    """
    The file name MultiQC sees for a QC input.

    Ingested mosdepth outputs keep their upstream names (e.g. pipeface's `CPG123_EXT.hg38.mosdepth.depth.txt`), which
    MultiQC's mosdepth module doesn't recognise and whose prefix isn't the SG ID. They're renamed to
    `<SG ID>.mosdepth.global.dist.txt` or, for the per-contig summary table pipeface writes, `.mosdepth.summary.txt`.
    Everything else keeps its own name, which already starts with the SG ID.
    """
    name = basename(path)
    if '.mosdepth.' not in name:
        return name
    if name.endswith('.global.dist.txt'):
        return f'{sg_id}.mosdepth.global.dist.txt'
    return f'{sg_id}.mosdepth.summary.txt'


def _add_companion_paths(sg_paths: dict[str, list[str]]) -> None:
    """Add the files written next to each registered output (see COMPANION_SUFFIXES), if they exist."""
    for paths in sg_paths.values():
        for path in list(paths):
            for suffix, companions in COMPANION_SUFFIXES.items():
                if not path.endswith(suffix):
                    continue
                for companion in companions:
                    companion_path = path.removesuffix(suffix) + companion
                    if companion_path not in paths and utils.can_reuse(companion_path):
                        paths.append(companion_path)


def lrs_multiqc(
    dataset: targets.Dataset,
    outputs: dict[str, Path],
    out_html_url: str,
    label: str,
    job_attrs: dict,
    current_paths: dict[str, list[str]] | None = None,
) -> list[Job]:
    """
    Run MultiQC, then check thresholds, then record flags in Metamist.

    All three jobs are returned, so a stage depending on this one waits for the flags to be written.
    `label` sets the SG meta key the flags go into: 'CRAM' -> 'cram_qc_flags'.

    `current_paths` are this run's QC outputs, {SG ID: [paths]}. Metamist is queried while the workflow is built,
    before this batch has registered them, so without these an SG's first QC run would be left out.
    """
    batch_instance = hail_batch.get_batch()
    tmp_prefix = dataset.tmp_prefix() / 'multiqc' / 'long_read'
    dataset_name = config.dataset_for_access_level(dataset.name)
    # Every SG in the run, not just those with an external ID, so the record job reconciles all of them
    sequencing_group_id_map = {sg.id: sg.rich_id for sg in dataset.get_sequencing_groups()}

    sg_paths = _get_registered_qc_paths(dataset_name)
    _add_companion_paths(sg_paths)
    for sg_id, paths in (current_paths or {}).items():
        sg_paths.setdefault(sg_id, [])
        sg_paths[sg_id].extend(p for p in paths if p not in sg_paths[sg_id])
    logger.info(f'Long-read MultiQC for {dataset.name}: {len(sg_paths)} SGs with QC outputs')

    all_paths = {p for sg_files in sg_paths.values() for p in sg_files}
    if not all_paths:
        logger.warning(f'No long-read QC outputs found for dataset {dataset.name}, skipping MultiQC')
        return []

    title = f'MultiQC [Long-read {label}]'

    mqc_j = batch_instance.new_bash_job(title, job_attrs | {'tool': 'MultiQC'})
    mqc_j.image(config.config_retrieve(['images', 'multiqc']))
    mqc_j.cpu(8)
    mqc_j.storage('20Gi')

    run_date = datetime.now().astimezone().strftime('%Y-%m-%d')
    sg_id_mapping_file_path = tmp_prefix / f'{run_date}_rename-sg-map.tsv'
    if not config.config_retrieve(['workflow', 'dry_run'], False):
        with sg_id_mapping_file_path.open('w') as fh:
            for sgid, new_sgid in sequencing_group_id_map.items():
                fh.write('\t'.join([sgid, new_sgid]) + '\n')
    sg_id_mapping_file = batch_instance.read_input(sg_id_mapping_file_path)

    # The files the check job reads itself rather than through MultiQC, written alongside the rename map. The check
    # job opens these GCS paths directly, so they're passed as one manifest rather than localised one by one.
    qc_files_path = tmp_prefix / f'{run_date}_qc-files.json'
    qc_files = {
        'marker_sites_bed': f'{config.config_retrieve(["references", "contam_svd_prefix"])}.bed',
        'sgs': {
            sg_id: {
                'idxstats': next((p for p in paths if p.endswith('.idxstats')), None),
                'marker_site_pileup': next((p for p in paths if p.endswith(PILEUP_SUFFIX)), None),
            }
            for sg_id, paths in sorted(sg_paths.items())
        },
    }
    if not config.config_retrieve(['workflow', 'dry_run'], False):
        with qc_files_path.open('w') as fh:
            json.dump(qc_files, fh, indent=2)
    qc_files_manifest = batch_instance.read_input(qc_files_path)

    # Copy each input to a clean name. Localised Batch inputs carry a random prefix (e.g. 'oCwHE.'), which MultiQC
    # would take into the sample name, splitting one SG across rows. Marker-site pileups aren't MultiQC inputs: only
    # the check job reads them.
    copy_inputs = '\n'.join(
        f'cp {batch_instance.read_input(p)} qc_inputs/{_multiqc_name(sg_id, p)}'
        for sg_id, paths in sorted(sg_paths.items())
        for p in sorted(set(paths))
        if not p.endswith(PILEUP_SUFFIX)
    )

    endings = ', '.join(['.mosdepth', '.samtools-stats', '.verify-bamid.selfSM', '.idxstats'])

    # Hide what long-read data leaves empty or misleading (IDs from MultiQC 1.33):
    # - samtools stats runs on a sample of mapped reads, so its % mapped is always ~100% and its alignment stats are
    #   all zero bar mapped bases (no pairs, duplicates or unmapped reads). The real % mapped comes from idxstats.
    # - VerifyBamID reads a pileup with no BAM header, so read group and read count are NA.
    hidden_columns = (
        "{'Samtools: stats': {reads_mapped_percent: false}, verifybamid-table: {RG: false, '#READS': false}}"
    )
    removed_sections = '[samtools-stats, samtools-stats-alignment]'

    mqc_j.command(
        f"""
        mkdir -p qc_inputs
        {copy_inputs}

        multiqc -f qc_inputs -o output \\
        --replace-names {sg_id_mapping_file} \\
        --title "{title} for dataset <b>{dataset.name}</b>" \\
        --filename report.html \\
        --cl-config "extra_fn_clean_exts: [{endings}]" \\
        --cl-config "max_table_rows: 10000" \\
        --cl-config "log_filesize_limit: 2000000000" \\
        --cl-config "use_filename_as_sample_name: [verifybamid/selfsm]" \\
        --cl-config "table_columns_visible: {hidden_columns}" \\
        --cl-config "remove_sections: {removed_sections}"

        cp output/report.html {mqc_j.html}
        cp output/report_data/multiqc_data.json {mqc_j.json}
        """
    )
    mqc_j.command(f'echo "HTML URL: {out_html_url}"')

    batch_instance.write_output(mqc_j.html, str(outputs['html']))
    batch_instance.write_output(mqc_j.html, str(outputs['latest']))
    batch_instance.write_output(mqc_j.json, str(outputs['json']))
    all_jobs: list[Job] = [mqc_j]

    check_j = _check_report_job(
        b=batch_instance,
        multiqc_json_file=mqc_j.json,
        multiqc_html_url=out_html_url,
        rich_id_map=sequencing_group_id_map,
        dataset_name=dataset.name,
        label=label,
        out_checks_path=outputs['checks'],
        qc_files_manifest=qc_files_manifest,
        job_attrs=job_attrs,
    )
    check_j.depends_on(mqc_j)
    all_jobs.append(check_j)

    record_j = _record_qc_flags_job(
        b=batch_instance,
        dataset_name=dataset.name,
        label=label,
        sg_id_mapping_file=sg_id_mapping_file,
        check_multiqc_json_file=check_j.output,
        job_attrs=job_attrs,
    )
    record_j.depends_on(check_j)
    all_jobs.append(record_j)

    return all_jobs


def _rich_sequencing_group_id_seds(
    rich_id_map: dict[str, str],
    file_names: list[str | Resource | ResourceFile],
) -> str:
    """Extend sequencing group IDs in files with external IDs via sed."""
    cmd = ''
    for sgid, rich_sgid in rich_id_map.items():
        for fname in file_names:
            cmd += f"sed -iBAK 's/{sgid}/{rich_sgid}/g' {fname}\n"
    return cmd


def _check_report_job(
    b: Batch,
    multiqc_json_file: Resource | ResourceFile,
    dataset_name: str,
    multiqc_html_url: str,
    label: str,
    out_checks_path: Path,
    qc_files_manifest: Resource | ResourceFile,
    rich_id_map: dict[str, str] | None = None,
    job_attrs: dict | None = None,
) -> Job:
    """
    Check the MultiQC JSON against the platform thresholds, and send a Slack summary if configured.

    `qc_files_manifest` lists, per SG, the idxstats (for reads_mapped_percent) and the VerifyBamID marker-site pileup
    (for the site-based median coverage and % >=20x), plus the marker BED for the site count. check_lrs_qc reads them
    directly, so these metrics land on the same sample as the others rather than in separate MultiQC rows.
    """
    title = f'MultiQC [Long-read {label}]'
    check_j = b.new_job(f'{title} check', (job_attrs or {}) | {'tool': 'python'})
    resources.STANDARD.set_resources(j=check_j, ncpu=2)
    check_j.image(config.config_retrieve(['workflow', 'driver_image']))

    send_to_slack = config.config_retrieve(['lrs_qc', 'multiqc', 'send_to_slack'], True)

    cmd = f"""\
    {_rich_sequencing_group_id_seds(rich_id_map, [multiqc_json_file]) if rich_id_map else ''}

    python3 -m rd_qc.scripts.check_lrs_qc \\
    --multiqc-json {multiqc_json_file} \\
    --html-url {multiqc_html_url} \\
    --dataset {dataset_name} \\
    --title "{title}" \\
    --{'' if send_to_slack else 'no-'}send-to-slack \\
    --qc-files {qc_files_manifest} \\
    --output-json {check_j.output}
    """

    check_j.command(cmd)
    b.write_output(check_j.output, str(out_checks_path))
    return check_j


def _record_qc_flags_job(
    b: Batch,
    dataset_name: str,
    label: str,
    sg_id_mapping_file: Resource | ResourceFile,
    check_multiqc_json_file: Resource | ResourceFile,
    job_attrs: dict | None = None,
) -> Job:
    """Record QC flags in Metamist, under the `{label.lower()}_qc_flags` SG meta key."""
    record_j = b.new_job('Record long-read QC flags', (job_attrs or {}) | {'tool': 'python'})
    resources.STANDARD.set_resources(j=record_j, ncpu=2)
    record_j.image(config.config_retrieve(['workflow', 'driver_image']))

    cmd = f"""\
    python3 -m rd_qc.scripts.record_lrs_qc_flags \\
    --dataset {dataset_name} \\
    --label {label} \\
    --qc-flags-json {check_multiqc_json_file} \\
    --sequencing-group-ids-map {sg_id_mapping_file}
    """

    record_j.command(cmd)
    return record_j
