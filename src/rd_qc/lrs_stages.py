"""
Stages for the long-read rd_qc workflow: long-read CRAM QC, and long-read somalier pedigree check and flags report
stages that run after it.

Run with run_workflow_lrs, alongside a config override setting workflow.sequencing_technology = 'long-read' and the
long-read input_cohorts. Short-read CRAM QC happens upstream, in align-genotype, so the short-read workflow
(run_workflow) has no equivalent of these.
"""

from datetime import datetime

from rd_qc.jobs import (
    lrs_multiqc,
    lrs_register_cram_qc,
    lrs_samtools_stats,
    lrs_verifybamid,
    relate,
    somalier_flags_report,
)
from rd_qc.stages import GenerateMissingSomalierFingerprints, SomalierSelfCheck
from rd_qc.utils import (
    build_ped_content,
    convert_to_web_url,
    current_sequencing_level,
    flags_report_base_html_path,
    get_project_sequencing_levels,
    get_project_sgs_and_fingerprints,
    pedigree_base_html_path,
)

from cpg_flow import stage, targets
from cpg_utils import Path, config, to_path
from cpg_utils.existence_checks import exists


@stage.stage()
class LongReadQcSamtoolsStats(stage.SequencingGroupStage):
    """
    samtools stats on a representative sample of a long-read CRAM, for error_rate, plus whole-CRAM idxstats for
    reads_mapped_percent.

    Registered in Metamist by LongReadCramQcRegistration, as secondary files of the SG's `cram_qc` analysis.
    """

    def expected_outputs(self, sequencing_group: targets.SequencingGroup) -> dict[str, Path]:
        prefix = sequencing_group.dataset.prefix() / 'qc' / 'long_read' / 'samtools_stats' / sequencing_group.id
        return {
            'stats': to_path(f'{prefix}.samtools-stats'),
            'idxstats': to_path(f'{prefix}.idxstats'),
        }

    def queue_jobs(self, sequencing_group: targets.SequencingGroup, inputs: stage.StageInput) -> stage.StageOutput:  # noqa: ARG002
        outputs = self.expected_outputs(sequencing_group)
        if sequencing_group.cram is None:
            return self.make_outputs(sequencing_group, error_msg=f'{sequencing_group.id}: no CRAM in Metamist')

        job = lrs_samtools_stats.samtools_stats_job(
            sg_id=sequencing_group.id,
            cram=sequencing_group.cram,
            outputs=outputs,
            job_attrs=self.get_job_attrs(sequencing_group),
        )
        return self.make_outputs(sequencing_group, data=outputs, jobs=[job])


@stage.stage()
class LongReadQcVerifyBamId(stage.SequencingGroupStage):
    """
    VerifyBamID2 on a long-read CRAM, for FREEMIX. Also keeps its marker-site pileup, whose per-site depths
    check_lrs_qc uses for the site-based median coverage and % >=20x.

    Registered in Metamist by LongReadCramQcRegistration, as secondary files of the SG's `cram_qc` analysis.
    """

    def expected_outputs(self, sequencing_group: targets.SequencingGroup) -> dict[str, Path]:
        prefix = sequencing_group.dataset.prefix() / 'qc' / 'long_read' / 'verifybamid' / sequencing_group.id
        return {
            'contamination': to_path(f'{prefix}.verify-bamid.selfSM'),
            'marker_site_pileup': to_path(f'{prefix}.marker-sites.pileup'),
        }

    def queue_jobs(self, sequencing_group: targets.SequencingGroup, inputs: stage.StageInput) -> stage.StageOutput:  # noqa: ARG002
        outputs = self.expected_outputs(sequencing_group)
        if sequencing_group.cram is None:
            return self.make_outputs(sequencing_group, error_msg=f'{sequencing_group.id}: no CRAM in Metamist')

        jobs = lrs_verifybamid.verifybamid_jobs(
            sg_id=sequencing_group.id,
            cram=sequencing_group.cram,
            outputs=outputs,
            job_attrs=self.get_job_attrs(sequencing_group),
        )
        return self.make_outputs(sequencing_group, data=outputs, jobs=jobs)


@stage.stage(required_stages=[LongReadQcSamtoolsStats, LongReadQcVerifyBamId])
class LongReadCramQcRegistration(stage.CohortStage):
    """
    Registers each SG's long-read CRAM QC files in Metamist as one `cram_qc` analysis: the CRAM as the primary output,
    and the samtools stats, idxstats, VerifyBamID and marker-site pileup files as secondary files.

    Writes a sentinel, sentinels/<cohort>_<sequencing type>_<sequencing technology>.txt, so the registration runs once
    per cohort and sequencing level.
    """

    def expected_outputs(self, cohort: targets.Cohort) -> Path:
        seq_type, seq_tech = current_sequencing_level()
        return cohort.dataset.prefix() / 'sentinels' / f'{cohort.id}_{seq_type}_{seq_tech}.txt'

    def queue_jobs(self, cohort: targets.Cohort, inputs: stage.StageInput) -> stage.StageOutput:
        output = self.expected_outputs(cohort)

        records = []
        for sg in cohort.get_sequencing_groups():
            if sg.cram is None:
                return self.make_outputs(cohort, error_msg=f'{sg.id}: no CRAM in Metamist')
            stats = inputs.as_dict(sg, LongReadQcSamtoolsStats)
            verifybamid = inputs.as_dict(sg, LongReadQcVerifyBamId)
            records.append(
                {
                    'project': config.dataset_for_access_level(sg.dataset.name),
                    'sg_id': sg.id,
                    'cram': str(sg.cram.path),
                    'secondary': {
                        'samtools_stats': str(stats['stats']),
                        'samtools_idxstats': str(stats['idxstats']),
                        'verifybamid': str(verifybamid['contamination']),
                        'marker_site_pileup': str(verifybamid['marker_site_pileup']),
                    },
                }
            )

        seq_type, seq_tech = current_sequencing_level()
        job = lrs_register_cram_qc.register_cram_qc_job(
            records=records,
            meta={'sequencing_type': seq_type, 'sequencing_technology': seq_tech},
            sentinel=output,
            job_attrs=self.get_job_attrs(cohort),
        )
        return self.make_outputs(cohort, data=output, jobs=[job])


@stage.stage(
    required_stages=[LongReadQcSamtoolsStats, LongReadQcVerifyBamId],
    analysis_type='web',
    analysis_keys=['html'],
)
class LongReadMultiQC(stage.DatasetStage):
    """
    MultiQC over the dataset's long-read CRAM QC: this run's samtools stats and VerifyBamID outputs, plus earlier
    runs' and the ingested mosdepth outputs from Metamist. Checks them against the per-platform thresholds and
    records flags in SG meta under `cram_qc_flags`.
    """

    def expected_outputs(self, dataset: targets.Dataset) -> dict[str, Path]:
        # Dated, so the report reruns at most once a day unless forced
        run_date = datetime.now().astimezone().strftime('%Y-%m-%d')
        return {
            'latest': dataset.web_prefix() / 'qc' / 'long_read' / 'latest' / 'multiqc.html',
            'html': dataset.web_prefix() / 'qc' / 'long_read' / run_date / 'multiqc.html',
            'json': dataset.prefix() / 'qc' / 'long_read' / run_date / 'multiqc_data.json',
            'checks': dataset.prefix() / 'qc' / 'long_read' / run_date / 'qc-checks.json',
        }

    def queue_jobs(self, dataset: targets.Dataset, inputs: stage.StageInput) -> stage.StageOutput:
        outputs = self.expected_outputs(dataset)

        # This run's outputs, which Metamist won't have registered yet when lrs_multiqc queries it
        current_paths: dict[str, list[str]] = {}
        for sg in dataset.get_sequencing_groups():
            stats = inputs.as_dict(sg, LongReadQcSamtoolsStats)
            verifybamid = inputs.as_dict(sg, LongReadQcVerifyBamId)
            current_paths[sg.id] = [
                str(stats['stats']),
                str(stats['idxstats']),
                str(verifybamid['contamination']),
                str(verifybamid['marker_site_pileup']),
            ]

        jobs = lrs_multiqc.lrs_multiqc(
            dataset=dataset,
            outputs=outputs,
            out_html_url=convert_to_web_url(dataset.name, outputs['html']),
            label='CRAM',
            job_attrs=self.get_job_attrs(dataset),
            current_paths=current_paths,
        )
        # cpg-flow doesn't put the stage name in a registered analysis's meta; readers such as the linktree find the
        # report by it
        return self.make_outputs(dataset, data=outputs, jobs=jobs, meta={'stage': self.name})


@stage.stage(required_stages=[GenerateMissingSomalierFingerprints, SomalierSelfCheck, LongReadMultiQC])
class LongReadSomalierPedigreeCheck(stage.DatasetStage):
    """
    Runs somalier relate on the dataset's long-read SGs using the expected pedigree, compiles the results alongside
    the self-relatedness checks, and registers any flags in metamist. The long-read counterpart of
    SomalierPedigreeCheck, calling the same jobs.

    Runs after LongReadMultiQC: check_pedigree.py reads unresolved FREEMIX flags from Metamist when it runs and
    excludes contaminated SGs from relatedness flags, and long-read FREEMIX comes from LongReadMultiQC in the same run.

    Scoped to SGs matching the configured sequencing type & technology (workflow.sequencing_technology = 'long-read').
    """

    def expected_outputs(self, dataset: targets.Dataset) -> dict[str, Path]:
        """
        Files are written under the sequencing type and technology the check is scoped to, then namespaced by the
        AR GUID to avoid collisions between runs of the workflow.

        The final HTML report is written to both a path with and without the AR GUID, so that it is updated with each
        run, whilst also preserving the previous run's report for reference.
        """
        ar_guid: str = config.config_retrieve(['workflow', 'ar-guid'])
        seq_type, seq_tech = current_sequencing_level()

        prefix = dataset.prefix() / 'somalier_checks' / 'pedigree' / seq_type / seq_tech / ar_guid
        output_prefix = prefix / dataset.name

        web_prefix = dataset.web_prefix() / 'somalier_checks' / 'pedigree' / seq_type / seq_tech / ar_guid
        web_output_prefix = web_prefix / dataset.name

        return {
            'samples': to_path(f'{output_prefix}.samples.tsv'),
            'pairs': to_path(f'{output_prefix}.pairs.tsv'),
            'expected_ped': prefix / f'{dataset.name}.expected.ped',
            'html': to_path(f'{web_output_prefix}.html'),
            'base_html_url': pedigree_base_html_path(dataset, seq_type, seq_tech),
            'checks': prefix / f'{dataset.name}-checks.done',
            'json': to_path(f'{output_prefix}.checks.json'),
        }

    def queue_jobs(self, dataset: targets.Dataset, inputs: stage.StageInput) -> stage.StageOutput:
        outputs = self.expected_outputs(dataset)

        dataset_name = config.dataset_for_access_level(dataset.name)
        # filter_sgs=True ensures that only SGs meeting the sequencing type & technology requirements are included
        index = get_project_sgs_and_fingerprints(dataset_name, filter_sgs=True)
        somalier_paths = {
            sg_id: info.somalier_path for sg_id, info in index.by_sg.items() if info.somalier_path is not None
        }

        try:
            somalier_self_relatedness_json_paths = [
                path for path in inputs.as_dict(dataset, SomalierSelfCheck).values() if str(path).endswith('.json')
            ]
        except stage.StageInputNotFoundError:
            somalier_self_relatedness_json_paths = []

        # Build PED file content and write to GCS at orchestration time
        ped_content = build_ped_content(dataset_name, index)
        with outputs['expected_ped'].open('w') as f:
            f.write(ped_content)

        jobs = relate.pedigree_check_jobs(
            somalier_paths=somalier_paths,
            somalier_self_relatedness_json_paths=somalier_self_relatedness_json_paths,
            outputs=outputs,
            tmp_prefix=dataset.tmp_prefix() / 'somalier_checks' / 'pedigree',
            dataset_name=dataset_name,
            label=f'{dataset_name} Somalier',
            job_attrs={},
        )

        return self.make_outputs(dataset, data=outputs, jobs=jobs)


@stage.stage(
    required_stages=[LongReadSomalierPedigreeCheck],
    forced=True,
)
class LongReadSomalierFlagsReport(stage.DatasetStage):
    """
    Queries Metamist for all Somalier flags across the dataset's long-read sequencing groups and generates a summary
    HTML report saved to both a static URL and a timestamped URL in the dataset's web bucket. The long-read
    counterpart of GenerateSomalierFlagsReport, calling the same job.
    """

    def expected_outputs(self, dataset: targets.Dataset) -> dict[str, Path]:
        seq_type, seq_tech = current_sequencing_level()
        timestamp = datetime.now().astimezone().strftime('%Y-%m-%d_%H%M%S')
        base_html = flags_report_base_html_path(dataset, seq_type, seq_tech)
        return {
            'timestamped': base_html.parent / timestamp / base_html.name,
            'html': base_html,
        }

    def queue_jobs(self, dataset: targets.Dataset, inputs: stage.StageInput) -> stage.StageOutput:  # noqa: ARG002
        outputs = self.expected_outputs(dataset)

        dataset_name = config.dataset_for_access_level(dataset.name)
        current_level = current_sequencing_level()

        # Link the latest flags report and pedigree check of every (type, technology) in the dataset. This run's
        # own pages are always linked, since they are only written once this batch runs.
        flags_report_urls: dict[str, str] = {}
        pedigree_urls: dict[str, str] = {}
        for level in sorted(get_project_sequencing_levels(dataset_name)):
            key = '/'.join(level)
            flags_html = flags_report_base_html_path(dataset, *level)
            pedigree_html = pedigree_base_html_path(dataset, *level)
            if level == current_level or exists(flags_html):
                flags_report_urls[key] = convert_to_web_url(dataset.name, flags_html)
            if level == current_level or exists(pedigree_html):
                pedigree_urls[key] = convert_to_web_url(dataset.name, pedigree_html)

        jobs = somalier_flags_report.somalier_flags_report_job(
            dataset=dataset.name,
            outputs=outputs,
            out_html_url=convert_to_web_url(dataset.name, outputs['html']),
            flags_report_urls=flags_report_urls,
            pedigree_urls=pedigree_urls,
            job_attrs=self.get_job_attrs(dataset),
        )
        return self.make_outputs(dataset, data=outputs, jobs=jobs)
