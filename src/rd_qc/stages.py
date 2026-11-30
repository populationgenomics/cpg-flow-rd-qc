"""Stages for the rd_qc somalier QC workflow."""

from datetime import datetime

from rd_qc.jobs import generate_somalier, relate, somalier_flags_report
from rd_qc.utils import (
    build_ped_content,
    check_sequencing_level,
    convert_to_web_url,
    current_sequencing_level,
    find_sgids_without_somalier,
    flags_report_base_html_path,
    get_project_sequencing_levels,
    get_project_sgs_and_fingerprints,
    pedigree_base_html_path,
    select_somalier_extract_targets,
    sg_ids_tag,
)

from cpg_flow import stage, targets
from cpg_utils import Path, config, to_path
from cpg_utils.existence_checks import exists

_MIN_SGS_FOR_IDENTITY_CHECK = 2


@stage.stage()
class GenerateMissingSomalierFingerprints(stage.DatasetStage):
    def expected_outputs(self, dataset: targets.Dataset) -> dict[str, Path]:
        # The first stage of both workflows. Checked here rather than in queue_jobs because cpg-flow skips queue_jobs
        # when the outputs already exist, but always calls expected_outputs.
        check_sequencing_level(dataset)

        dataset_name = config.dataset_for_access_level(dataset.name)
        index = get_project_sgs_and_fingerprints(dataset_name)
        outputs: dict[str, Path] = {}

        for info in index.by_sg.values():
            if info.somalier_path is not None:
                outputs[info.sg_id] = to_path(info.somalier_path)

        missing_sgids = find_sgids_without_somalier(index)
        if missing_sgids:
            extract_targets, _ = select_somalier_extract_targets(
                dataset_name,
                tuple(sorted(missing_sgids)),
            )
            for sg_id, source_file in extract_targets.items():
                outputs[sg_id] = to_path(f'{source_file}.somalier')

        return outputs

    def queue_jobs(self, dataset: targets.Dataset, inputs: stage.StageInput) -> stage.StageOutput:  # noqa: ARG002
        outputs = self.expected_outputs(dataset)

        dataset_name = config.dataset_for_access_level(dataset.name)
        index = get_project_sgs_and_fingerprints(dataset_name)
        missing_sgids = find_sgids_without_somalier(index)

        if not missing_sgids:
            return self.make_outputs(dataset, data=outputs)

        extract_targets, sg_id_map = select_somalier_extract_targets(
            dataset_name,
            tuple(sorted(missing_sgids)),
        )

        # Only pass the missing SGs' output paths to the job builder
        somalier_outputs = {sg_id: outputs[sg_id] for sg_id in extract_targets}

        jobs = generate_somalier.somalier_jobs(
            dataset_name=dataset_name,
            sg_id_map=sg_id_map,
            somalier_targets=extract_targets,
            somalier_outputs=somalier_outputs,
        )

        return self.make_outputs(dataset, data=outputs, jobs=jobs)


@stage.stage(required_stages=[GenerateMissingSomalierFingerprints])
class SomalierSelfCheck(stage.DatasetStage):
    def expected_outputs(self, dataset: targets.Dataset) -> dict[str, Path]:
        dataset_name = config.dataset_for_access_level(dataset.name)
        index = get_project_sgs_and_fingerprints(dataset_name)
        output_prefix = dataset.prefix() / 'identity_checks'
        web_output_prefix = dataset.web_prefix() / 'identity_checks'

        outputs = {}
        for (_, peid), sg_list in index.by_participant.items():
            if len(sg_list) < _MIN_SGS_FOR_IDENTITY_CHECK:
                continue

            tag = sg_ids_tag([info.sg_id for info in sg_list])
            prefix = output_prefix / peid / f'{tag}.somalier_identity_check'
            web_prefix = web_output_prefix / peid / f'{tag}.somalier_identity_check'
            outputs[f'{peid}_prefix'] = str(prefix)
            outputs[f'{peid}_pairs_tsv'] = to_path(str(prefix) + '.pairs.tsv')
            outputs[f'{peid}_samples_tsv'] = to_path(str(prefix) + '.samples.tsv')
            outputs[f'{peid}_html'] = to_path(str(web_prefix) + '.html')
            outputs[f'{peid}_json'] = to_path(str(prefix) + '.checks.json')

        return outputs

    def queue_jobs(self, dataset: targets.Dataset, inputs: stage.StageInput) -> stage.StageOutput:
        outputs = self.expected_outputs(dataset)

        if not outputs:
            return self.make_outputs(dataset, data=outputs)

        dataset_name = config.dataset_for_access_level(dataset.name)
        all_somalier = inputs.as_dict(dataset, GenerateMissingSomalierFingerprints)
        index = get_project_sgs_and_fingerprints(dataset_name)

        missing_participants = {
            peid
            for (pid, peid), sg_list in index.by_participant.items()
            if len(sg_list) >= _MIN_SGS_FOR_IDENTITY_CHECK
            and not all(
                [
                    exists(outputs[f'{peid}_samples_tsv']),
                    exists(outputs[f'{peid}_pairs_tsv']),
                    exists(outputs[f'{peid}_json']),
                    exists(outputs[f'{peid}_html']),
                ]
            )
        }

        if not missing_participants:
            return self.make_outputs(dataset, data=outputs)

        all_jobs = []
        for pid, peid in [(pid, peid) for (pid, peid) in index.by_participant if peid in missing_participants]:
            sg_list = index.by_participant[(pid, peid)]

            somalier_paths = {
                info.sg_id: str(all_somalier[info.sg_id]) for info in sg_list if info.sg_id in all_somalier
            }
            if len(somalier_paths) < _MIN_SGS_FOR_IDENTITY_CHECK:
                continue

            jobs = relate.self_relatedness_jobs(
                dataset_name=dataset_name,
                participant_id=pid,
                participant_external_id=peid,
                somalier_paths=somalier_paths,
                outputs=outputs,
                job_attrs={'participant_external_id': peid},
            )
            all_jobs.extend(jobs)

        return self.make_outputs(dataset, data=outputs, jobs=all_jobs)


@stage.stage(required_stages=[GenerateMissingSomalierFingerprints, SomalierSelfCheck])
class SomalierPedigreeCheck(stage.DatasetStage):
    """
    This stage runs somalier relate on all SGs in the dataset using the expected pedigree. It then compiles these
    results alongside as the self-relatedness checks from the previous stage and registers any flags in metamist.

    Flags are determined by comparing the relatedness results to the relationships defined in the expected pedigree.

    While the previous stages are run on all SGs in the dataset, this stage is scoped to only those SGs that meet
    the sequencing type & technology requirements as defined in the config. This prevents the results from becoming
    too difficult to interpret for datasets where participants have SGs with multiple different sequencing types
    and technologies.
    """

    def expected_outputs(self, dataset: targets.Dataset) -> dict[str, Path]:
        """
        Expected outputs for the somalier pedigree check stage.

        Files are written under the sequencing type and technology the check is scoped to, then namespaced by
        the AR GUID to avoid collisions between runs of the workflow.

        The final HTML report is written to both a path with and without the AR GUID, so that it is updated
        with each run, whilst also preserving the previous run's report for reference.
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
    required_stages=[SomalierPedigreeCheck],
    forced=True,
)
class GenerateSomalierFlagsReport(stage.DatasetStage):
    """
    Queries Metamist for all Somalier flags across the dataset's sequencing groups
    and generates a summary HTML report saved to both a static URL and a
    timestamped URL in the dataset's web bucket.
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
