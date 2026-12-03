"""
Batch job to register each SG's long-read CRAM QC files in Metamist as a single `cram_qc` analysis.
"""

from hailtop.batch.job import Job

from cpg_utils import Path, config, hail_batch, to_path
from cpg_utils.metamist_registration import create_new

ANALYSIS_TYPE = 'cram_qc'


def register_cram_qc(records: list[dict], meta: dict[str, str], sentinel: str) -> None:
    """
    Create one `cram_qc` analysis per SG: the CRAM as the primary output and each QC file as a secondary file, keyed
    by its type (the same layout as nf-align and align-genotype's retrospective registration). Then write the
    sentinel, so the stage registers once.

    Each record is {'project', 'sg_id', 'cram', 'secondary'}.
    """
    for record in records:
        create_new(
            project=record['project'],
            output=record['cram'],
            analysis_type=ANALYSIS_TYPE,
            meta=meta,
            secondary=record['secondary'],
            sgs=[record['sg_id']],
        )
    with to_path(sentinel).open('w') as f:
        f.write('\n'.join(record['sg_id'] for record in records) + '\n')


def register_cram_qc_job(records: list[dict], meta: dict[str, str], sentinel: Path, job_attrs: dict) -> Job:
    """A Python job that runs register_cram_qc."""
    batch_instance = hail_batch.get_batch()
    j = batch_instance.new_python_job(f'Register {ANALYSIS_TYPE}', job_attrs | {'tool': 'metamist'})
    j.image(config.config_retrieve(['workflow', 'driver_image']))
    j.call(register_cram_qc, records=records, meta=meta, sentinel=str(sentinel))
    return j
