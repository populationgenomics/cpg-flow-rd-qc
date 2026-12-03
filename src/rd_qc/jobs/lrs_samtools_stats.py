"""
Batch job to collect long-read alignment stats with samtools: stats on a representative sample, plus
whole-CRAM mapped/unmapped counts.
"""

from google.api_core.exceptions import NotFound
from hailtop.batch.job import Job

from rd_qc.utils import get_gcs_object_size

from cpg_flow.filetypes import CramPath
from cpg_utils import Path, config, hail_batch

SAMTOOLS_THREADS = 4


def samtools_stats_job(sg_id: str, cram: CramPath, outputs: dict[str, Path], job_attrs: dict) -> Job:
    """
    samtools stats on the reads overlapping a fixed, genome-wide set of sites, read via the CRAM index rather than a
    full pass, for error_rate and the read length distribution. The sites are the VerifyBamID SVD resource's marker
    BED (the same static file the contamination check uses), so every sample is sampled at the same positions.

    samtools idxstats on the whole CRAM for reads_mapped_percent, which check_lrs_qc reads directly: the sample only
    ever sees mapped reads, so its own reads_mapped_percent is always ~100%.
    """
    batch_instance = hail_batch.get_batch()

    j = batch_instance.new_bash_job(f'Long-read samtools stats {sg_id}', job_attrs | {'tool': 'samtools'})
    j.image(config.config_retrieve(['images', 'samtools']))
    j.cpu(SAMTOOLS_THREADS)
    try:
        storage_gb = get_gcs_object_size(str(cram.path))
    except NotFound:
        storage_gb = 100
    j.storage(f'{storage_gb}GiB')

    ref = hail_batch.fasta_res_group(batch_instance)
    sites_bed = batch_instance.read_input(f'{config.config_retrieve(["references", "contam_svd_prefix"])}.bed')
    cram_localised = batch_instance.read_input_group(
        cram=str(cram.path),
        crai=str(cram.index_path or f'{cram.path}.crai'),
    ).cram

    j.command(f"""\
    samtools view -u -M -L {sites_bed} --reference {ref.base} {cram_localised} \\
        | samtools stats -@ {SAMTOOLS_THREADS - 1} - > {j.stats}

    samtools idxstats {cram_localised} > {j.idxstats}
    """)

    batch_instance.write_output(j.stats, str(outputs['stats']))
    batch_instance.write_output(j.idxstats, str(outputs['idxstats']))
    return j
