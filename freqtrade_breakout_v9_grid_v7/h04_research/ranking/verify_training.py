"""Time a fresh fit of the locked specification without altering the published model."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch
import json
import platform

import numpy as np
import torch

import fit_rank as training


def verify_training():
    published = training.MODEL
    protocol = training.read_json(training.PROTOCOL)
    timings = []
    build_samples, fit = training.build_samples, training.fit
    label_seconds = 0.0

    def time_labels(specification):
        nonlocal label_seconds
        start = perf_counter()
        samples = build_samples(specification)
        label_seconds = perf_counter() - start
        return samples

    def time_one_fit(table, features, specification):
        start = perf_counter()
        fitted = fit(table, features, specification)
        timings.append(
            {
                'active_from': specification['boundaries'][len(timings)],
                'candidate_labels': len(table),
                'within_hour_pairs': fitted[1],
                'seconds': round(perf_counter() - start, 3),
            }
        )
        return fitted

    with TemporaryDirectory(prefix='h04-training-') as folder:
        output = Path(folder)
        repeated = output / published.name
        start = perf_counter()
        with (
            patch.object(training, 'RESULTS', output),
            patch.object(training, 'MODEL', repeated),
            patch.object(training, 'build_samples', time_labels),
            patch.object(training, 'fit', time_one_fit),
            redirect_stdout(StringIO()),
        ):
            training.main()
        elapsed = perf_counter() - start
        with (
            np.load(published, allow_pickle=False) as original,
            np.load(repeated, allow_pickle=False) as replica,
        ):
            if set(original.files) != set(replica.files):
                raise ValueError('Re-training produced different arrays')
            for name in original.files:
                np.testing.assert_array_equal(original[name], replica[name])
            fields = len(original.files)
        fingerprint = training.digest(repeated)
        if fingerprint != training.digest(published):
            raise ValueError('The new weight archive differs from the published file')

    return {
        'weights_sha256': fingerprint,
        'identical_archive_fields_including_metadata': fields,
        'torch_version': torch.__version__,
        'python_version': platform.python_version(),
        'cpu_training_threads': torch.get_num_threads(),
        'epochs_per_fit': protocol['epochs'],
        'fits': timings,
        'model_fitting_seconds': round(sum(x['seconds'] for x in timings), 3),
        'build_candidate_labels_seconds': round(label_seconds, 3),
        'total_seconds_excluding_imports': round(elapsed, 3),
        'timing_scope': 'Uses prepared closed-bar features and original minute, mark and funding data on local disk. '
        'Includes label construction, training, and serialization. Excludes downloads, initial feature '
        'preparation and native trading simulations. Elapsed time varies with hardware and load.',
    }


if __name__ == '__main__':
    result = verify_training()
    training.save_json(training.RESULTS / 'refit_timing.json', result)
    print(json.dumps(result, indent=2))
