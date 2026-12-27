import csv
import tempfile
import unittest
from pathlib import Path

from results_processing.metrics_table import metrics_table


class MetricsTableTest(unittest.TestCase):
    def test_subject_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / 'data'
            for test in ('e2', 'e10', 'e1'):
                for val in ('e1', 'e2', 'e10'):
                    if test == val:
                        continue
                    fold = data / test / 'config' / ('model_val_' + val)
                    name = f'model_test_{test}_val_{val}_val_index.csv'
                    for kind in ('true_label', 'prediction'):
                        (fold / kind).mkdir(parents=True)
                        (fold / kind / name).write_text('0\n1\n')

            config = dict(data_path=str(data), output_path=tmp, output_filename='metrics',
                          round_to=4, is_outer=False)
            output = Path(tmp) / 'inner_loop' / 'metrics_model_inner.csv'

            for subjects, expected in [(None, ['e1', 'e10', 'e2']),
                                       (['e2', 'e1', 'e10'], ['e2', 'e1', 'e10']),
                                       (['e2', 'absent'], ['e2', 'e1', 'e10'])]:
                with self.subTest(subjects=subjects):
                    if subjects is not None:
                        config['subject_list'] = subjects
                    metrics_table.main(config)
                    with output.open(newline='') as stream:
                        table = list(csv.reader(stream))
                    self.assertEqual(table[0][1:], expected + ['avg_acc', 'stderr'])
                    self.assertEqual([row[0] for row in table[1:]], expected + ['avg'])
                    for index, row in enumerate(table[1:-1], 1):
                        self.assertEqual(row[index], '')
                        self.assertEqual(float(row[-2]), 1.0)
