# AtriumDB is a timeseries database software designed to best handle the unique features and
# challenges that arise from clinical waveform data.
#     Copyright (C) 2023  The Hospital for Sick Children
#
#     This program is free software: you can redistribute it and/or modify
#     it under the terms of the GNU General Public License as published by
#     the Free Software Foundation, either version 3 of the License, or
#     (at your option) any later version.
#
#     This program is distributed in the hope that it will be useful,
#     but WITHOUT ANY WARRANTY; without even the implied warranty of
#     MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#     GNU General Public License for more details.
#
#     You should have received a copy of the GNU General Public License
#     along with this program.  If not, see <https://www.gnu.org/licenses/>.
import numpy as np

from atriumdb import AtriumSDK, DatasetDefinition
from atriumdb.transfer.adb.dataset import transfer_data
from tests.testing_framework import _test_for_both, create_sibling_sdk

DB_NAME = 'atrium-transfer-time-ranges'


def test_transfer_block_across_ranges():
    _test_for_both(DB_NAME, _test_transfer_block_across_ranges)


def _test_transfer_block_across_ranges(db_type, dataset_location, connection_params):
    sdk_1 = AtriumSDK.create_dataset(
        dataset_location=dataset_location, database_type=db_type, connection_params=connection_params)
    sdk_2 = create_sibling_sdk(connection_params, dataset_location, db_type)

    # Readings every 15 minutes with a 3 hour outage, written as one block.
    s, t0 = 10 ** 9, 1_790_812_800 * 10 ** 9
    measure_id = sdk_1.insert_measure("readings", freq=1 / 900, freq_units="Hz", units="1")
    device_id = sdk_1.insert_device("bed")
    times = t0 + np.arange(48, dtype=np.int64) * 900 * s
    times = times[(times < t0 + 4 * 3600 * s) | (times >= t0 + 7 * 3600 * s)]
    sdk_1.write_time_value_pairs(measure_id, device_id, times, np.arange(times.size, dtype=np.float64),
                                 freq=1 / 900, freq_units="Hz")

    # A block reaching into the ranges below with no readings inside them.
    sparse_id = sdk_1.insert_measure("sparse", freq=1 / 900, freq_units="Hz", units="1")
    sdk_1.write_time_value_pairs(sparse_id, device_id, np.array([t0 - 3600 * s, t0 + 3 * 3600 * s]), np.zeros(2),
                                 freq=1 / 900, freq_units="Hz")

    # Overlapping ranges, one ending a minute after a reading, and a range after the outage.
    ranges = [{'start': int(times[0]), 'end': int(times[4]) + 60 * s},
              {'start': int(times[2]), 'end': int(times[8])},
              {'start': t0 + 7 * 3600 * s, 'end': int(times[-1]) + 1}]
    definition = DatasetDefinition(measures=[("readings", 1 / 900, "1"), ("sparse", 1 / 900, "1")],
                                   device_ids={device_id: ranges})
    transfer_data(sdk_1, sdk_2, definition, gap_tolerance=None, deidentify=False, patient_info_to_transfer=None,
                  include_labels=False)

    dest_measure_id = sdk_2.get_measure_id("readings", freq=1 / 900, freq_units="Hz", units="1")
    _, dest_times, _ = sdk_2.get_data(dest_measure_id, 0, 2 ** 62, device_id=sdk_2.get_device_id("bed"))
    assert np.array_equal(dest_times, times[(times < times[8]) | (times >= t0 + 7 * 3600 * s)])

    # Ranges on either side of data already in the destination are still copied.
    for ranges in ([{'start': int(times[10]), 'end': int(times[12])}],
                   [{'start': int(times[8]), 'end': int(times[10])}, {'start': int(times[12]), 'end': t0 + 4 * 3600 * s}]):
        definition = DatasetDefinition(measures=[("readings", 1 / 900, "1")], device_ids={device_id: ranges})
        transfer_data(sdk_1, sdk_2, definition, gap_tolerance=None, deidentify=False, patient_info_to_transfer=None,
                      include_labels=False)
    _, dest_times, _ = sdk_2.get_data(dest_measure_id, 0, 2 ** 62, device_id=sdk_2.get_device_id("bed"))
    assert np.array_equal(dest_times, times)


def test_transfer_shared_device():
    _test_for_both(DB_NAME, _test_transfer_shared_device)


def _test_transfer_shared_device(db_type, dataset_location, connection_params):
    sdk_1 = AtriumSDK.create_dataset(
        dataset_location=dataset_location, database_type=db_type, connection_params=connection_params)
    sdk_2 = create_sibling_sdk(connection_params, dataset_location, db_type)

    # Two patients in turn on one device, then an hour with no patient. A label spans the change of patient.
    s, t0, shift = 10 ** 9, 1_790_812_800 * 10 ** 9, 3600 * 10 ** 9
    measure_id = sdk_1.insert_measure("signal", freq=1, freq_units="Hz", units="1")
    device_id = sdk_1.insert_device("bed")
    sdk_1.write_segment(measure_id, device_id, np.arange(9000, dtype=np.int64), t0, freq=1, freq_units="Hz")
    patient_a, patient_b = sdk_1.insert_patient(mrn=1001), sdk_1.insert_patient(mrn=1002)
    sdk_1.insert_device_patient_data([(device_id, patient_a, t0, t0 + 3000 * s),
                                      (device_id, patient_b, t0 + 3000 * s, t0 + 6000 * s)])
    sdk_1.insert_label("event", t0 + 2900 * s, t0 + 3100 * s, device=device_id)

    definition = DatasetDefinition(measures=["signal"], labels=["event"], mrns={1001: "all", 1002: "all"})
    transfer_data(sdk_1, sdk_2, definition, deidentify=False, time_shift=shift)
    definition = DatasetDefinition(
        measures=["signal"], device_ids={device_id: [{'start': t0 + 6000 * s, 'end': t0 + 9000 * s}]})
    transfer_data(sdk_1, sdk_2, definition, deidentify=False, time_shift=shift)

    assert len(sdk_2.get_labels(name_list=["event"])) == 1
    dest_measure_id = sdk_2.get_measure_id("signal", freq=1, freq_units="Hz", units="1")
    _, dest_times, _ = sdk_2.get_data(dest_measure_id, 0, 2 ** 62, device_id=sdk_2.get_device_id("bed"))
    assert np.array_equal(dest_times, t0 + shift + np.arange(9000, dtype=np.int64) * s)
